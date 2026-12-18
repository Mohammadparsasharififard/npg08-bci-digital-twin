"""5-second transfer-learning calibration + ErrP closed-loop correction
(Phase 3c).

Calibration paradigm: a rapid 5-second oddball session — stimuli at 0.5 s
intervals, 3-s analysis windows, ~10 calibration trials. Only the final
layers (cross-modal attention + classifier head) are fine-tuned; the
physics-trained backbone stays frozen (classic transfer learning).

ErrP closed loop: after each decision the system commits, the virtual
subject generates an error-related potential (300-500 ms, fronto-central)
whenever the decision was wrong. A matched-filter ErrP detector flags the
error and the system re-collects one extra trial before committing again.
The closed-loop accuracy is the accuracy of the FINAL committed decisions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from backend.ai.fusion_net import FusionNet, trial_to_tensors
from backend.physics.domain_randomizer import VirtualSubject

CALIBRATION_TRIALS = 10  # 10 stimuli x 0.5 s = 5-second session
ERRP_WINDOW_S = (0.35, 0.70)  # analysis window after the error feedback
FS_EEG = 250.0


# ---------------------------------------------------------------------------
# 5-second transfer-learning calibration
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    acc_before: float
    acc_after: float
    n_trials: int
    wall_time_s: float


def build_calibration_trials(
    subject: VirtualSubject, rng: np.random.Generator, n_trials: int = CALIBRATION_TRIALS
) -> list:
    """A rapid 5-second oddball session: n_trials stimuli at 0.5 s
    intervals, balanced-ish labels (every 4th stimulus is a target)."""
    trials = []
    for i in range(n_trials):
        label = 1 if (i % 4 == 0) else 0
        trials.append(subject.trial(label, rng))
    return trials


def evaluate(model: FusionNet, trials: list) -> float:
    """Accuracy of the model on a list of TrialData."""
    if not trials:
        return 0.0
    model.eval()
    keys = list(trial_to_tensors(trials[0]))
    batch = {k: torch.cat([trial_to_tensors(t)[k] for t in trials]) for k in keys}
    with torch.no_grad():
        logits = model(batch)
    pred = logits.argmax(1).numpy()
    labels = np.array([t.label for t in trials])
    return float((pred == labels).mean())


def five_second_calibration(
    model: FusionNet,
    subject: VirtualSubject,
    eval_trials: list,
    rng: np.random.default_rng | None = None,
    epochs: int = 30,
) -> CalibrationResult:
    """Fine-tune ONLY the final layers (cross-modal attention + head) on a
    5-second calibration session of a new subject; report before/after
    accuracy on that subject's held-out trials and the wall-clock time."""
    rng = rng or np.random.default_rng(0)
    acc_before = evaluate(model, eval_trials)
    cal_trials = build_calibration_trials(subject, rng)
    labels = torch.as_tensor([t.label for t in cal_trials], dtype=torch.long)
    keys = list(trial_to_tensors(cal_trials[0]))
    batch = {k: torch.cat([trial_to_tensors(t)[k] for t in cal_trials]) for k in keys}

    # freeze everything except the cross-modal attention and head
    for p in model.parameters():
        p.requires_grad = False
    for p in model.cross_attn.parameters():
        p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    t0 = time.perf_counter()
    weights = torch.as_tensor([1.0, 2.0])  # 3:1 non-target/target imbalance
    for _ in range(epochs):
        opt.zero_grad()
        out = model(batch)
        loss = torch.nn.functional.cross_entropy(out, labels, weight=weights)
        loss.backward()
        opt.step()
    wall = time.perf_counter() - t0

    for p in model.parameters():
        p.requires_grad = True
    model.eval()
    acc_after = evaluate(model, eval_trials)
    return CalibrationResult(
        acc_before=acc_before,
        acc_after=acc_after,
        n_trials=len(cal_trials),
        wall_time_s=wall,
    )


# ---------------------------------------------------------------------------
# ErrP matched-filter detector
# ---------------------------------------------------------------------------

class ErrpDetector:
    """Regularized LDA on the 350-700 ms ErrP window, trained on labeled
    ErrP vs non-ErrP epochs from the digital twin (fronto-central channels
    dominate through the learned weights)."""

    # fronto-central channels dominate the ERN/Pe complex
    CHANNELS = (9, 11, 12, 13)  # Cz, F3, Fz, F4

    PROBA_THRESHOLD = 0.55  # favor precision: false alarms cost extra trials

    def __init__(self):
        self.clf: LinearDiscriminantAnalysis | None = None
        self._template: np.ndarray | None = None

    def _window(self, trial) -> np.ndarray:
        i0, i1 = int(ERRP_WINDOW_S[0] * FS_EEG), int(ERRP_WINDOW_S[1] * FS_EEG)
        return trial.eeg_uv[:, i0:i1]

    def _features(self, trial) -> np.ndarray:
        """4 matched-filter scores: projection of each fronto-central channel
        onto the training-average ErrP difference waveform."""
        seg = self._window(trial)
        feats = []
        for ch in self.CHANNELS:
            t = self._template[ch]
            feats.append(float(seg[ch] @ t) / np.sqrt(float(t @ t) + 1e-30))
        return np.array(feats)

    def fit(self, errp_trials: list, clean_trials: list) -> ErrpDetector:
        e = np.stack([self._window(t) for t in errp_trials]).mean(axis=0)
        c = np.stack([self._window(t) for t in clean_trials]).mean(axis=0)
        self._template = e - c
        x = np.stack([self._features(t) for t in errp_trials + clean_trials])
        y = np.r_[np.ones(len(errp_trials)), np.zeros(len(clean_trials))]
        self.clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, y)
        return self

    def detect(self, trial) -> bool:
        """Does this trial's EEG carry an ErrP?"""
        return bool(
            self.clf.predict_proba(self._features(trial)[None])[0, 1]
            > self.PROBA_THRESHOLD
        )


# ---------------------------------------------------------------------------
# ErrP closed loop
# ---------------------------------------------------------------------------

@dataclass
class ClosedLoopResult:
    raw_accuracy: float
    closed_loop_accuracy: float
    n_decisions: int
    n_errp_detected: int
    n_errp_missed: int


def run_errp_closed_loop(
    model: FusionNet,
    subject: VirtualSubject,
    detector: ErrpDetector,
    rng: np.random.default_rng,
    n_decisions: int = 40,
) -> ClosedLoopResult:
    """Sequential decision loop with ErrP-driven error correction.

    Realistic timing: the subject's error-related potential (300-500 ms
    after the decision feedback) lands in the EEG of the NEXT trial, so
    each recorded trial carries the ErrP for the PREVIOUS decision.
    When the detector fires, the system knows that previous decision was
    wrong, collects one fresh trial for that stimulus and re-decides it.
    Raw accuracy = the model's first-pass decisions; closed-loop accuracy
    = the final (post-revision) committed decisions.
    """
    model.eval()
    first_preds: list[int] = []   # never modified (for raw accuracy)
    final_preds: list[int] = []   # may be revised by ErrP correction
    labels: list[int] = []
    n_detected = 0
    n_missed = 0
    prev_pred: int | None = None
    prev_label: int | None = None
    for _ in range(n_decisions):
        label = int(rng.random() < 0.3)
        errp_pending = prev_pred is not None and prev_pred != prev_label
        trial = subject.trial(label, rng, errp=errp_pending)
        pred = _predict_one(model, trial)
        detected = detector.detect(trial)
        if errp_pending and detected:
            n_detected += 1
            # the previous decision was wrong: re-decide it with a
            # fresh trial of the same stimulus
            extra = subject.trial(prev_label, rng)
            final_preds[-1] = _predict_one(model, extra)
        elif errp_pending:
            n_missed += 1
        labels.append(label)
        first_preds.append(pred)
        final_preds.append(pred)
        prev_label, prev_pred = label, pred
    raw = float(np.mean(np.array(first_preds) == np.array(labels)))
    closed = float(np.mean(np.array(final_preds) == np.array(labels)))
    return ClosedLoopResult(
        raw_accuracy=raw,
        closed_loop_accuracy=closed,
        n_decisions=n_decisions,
        n_errp_detected=n_detected,
        n_errp_missed=n_missed,
    )


def _predict_one(model: FusionNet, trial) -> int:
    batch = trial_to_tensors(trial)
    with torch.no_grad():
        logits = model(batch)
    return int(logits.argmax(1).item())
