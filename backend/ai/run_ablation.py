"""End-to-end ablation study (Phase 3d) — 100% computed metrics.

Conditions:
- (A) EEG only
- (B) EEG + sEMG + fNIRS + IR thermal
- (C) Full system: + 100 fT magnetic module + IMU motion cancellation +
      pupillometry (+ ErrP closed loop reported separately)

For each condition the pipeline: builds the domain-randomized corpus
(shared raw trials; condition C additionally gets IMU-cancelled EEG and
magnetic streams), trains the fusion network, and evaluates on held-out
subjects: accuracy, F1, evoked SNR, and the 5-second transfer-learning
calibration gain on a fresh subject. The ErrP closed loop is run per
condition and reported (raw vs corrected accuracy).

    python -m backend.ai.run_ablation            # full study
    python -m backend.ai.run_ablation --quick    # CI-sized run
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from backend.ai.calibration_errp import (
    ErrpDetector,
    five_second_calibration,
    run_errp_closed_loop,
)
from backend.ai.fusion_net import FusionNet, trial_to_tensors, xdawn_filters
from backend.ai.motion_cancel import cancel_motion_multichannel
from backend.physics.domain_randomizer import make_subject_pool

OUT = Path(__file__).resolve().parents[2] / "paper_outputs"
plt.rcParams.update({
    "figure.dpi": 300, "font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
})

CONDITIONS: dict[str, dict] = {
    "A_eeg_only": {"use_eeg": True, "use_semg": False, "use_fnirs": False, "use_thermal": False,
                       "use_mag": False, "use_pupil": False},
    "B_eeg_semg_fnirs_thermal": {"use_eeg": True, "use_semg": True, "use_fnirs": True,
                                     "use_thermal": True, "use_mag": False, "use_pupil": False},
    "C_full_system": {"use_eeg": True, "use_semg": True, "use_fnirs": True, "use_thermal": True,
                          "use_mag": True, "use_pupil": True},
}


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------

def _clean_trial(trial):
    """Condition C preprocessing: strip the IMU-correlated motion artifact
    from the EEG and magnetic streams (per-trial, causal RLS). Returns a NEW
    TrialData; the raw trial is never mutated."""
    from dataclasses import replace

    cleaned = replace(trial)  # shallow copy: shared arrays stay read-only
    cleaned.eeg_uv = cancel_motion_multichannel(
        trial.eeg_uv, trial.imu_gyro_dps, trial.imu_accel_g, 250.0, 200.0
    )
    cleaned.mag_ft = cancel_motion_multichannel(
        trial.mag_ft, trial.imu_gyro_dps, trial.imu_accel_g, 250.0, 200.0
    )
    return cleaned


def build_corpus(quick: bool) -> dict:
    n_train_subjects = 4 if quick else 8
    trials_per_subject = 20 if quick else 40
    pool = make_subject_pool(n_train_subjects + 3, base_seed=2024)
    rng = np.random.default_rng(7)
    corpus: dict[str, list] = {"raw": [], "clean": [], "eval_raw": [], "eval_clean": []}
    y: list[int] = []
    y_eval: list[int] = []
    t0 = time.perf_counter()
    for si, sub in enumerate(pool):
        is_eval = si in (n_train_subjects, n_train_subjects + 1)
        is_calib = si == n_train_subjects + 2
        for ti in range(trials_per_subject if not is_calib else 12):
            label = 1 if ((ti + si) % 4 == 0) else 0
            trial = sub.trial(label, rng)
            if is_eval:
                corpus["eval_raw"].append(trial)
                corpus["eval_clean"].append(_clean_trial(trial))
                y_eval.append(label)
            elif is_calib:
                corpus.setdefault("calib", []).append(trial)
                corpus.setdefault("calib_clean", []).append(_clean_trial(trial))
            else:
                corpus["raw"].append(trial)
                corpus["clean"].append(_clean_trial(trial))
                y.append(label)
    corpus["train_y"] = np.array(y)
    corpus["eval_y"] = np.array(y_eval)
    print(f"corpus: {len(corpus['raw'])} train / {len(corpus['eval_raw'])} eval / "
          f"{len(corpus.get('calib', []))} calibration trials "
          f"({time.perf_counter() - t0:.1f}s)")
    return corpus


# ---------------------------------------------------------------------------
# training + metrics
# ---------------------------------------------------------------------------

def train_condition(flags: dict, trials: list, y: np.ndarray, epochs: int) -> FusionNet:
    x_eeg = np.stack([t.eeg_uv for t in trials])
    w = xdawn_filters(x_eeg, y, n_filters=4)
    model = FusionNet(xdawn_w=w, **flags)
    keys = list(trial_to_tensors(trials[0]))
    batch = {k: torch.cat([trial_to_tensors(t)[k] for t in trials]) for k in keys}
    labels = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    weights = torch.as_tensor([1.0, 2.0])  # 3:1 non-target/target imbalance
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(batch)
        torch.nn.functional.cross_entropy(out, labels, weight=weights).backward()
        opt.step()
    model.eval()
    return model


def predict_all(model: FusionNet, trials: list) -> np.ndarray:
    preds = []
    for t in trials:
        with torch.no_grad():
            preds.append(int(model(trial_to_tensors(t)).argmax(1).item()))
    return np.array(preds)


def evoked_snr_db(trials: list, y: np.ndarray) -> float:
    x = np.stack([t.eeg_uv for t in trials])
    w = xdawn_filters(x, y, n_filters=4)
    proj = np.einsum("fc,tcs->tfs", w, x)
    tgt = proj[y == 1].mean(axis=(0, 1))
    nt = proj[y == 0].mean(axis=(0, 1))
    noise_var = proj[y == 0].var(axis=0).mean()
    return float(10.0 * np.log10(np.mean((tgt - nt) ** 2) / (noise_var + 1e-12)))


# ---------------------------------------------------------------------------
# study
# ---------------------------------------------------------------------------

def run(quick: bool = False, outdir: Path = OUT) -> pd.DataFrame:
    outdir.mkdir(exist_ok=True)
    corpus = build_corpus(quick)
    epochs = 10 if quick else 14
    rows = []
    from scipy import signal as sps

    b, a = sps.butter(3, 5.0, btype="low", fs=250.0)

    def motion_band_power(trials):
        return float(np.mean([
            sps.filtfilt(b, a, t.eeg_uv, axis=1).var() for t in trials
        ]))

    raw_motion = motion_band_power(corpus["eval_raw"])
    for name, flags in CONDITIONS.items():
        use_clean = name == "C_full_system"
        train_trials = corpus["clean"] if use_clean else corpus["raw"]
        eval_trials = corpus["eval_clean"] if use_clean else corpus["eval_raw"]
        model = train_condition(flags, train_trials, corpus["train_y"], epochs)
        preds = predict_all(model, eval_trials)
        acc = float((preds == corpus["eval_y"]).mean())
        f1 = float(f1_score(corpus["eval_y"], preds, zero_division=0.0))
        # evoked SNR is a property of the EEG stream (same raw data for all
        # conditions); the IMU cancellation benefit is reported separately
        snr = evoked_snr_db(corpus["eval_raw"], corpus["eval_y"])
        artifact_reduction = 10.0 * np.log10(raw_motion / motion_band_power(eval_trials))

        # 5-second calibration on a fresh held-out subject (its own eval set)
        calib_subject = make_subject_pool(1, base_seed=5555)[0]
        rng_cal = np.random.default_rng(99)
        cal_eval = [calib_subject.trial(int(i % 4 == 0), rng_cal) for i in range(20)]
        if use_clean:
            cal_eval = [_clean_trial(t) for t in cal_eval]
        cal = five_second_calibration(
            model, calib_subject, cal_eval,
            np.random.default_rng(3), epochs=15 if quick else 30,
        )

        # ErrP closed loop (detector fit on the twin's ErrP epochs)
        rng = np.random.default_rng(11)
        errp_trials = [calib_subject.trial(0, rng, errp=True) for _ in range(15)]
        clean_trials = [calib_subject.trial(0, rng, errp=False) for _ in range(15)]
        detector = ErrpDetector().fit(errp_trials, clean_trials)
        loop = run_errp_closed_loop(model, calib_subject, detector,
                                    np.random.default_rng(12), n_decisions=30 if quick else 50)

        rows.append({
            "condition": name,
            "accuracy_pct": round(acc * 100, 1),
            "f1": round(f1, 3),
            "evoked_snr_db": round(snr, 2),
            "motion_artifact_reduction_db": round(artifact_reduction, 2),
            "calib_time_s": round(cal.wall_time_s, 2),
            "calib_acc_before_pct": round(cal.acc_before * 100, 1),
            "calib_acc_after_pct": round(cal.acc_after * 100, 1),
            "errp_raw_acc_pct": round(loop.raw_accuracy * 100, 1),
            "errp_closed_loop_acc_pct": round(loop.closed_loop_accuracy * 100, 1),
            "errp_detected": loop.n_errp_detected,
            "errp_missed": loop.n_errp_missed,
        })
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "ablation_results.csv", index=False)
    _figures(df, outdir)
    return df


def _figures(df: pd.DataFrame, outdir: Path) -> None:
    labels = ["A: EEG", "B: EEG+sEMG\n+fNIRS+Thermal", "C: Full\n(+mag+IMU+pupil)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    bars = axes[0].bar(
        labels, df["accuracy_pct"], color=["#8a8a8a", "#1a72c2", "#c2341a"], width=0.55
    )
    axes[0].bar_label(bars, fmt="%.1f%%", fontsize=7)
    axes[0].set_ylabel("target accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Ablation: accuracy on held-out subjects", fontsize=8)
    bars = axes[1].bar(labels, df["f1"], color=["#8a8a8a", "#1a72c2", "#c2341a"], width=0.55)
    axes[1].bar_label(bars, fmt="%.2f", fontsize=7)
    axes[1].set_ylabel("F1 (target class)")
    axes[1].set_title("Ablation: F1 score", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig_ablation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, df["errp_raw_acc_pct"], w, label="first-pass", color="#8a8a8a")
    b2 = ax.bar(
        x + w / 2, df["errp_closed_loop_acc_pct"], w, label="ErrP-corrected", color="#c2341a"
    )
    ax.bar_label(b1, fmt="%.0f", fontsize=6.5)
    ax.bar_label(b2, fmt="%.0f", fontsize=6.5)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("ErrP closed-loop error correction", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "fig_errp_closed_loop.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="CI-sized run")
    ap.add_argument("--outdir", type=Path, default=OUT)
    args = ap.parse_args()
    df = run(quick=args.quick, outdir=args.outdir)
    print(df.to_string(index=False))
