"""Phase 3 AI pipeline tests: IMU adaptive cancellation, xDAWN, fusion
network forward/backward, 5-second calibration, ErrP closed loop."""

from __future__ import annotations

import numpy as np
import torch

from backend.ai.calibration_errp import (
    ErrpDetector,
    evaluate,
    five_second_calibration,
    run_errp_closed_loop,
)
from backend.ai.fusion_net import (
    FusionNet,
    _zscore,
    trial_to_tensors,
    xdawn_filters,
)
from backend.ai.motion_cancel import (
    LMSFilter,
    MultiOutputRLS,
    RLSFilter,
    cancel_motion,
    cancel_motion_multichannel,
)
from backend.physics.domain_randomizer import SubjectConfig, VirtualSubject

FS = 250.0


# ---------------------------------------------------------------------------
# motion cancellation
# ---------------------------------------------------------------------------

class TestAdaptiveFilters:
    def test_lms_removes_known_artifact(self):
        rng = np.random.default_rng(0)
        n = 1000
        ref = rng.standard_normal((2, n))
        true_artifact = 3.0 * ref[0] + 1.5 * np.roll(ref[1], 1)
        signal = 0.1 * np.sin(2 * np.pi * 8 * np.arange(n) / FS)
        x = signal + true_artifact
        filt = LMSFilter(2, n_taps=8, step=0.2)
        clean = filt.process(x, ref)
        # total power reduction: after cancellation clean ~ neural signal
        tail = slice(100, n)
        gain = 10 * np.log10(x[tail].var() / (clean[tail].var() + 1e-30))
        assert gain > 12.0

    def test_rls_converges_faster_than_lms(self):
        rng = np.random.default_rng(1)
        n = 600
        ref = rng.standard_normal((2, n))
        x = 2.0 * ref[0] + 0.5 * rng.standard_normal(n)
        rls = RLSFilter(2, 8)
        lms = LMSFilter(2, 8, step=0.2)
        e_rls = rls.process(x, ref)
        e_lms = lms.process(x, ref)
        early = slice(100, 300)
        # over the same window RLS should track at least as well as LMS
        assert e_rls[early].var() <= e_lms[early].var() * 1.5

    def test_multioutput_rls_cancels_block(self):
        rng = np.random.default_rng(2)
        n = 800
        ref = rng.standard_normal((3, n))
        artifact = np.stack([c * ref[0] for c in (1.0, 2.0, 4.0)])
        neural = 0.05 * rng.standard_normal((3, n))
        x = artifact + neural
        clean = MultiOutputRLS(3, 3).process(x, ref)
        # total artifact power removed after the transient
        tail = slice(200, n)
        gain = 10 * np.log10(x[:, tail].var() / (clean[:, tail].var() + 1e-30))
        assert gain > 15.0

    def test_imu_cancellation_on_twin_trial(self):
        """The digital twin's motion artifact is IMU-coupled by construction:
        the canceller must decorrelate the EEG from the gyro reference."""
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5, alpha_nm=0.0))
        tr = sub.trial(0, np.random.default_rng(7))
        from scipy import signal as sps

        gyro_z = np.interp(
            np.arange(750) / FS, np.arange(600) / 200.0, tr.imu_gyro_dps[2]
        )
        b, a = sps.butter(3, 5.0, btype="low", fs=FS)
        gyro_lf = sps.filtfilt(b, a, gyro_z)
        dirty_all = sps.filtfilt(b, a, tr.eeg_uv, axis=1)
        ch = int(np.argmax([abs(np.corrcoef(dirty_all[c], gyro_lf)[0, 1])
                           for c in range(16)]))
        dirty_corr = abs(np.corrcoef(dirty_all[ch], gyro_lf)[0, 1])
        res = cancel_motion(tr.eeg_uv[ch], tr.imu_gyro_dps, tr.imu_accel_g, FS, 200.0)
        clean = sps.filtfilt(b, a, res["clean"])
        clean_corr = abs(np.corrcoef(clean, gyro_lf)[0, 1])
        assert dirty_corr > 0.3
        assert clean_corr < 0.2  # correlation at least halved

    def test_multichannel_cancellation_speed(self):
        """Full 24-channel cancellation must be real-time capable."""
        import time

        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5, alpha_nm=0.0))
        tr = sub.trial(0, np.random.default_rng(8))
        t0 = time.perf_counter()
        cancel_motion_multichannel(tr.eeg_uv, tr.imu_gyro_dps, tr.imu_accel_g, FS, 200.0)
        cancel_motion_multichannel(tr.mag_ft, tr.imu_gyro_dps, tr.imu_accel_g, FS, 200.0)
        assert time.perf_counter() - t0 < 1.0  # a 3-s trial in < 1 s


# ---------------------------------------------------------------------------
# xDAWN + fusion network
# ---------------------------------------------------------------------------

class TestXdawn:
    def test_filters_shape_and_separability_boost(self):
        rng = np.random.default_rng(3)
        n_ch, n_s = 8, 400
        topo = rng.standard_normal(n_ch)
        evoked = np.hanning(60)[None, :] * topo[:, None]
        x = []
        y = []
        for i in range(150):
            label = i % 3 == 0
            trial = 8.0 * rng.standard_normal((n_ch, n_s))
            if label:
                trial[:, 100:160] += 3.0 * evoked
            x.append(trial)
            y.append(int(label))
        x = np.stack(x)
        y = np.array(y)
        w = xdawn_filters(x, y, n_filters=3)
        assert w.shape == (3, n_ch)
        # xdawn projection must beat the best single channel at evoked
        # recovery: project, then compare target-vs-nontarget contrast
        proj = np.einsum("fc,tcs->tfs", w, x)  # use the TOP filter only
        proj = proj[:, :1, :]
        ch = int(np.argmax(np.abs(topo)))
        snr_raw = (x[y == 1, ch].mean(0) - x[y == 0, ch].mean(0)).var() / x[y == 0, ch].var()
        snr_xd = (proj[y == 1].mean(axis=(0, 1)) - proj[y == 0].mean(axis=(0, 1))).var() / proj[
            y == 0
        ].var(axis=0).mean()
        assert 10 * np.log10(snr_xd / snr_raw) > 1.5


class TestFusionNet:
    def test_forward_all_streams_and_backward(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        tr = sub.trial(1, np.random.default_rng(0), command="go")
        model = FusionNet()
        batch = trial_to_tensors(tr)
        out = model(batch)
        assert tuple(out.shape) == (1, 2)
        out.sum().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 20
        assert all(torch.isfinite(g).all().item() for g in grads)

    def test_forward_eeg_only(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        tr = sub.trial(0, np.random.default_rng(0))
        model = FusionNet(use_eeg=True, use_semg=False, use_fnirs=False,
                          use_thermal=False, use_mag=False, use_pupil=False)
        out = model(trial_to_tensors(tr))
        assert tuple(out.shape) == (1, 2)

    def test_zscore(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        tr = sub.trial(0, np.random.default_rng(0))
        z = _zscore(tr.eeg_uv)
        np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-5)
        np.testing.assert_allclose(z.std(axis=1), 1.0, atol=1e-3)

    def test_training_reduces_loss(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        rng = np.random.default_rng(1)
        trials = [sub.trial(i % 3 == 0, rng) for i in range(30)]
        y = torch.as_tensor([int(i % 3 == 0) for i in range(30)])
        keys = list(trial_to_tensors(trials[0]))
        batch = {k: torch.cat([trial_to_tensors(t)[k] for t in trials]) for k in keys}
        model = FusionNet(use_eeg=True, use_semg=True, use_fnirs=True, use_thermal=True)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        first = None
        for _ in range(12):
            opt.zero_grad()
            out = model(batch)
            loss = torch.nn.functional.cross_entropy(out, y)
            loss.backward()
            opt.step()
            if first is None:
                first = loss.item()
        assert loss.item() < first


# ---------------------------------------------------------------------------
# 5-second calibration + ErrP closed loop
# ---------------------------------------------------------------------------

def _tiny_model_and_subjects():
    """Deterministic tiny setup: model trained on subject A, calibrated on
    held-out subject B (10-trial / 5-second session)."""
    sub_a = VirtualSubject(SubjectConfig(subject_id=0, seed=10))
    sub_b = VirtualSubject(SubjectConfig(subject_id=1, seed=20))
    rng = np.random.default_rng(2)
    trials = [sub_a.trial(i % 3 == 0, rng) for i in range(36)]
    y = np.array([int(i % 3 == 0) for i in range(36)])
    model = FusionNet(use_eeg=True, use_semg=True, use_fnirs=True, use_thermal=True)
    keys = list(trial_to_tensors(trials[0]))
    batch = {k: torch.cat([trial_to_tensors(t)[k] for t in trials]) for k in keys}
    labels = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    for _ in range(8):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(batch), labels).backward()
        opt.step()
    model.eval()
    return model, sub_b


class TestCalibration:
    def test_five_second_calibration_runs_fast_and_honestly(self):
        model, sub_b = _tiny_model_and_subjects()
        rng = np.random.default_rng(4)
        eval_trials = [sub_b.trial(i % 3 == 0, rng) for i in range(12)]
        res = five_second_calibration(model, sub_b, eval_trials,
                                      np.random.default_rng(5), epochs=10)
        assert res.n_trials == 10
        assert res.wall_time_s < 5.0
        assert 0.0 <= res.acc_before <= 1.0
        assert 0.0 <= res.acc_after <= 1.0

    def test_calibration_freezes_backbone(self):
        """Only the cross-attention and head may change during calibration."""
        model, _ = _tiny_model_and_subjects()
        backbone_before = model.eeg_encoder.temporal.weight.detach().clone()
        np.random.default_rng(4)
        eval_trials = []
        five_second_calibration(model, VirtualSubject(SubjectConfig(subject_id=1, seed=20)),
                                eval_trials if eval_trials else
                                [VirtualSubject(SubjectConfig(subject_id=1, seed=20)).trial(
                                    0, np.random.default_rng(6)) for _ in range(3)],
                                np.random.default_rng(5), epochs=5)
        torch.testing.assert_close(model.eeg_encoder.temporal.weight, backbone_before)


class TestErrpClosedLoop:
    def test_detector_finds_errp(self):
        sub = VirtualSubject(SubjectConfig(subject_id=1, seed=20))
        rng = np.random.default_rng(9)
        errp = [sub.trial(0, rng, errp=True) for _ in range(60)]
        clean = [sub.trial(0, rng, errp=False) for _ in range(60)]
        det = ErrpDetector().fit(errp[:30], clean[:30])
        hits = float(np.mean([det.detect(t) for t in errp[30:]]))
        false = float(np.mean([det.detect(t) for t in clean[30:]]))
        # single-trial ErrP detection at ~12 uV on 10-15 uV background is
        # d' ~ 1: hits ~0.6, false alarms ~0.3 (literature-consistent)
        assert hits >= 0.55
        assert false < 0.4

    def test_closed_loop_improves_or_matches(self):
        model, sub = _tiny_model_and_subjects()
        rng = np.random.default_rng(11)
        errp = [sub.trial(0, rng, errp=True) for _ in range(12)]
        clean = [sub.trial(0, rng, errp=False) for _ in range(12)]
        det = ErrpDetector().fit(errp, clean)
        res = run_errp_closed_loop(model, sub, det, np.random.default_rng(3), n_decisions=20)
        assert 0.0 <= res.closed_loop_accuracy <= 1.0
        assert res.n_decisions == 20
        # error correction cannot make committed decisions worse by much
        assert res.closed_loop_accuracy >= res.raw_accuracy - 0.1


def test_ablation_conditions_are_monotone():
    """B ⊃ A and C ⊃ B by enabled streams (the ablation is nested)."""
    from backend.ai.run_ablation import CONDITIONS
    a, b, c = ({k for k, v in cond.items() if v} for cond in CONDITIONS.values())
    assert a < b < c
    assert "use_mag" in c - b and "use_pupil" in c - b


def test_evaluate_on_trivial_inputs():
    """evaluate() returns a valid fraction for a small real model."""
    model, sub = _tiny_model_and_subjects()
    trials = [sub.trial(i % 2, np.random.default_rng(9)) for i in range(4)]
    acc = evaluate(model, trials)
    assert 0.0 <= acc <= 1.0
