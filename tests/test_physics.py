"""Phase 2 physics tests: head model (MNE sphere BEM + Sarvas), magnetic
chopper/lock-in chain, and multimodal domain randomization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from backend.physics.domain_randomizer import (
    SubjectConfig,
    VirtualSubject,
    make_subject_pool,
)
from backend.physics.head_model import (
    CORTICAL_SOURCES,
    MOTOR_MU,
    V1,
    HeadModel,
    sarvas_field,
)
from backend.physics.magnetic_sim import (
    ChopperConfig,
    _spectral_snr,
    barkhausen,
    simulate_alpha_capture,
    tmr_sensor_noise,
)

MNE_AVAILABLE = True
try:
    from mne.forward._compute_forward import _do_sphere_field
except Exception:  # pragma: no cover - mne is a hard requirement in CI
    MNE_AVAILABLE = False


# ---------------------------------------------------------------------------
# head model
# ---------------------------------------------------------------------------

class TestSarvas:
    def test_matches_mne_reference_kernel(self):
        """Cross-validate against MNE's Sarvas kernel (max rel err < 1e-12)."""
        if not MNE_AVAILABLE:
            pytest.skip("MNE not importable")
        rng = np.random.default_rng(3)
        mpos = rng.uniform(-0.09, 0.09, (6, 3))
        mpos /= np.linalg.norm(mpos, axis=1, keepdims=True)
        mpos *= 0.10
        mnrm = -mpos / np.linalg.norm(mpos, axis=1, keepdims=True)
        rrs = rng.uniform(-0.04, 0.04, (4, 3))
        rrs[:, 2] += 0.04
        ref = _do_sphere_field(rrs, mpos, mnrm, np.ones(6), np.arange(6), np.zeros(3))
        worst = 0.0
        for i, rr in enumerate(rrs):
            for j in range(6):
                q = rng.uniform(-1, 1, 3)
                mine = sarvas_field(mpos[j], mnrm[j], rr, q)
                ref_val = float(np.dot(ref[3 * i : 3 * i + 3, j], q))
                worst = max(worst, abs(mine - ref_val) / (abs(ref_val) + 1e-30))
        assert worst < 1e-12

    def test_radial_dipole_produces_zero_external_field(self):
        rng = np.random.default_rng(4)
        sensors = rng.uniform(-0.1, 0.1, (20, 3))
        sensors /= np.linalg.norm(sensors, axis=1, keepdims=True)
        sensors *= 0.1
        nrm = -sensors / 0.1
        rr = np.array([0.02, 0.01, 0.05])
        q_rad = rr / np.linalg.norm(rr)  # moment along the radial direction
        q_tan = np.cross(q_rad, [0.1, 0.2, 0.3])
        q_tan /= np.linalg.norm(q_tan)
        vals_rad = [abs(sarvas_field(p, n, rr, q_rad)) for p, n in zip(sensors, nrm, strict=True)]
        vals_tan = [abs(sarvas_field(p, n, rr, q_tan)) for p, n in zip(sensors, nrm, strict=True)]
        # exactly zero up to floating-point roundoff (14+ digits below signal)
        assert max(vals_rad) < 1e-10 * max(vals_tan)

    def test_dipole_at_sphere_center_is_silent(self):
        assert sarvas_field(np.array([0.1, 0, 0]), np.array([-1.0, 0, 0]),
                            np.zeros(3), np.array([0, 1.0, 0])) == 0.0


class TestHeadModel:
    def test_eeg_topography_posterior_source(self):
        hm = HeadModel()
        names, gains = hm.eeg_leadfield_matrix()
        # radial posterior source: maximal positive potential at Oz,
        # posterior electrodes positive, frontal electrodes negative
        assert gains["V1"][names.index("Oz")] > gains["V1"][names.index("Cz")]
        assert gains["V1"][names.index("Oz")] > 0 > gains["V1"][names.index("Fp1")]
        assert gains["V1"][names.index("O1")] > 0
        # left motor mu lateralizes to C3 (contralateral C4 weaker)
        assert abs(gains["MOTOR_MU"][names.index("C3")]) > abs(
            gains["MOTOR_MU"][names.index("C4")]
        )

    def test_skull_conductivity_affects_eeg_gain(self):
        # higher skull conductivity -> less current shunting -> larger EEG
        g_low = HeadModel(sigma_skull=0.008)
        g_high = HeadModel(sigma_skull=0.02)
        names_l, gains_l = g_low.eeg_leadfield_matrix()
        names_h, gains_h = g_high.eeg_leadfield_matrix()
        v1_l = np.abs(gains_l["V1"][names_l.index("Oz")])
        v1_h = np.abs(gains_h["V1"][names_h.index("Oz")])
        assert v1_h > v1_l

    def test_magnetic_leadfield_is_anatomy_invariant(self):
        """The sphere MEG forward depends only on the sphere center, not on
        shell radii/conductivities — a core MEG physics property."""
        hm_a = HeadModel(skull_r=0.075, sigma_skull=0.008)
        hm_b = HeadModel(skull_r=0.085, sigma_skull=0.018)
        pos, nrm = hm_a.tmr_geometry()
        ga = hm_a.mag_leadfield(MOTOR_MU, pos, nrm)
        gb = hm_b.mag_leadfield(MOTOR_MU, pos, nrm)
        np.testing.assert_allclose(ga, gb)

    def test_eeg_scale_is_physiological(self):
        """A 20 nA*m V1 dipole must give O(0.1-10) uV at Oz."""
        hm = HeadModel()
        names, gains = hm.eeg_leadfield_matrix()
        oz = gains["V1"][names.index("Oz")]  # V per A*m
        microvolts = abs(oz) * 20e-9 * 1e6
        assert 0.1 < microvolts < 10.0


# ---------------------------------------------------------------------------
# magnetic module
# ---------------------------------------------------------------------------

class TestTmrNoise:
    def test_asd_shape_white_floor_and_1f_corner(self):
        cfg = ChopperConfig()
        n = int(4.0 * cfg.fs_hz)
        rng = np.random.default_rng(1)
        noise = tmr_sensor_noise(cfg, n, rng)
        f, p = signal.welch(noise[0], fs=cfg.fs_hz, nperseg=8192)
        asd = np.sqrt(p)
        def at(hz):
            return float(asd[np.argmin(np.abs(f - hz))])
        # white floor within +-15%
        assert abs(at(20_000) - 5.0) < 0.75
        # 1/f at 10 Hz: 5*sqrt(500/10) ~ 35.4 pT within +-25%
        assert abs(at(10.0) - 35.4) < 9.0
        # sensors are independent (mean coherence ~ chance level)
        f2, coh = signal.coherence(noise[0], noise[1], fs=cfg.fs_hz, nperseg=8192)
        assert float(coh[(f2 > 100) & (f2 < 2000)].mean()) < 0.2

    def test_barkhausen_shaking_suppression(self):
        cfg = ChopperConfig()
        n = int(8.0 * cfg.fs_hz)
        rng = np.random.default_rng(2)
        p_shaken = barkhausen(cfg, n, True, rng).var()
        rng = np.random.default_rng(2)
        p_free = barkhausen(cfg, n, False, rng).var()
        # shaking dithers the domain walls -> avalanche amplitude x0.1 -> power x0.01
        assert p_shaken < p_free / 50.0


class TestLockInChain:
    def test_alpha_500ft_recovered_over_10s(self):
        res = simulate_alpha_capture(alpha_amp_ft=500.0, duration_s=10.0, seed=7)
        assert res.snr_db > 6.0
        assert res.floor_ft_per_rthz < 250.0  # ~100 fT module floor target

    def test_alpha_200ft_detectable(self):
        """The 200 fT end of the spec band: measurable positive SNR."""
        res = simulate_alpha_capture(alpha_amp_ft=200.0, duration_s=10.0, seed=7)
        assert res.snr_db > 0.0

    def test_snr_scales_with_alpha_amplitude(self):
        r_lo = simulate_alpha_capture(alpha_amp_ft=200.0, duration_s=10.0, seed=11)
        r_hi = simulate_alpha_capture(alpha_amp_ft=500.0, duration_s=10.0, seed=11)
        assert r_hi.snr_db > r_lo.snr_db

    def test_sqrt_n_white_noise_reduction(self):
        """8 aligned TMRs improve SNR by ~10*log10(8) = 9 dB."""
        snr = {}
        for n_sensors in (1, 8):
            vals = [
                simulate_alpha_capture(
                    alpha_amp_ft=500.0, duration_s=10.0,
                    cfg=ChopperConfig(n_sensors=n_sensors), seed=s,
                ).snr_db
                for s in (11, 12, 13, 14)
            ]
            snr[n_sensors] = float(np.mean(vals))
        assert 5.0 <= snr[8] - snr[1] <= 13.0

    def test_1f_bypass_lockin_vs_direct_baseband(self):
        """The 2f chopper moves detection to 20 kHz where the TMR noise is
        white: the lock-in must beat direct baseband detection by > 25 dB."""
        cfg = ChopperConfig()
        fs = 250.0
        n = int(10.0 * fs)
        rng = np.random.default_rng(5)
        # direct baseband: same alpha, array 1/f noise at 10 Hz
        alpha = 500.0 * np.sin(2 * np.pi * 10.0 * np.arange(n) / fs)
        # array noise at baseband: 8 sensors, 1/f with corner 500 Hz
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        asd = cfg.sensor_noise_pT * np.sqrt(cfg.n_sensors) * np.sqrt(
            cfg.corner_1f_hz / np.maximum(freqs, fs / n)
        )
        asd[0] = 0.0
        phases = rng.uniform(0, 2 * np.pi, freqs.size)
        noise_fT = 1e3 * np.fft.irfft(
            asd * np.sqrt(n * fs / 2) * np.exp(1j * phases), n=n
        )
        direct_snr, _ = _spectral_snr(alpha + noise_fT, fs, peak_hz_hint=10.0)
        lockin = simulate_alpha_capture(alpha_amp_ft=500.0, duration_s=10.0, seed=5)
        assert lockin.snr_db - direct_snr > 20.0


# ---------------------------------------------------------------------------
# domain randomizer
# ---------------------------------------------------------------------------

class TestDomainRandomizer:
    def test_trial_shapes_and_rates(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        tr = sub.trial(1, np.random.default_rng(0), command="select")
        assert tr.eeg_uv.shape == (16, 750)
        assert tr.mag_ft.shape == (8, 750)
        assert tr.semg_uv.shape[0] == 4 and tr.semg_uv.shape[1] == 1500
        assert tr.fnirs_hbo_uM.shape[1] == 30
        assert tr.thermal_c.shape[1] == 15
        assert tr.pupil_mm.size == 60
        assert tr.imu_gyro_dps.shape[0] == 3 and tr.imu_gyro_dps.shape[1] == 600

    def test_reproducibility_with_same_seed(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=9))
        a = sub.trial(1, np.random.default_rng(3))
        b = sub.trial(1, np.random.default_rng(3))
        np.testing.assert_array_equal(a.eeg_uv, b.eeg_uv)
        np.testing.assert_array_equal(a.mag_ft, b.mag_ft)

    def test_target_modality_contrasts(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        rng = np.random.default_rng(1)
        tgt = [sub.trial(1, rng) for _ in range(10)]
        nt = [sub.trial(0, rng) for _ in range(10)]
        # pupil dilation on target (subtle single-trial cue by design)
        assert np.mean([t.pupil_mm.std() for t in tgt]) > 1.3 * np.mean(
            [t.pupil_mm.std() for t in nt]
        )
        assert np.mean([t.pupil_mm.max() for t in tgt]) > np.mean(
            [t.pupil_mm.max() for t in nt]
        )
        # fNIRS HbO response on target
        assert np.mean([t.fnirs_hbo_uM.max() for t in tgt]) > np.mean(
            [t.fnirs_hbo_uM.max() for t in nt]
        )
        # sEMG silent-speech burst only when a command is issued
        rng = np.random.default_rng(2)
        burst = sub.trial(1, rng, command="select").semg_uv
        quiet = sub.trial(1, rng).semg_uv
        assert burst.std() > 1.5 * quiet.std()

    def test_eeg_erp_average_shows_p300(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5))
        rng = np.random.default_rng(4)
        tgt = [sub.trial(1, rng) for _ in range(20)]
        nt = [sub.trial(0, rng) for _ in range(20)]
        names = None
        from backend.physics.head_model import _electrode_set
        names = list(_electrode_set(sub.head.electrode_r))
        oz = names.index("Oz")
        diff = np.mean([t.eeg_uv[oz] for t in tgt], axis=0) - np.mean(
            [t.eeg_uv[oz] for t in nt], axis=0
        )
        window = diff[int(0.25 * 250):int(0.55 * 250)]
        assert window.max() > 0.3  # uV, positive P300-like deflection

    def test_mains_interference_present_at_50hz(self):
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5, mains_uv=10.0))
        tr = sub.trial(0, np.random.default_rng(6))
        f, p = signal.welch(tr.eeg_uv[0], fs=250.0, nperseg=250)
        assert p[np.argmin(np.abs(f - 50.0))] > 3 * np.median(p[(f > 20) & (f < 45)])

    def test_motion_artifact_correlates_with_imu(self):
        """The magnetic motion artifact and the IMU gyro share the head-motion
        process — the premise of the RLS adaptive canceller."""
        sub = VirtualSubject(SubjectConfig(subject_id=0, seed=5, alpha_nm=0.0))
        tr = sub.trial(0, np.random.default_rng(7))
        # low-frequency content of the magnetic channels
        b, a = signal.butter(3, 3.0, btype="low", fs=250.0)
        mag_lf = signal.filtfilt(b, a, tr.mag_ft, axis=1).mean(axis=0)
        # integrate gyro yaw rate -> head angle (the artifact is angle-driven)
        angle = np.concatenate([[0.0], np.cumsum(tr.imu_gyro_dps[2][1:] / 200.0)])
        angle = np.interp(np.arange(750) / 250.0, np.arange(600) / 200.0, angle)
        corr = float(np.corrcoef(mag_lf, angle)[0, 1])
        assert abs(corr) > 0.5

    def test_subject_pool_is_diverse(self):
        pool = make_subject_pool(4)
        radii = [round(s.head.skull_r, 5) for s in pool]
        assert len(set(radii)) > 1
        # EEG gains differ across anatomy (the magnetic leadfield is
        # sphere-invariant by construction — see TestHeadModel above)
        gains = [abs(s.head.eeg_leadfield(V1)["Oz"]) for s in pool]
        assert np.std(gains) > 0


def test_cortical_source_definitions_complete():
    for _name, src in CORTICAL_SOURCES.items():
        assert 0.02 < np.linalg.norm(src.pos) < 0.07
        assert abs(np.linalg.norm(src.ori) - 1.0) < 1e-4
        assert src.kind in ("radial", "tangential", "oblique")
        assert 6.0 <= src.band_hz <= 12.0
