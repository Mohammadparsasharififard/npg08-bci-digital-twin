"""Multimodal virtual-subject domain randomization (Phase 2c).

Generates diverse virtual subjects and full multimodal trials for the
digital twin, the ablation study and the fusion-model training corpus.

Every virtual subject randomizes:
- anatomy: skull thickness / scalp radius / skull conductivity
- electrode interface: per-electrode impedance + 1/f electrode noise
- environment: 50 Hz mains + harmonics, Earth's 50 uT field residual after
  hybrid (passive nanocrystalline + active cancellation) shielding, and
  head micro-movement (tremor + occasional nods) coupled to the 9-axis IMU
- physiology: alpha/mu rhythm amplitudes, EOG blink rate, fNIRS hemodynamic
  lag, IR thermal drift, pupillometry baseline and dilation response

Trial structure (odd-ball paradigm, 3 s):
- fast streams: EEG (16 ch, 250 Hz), magnetic lock-in envelope (8 ch,
  250 Hz, input-referred fT), sEMG (4 ch, 500 Hz)
- slow streams: fNIRS HbO/HbR (2 ch, 10 Hz), IR thermal (5 Hz), pupil (20 Hz)
- reference: IMU gyro/accel (3+3 ch, 200 Hz) for motion-artifact cancellation

Neural sources come from the MNE three-shell sphere EEG leadfield and the
exact Sarvas magnetic leadfield (head_model). Target trials evoke a
P300-like V1/V4 response in EEG plus an occipital-alpha burst in the
magnetic envelope and small pupil/fNIRS/thermal/sEMG correlates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.physics.head_model import (
    CORTICAL_SOURCES,
    MOTOR_MU,
    OCCIPITAL_ALPHA,
    V1,
    V4,
    CorticalSource,
    HeadModel,
)
from backend.physics.magnetic_sim import ChopperConfig

FS_EEG = 250.0
FS_MAG = 250.0  # post lock-in envelope rate
FS_SEMG = 500.0
FS_FNIRS = 10.0
FS_THERMAL = 5.0
FS_PUPIL = 20.0
FS_IMU = 200.0
TRIAL_S = 3.0

# input-referred magnetic envelope noise (measured from the full chopper
# chain, see magnetic_sim tests: ~148 fT/rtHz for the default config)
MAG_ENVELOPE_ASD_FT = 150.0


# ---------------------------------------------------------------------------
# subject configuration
# ---------------------------------------------------------------------------

@dataclass
class SubjectConfig:
    subject_id: int = 0
    seed: int = 0
    # anatomy
    skull_scale: float = 1.0            # skull thickness multiplier
    sigma_skull: float = 0.012          # S/m
    # electrode interface
    impedance_kohm: tuple = field(default_factory=lambda: (50.0,) * 16)  # per electrode
    electrode_1f_uv: float = 1.0       # uV/sqrt(Hz) at 1 Hz
    # environment
    mains_uv: float = 5.0               # 50 Hz fundamental amplitude
    mains_harmonics: int = 3           # 100/150 Hz
    earth_residual_pt: float = 90.0    # residual static field after shielding
    motion_tremor_deg: float = 0.15    # head tremor amplitude
    # physiology
    alpha_nm: float = 60.0              # occipital alpha dipole strength
    mu_nm: float = 30.0                 # motor mu strength
    p300_gain: float = 1.0
    blink_rate_hz: float = 0.25
    fnirs_lag_s: float = 1.5            # hemodynamic delay
    fnirs_hbo_uM: float = 0.5
    thermal_drift_c_per_min: float = 0.03
    pupil_baseline_mm: float = 4.2
    pupil_dilation_mm: float = 0.18
    # magnetic module
    chopper: ChopperConfig = field(default_factory=ChopperConfig)

    @staticmethod
    def randomize(subject_id: int, rng: np.random.Generator) -> SubjectConfig:
        """Domain randomization over the full parameter space."""
        return SubjectConfig(
            subject_id=subject_id,
            seed=int(rng.integers(0, 2**31)),
            skull_scale=float(rng.uniform(0.85, 1.2)),
            sigma_skull=float(rng.uniform(0.008, 0.018)),
            impedance_kohm=tuple(float(rng.uniform(4, 120)) for _ in range(16)),
            electrode_1f_uv=float(rng.uniform(0.4, 2.0)),
            mains_uv=float(rng.uniform(1.0, 12.0)),
            mains_harmonics=int(rng.integers(2, 4)),
            earth_residual_pt=float(rng.uniform(50, 150)),
            motion_tremor_deg=float(rng.uniform(0.05, 0.3)),
            alpha_nm=float(rng.uniform(30, 90)),
            mu_nm=float(rng.uniform(20, 45)),
            p300_gain=float(rng.uniform(0.5, 1.2)),
            blink_rate_hz=float(rng.uniform(0.1, 0.45)),
            fnirs_lag_s=float(rng.uniform(1.0, 2.0)),
            fnirs_hbo_uM=float(rng.uniform(0.15, 0.35)),
            thermal_drift_c_per_min=float(rng.uniform(0.01, 0.08)),
            pupil_baseline_mm=float(rng.uniform(3.6, 5.0)),
            pupil_dilation_mm=float(rng.uniform(0.08, 0.22)),
        )


# ---------------------------------------------------------------------------
# trial container
# ---------------------------------------------------------------------------

@dataclass
class TrialData:
    eeg_uv: np.ndarray          # (16, T) uV @ 250 Hz
    mag_ft: np.ndarray          # (8, T) fT @ 250 Hz (lock-in envelope)
    semg_uv: np.ndarray         # (4, Ts) uV @ 500 Hz
    fnirs_hbo_uM: np.ndarray    # (2, Tf) uM @ 10 Hz
    fnirs_hbr_uM: np.ndarray    # (2, Tf)
    thermal_c: np.ndarray        # (1, Tth) degC @ 5 Hz
    pupil_mm: np.ndarray         # (Tp,) mm @ 20 Hz
    imu_gyro_dps: np.ndarray     # (3, Ti) deg/s @ 200 Hz
    imu_accel_g: np.ndarray      # (3, Ti) g @ 200 Hz
    label: int                   # 1 = target, 0 = non-target
    subject_id: int
    command: str | None = None  # silent-speech token when present

    def n_samples_fast(self) -> int:
        return self.eeg_uv.shape[1]


# ---------------------------------------------------------------------------
# waveform helpers
# ---------------------------------------------------------------------------

def _mains(t: np.ndarray, amp_uv: float, harmonics: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros_like(t)
    for k in range(1, harmonics + 1):
        x += amp_uv / k * np.sin(2 * np.pi * 50.0 * k * t + rng.uniform(0, 2 * np.pi))
    return x


def _blink(t: np.ndarray, onsets: np.ndarray, fs: float) -> np.ndarray:
    """EOG blink artifact: fast-rise/slow-decay transient (~150 ms)."""
    out = np.zeros_like(t)
    for t0 in onsets:
        tt = t - t0
        shape = (tt / 0.025) * np.exp(-tt / 0.05)
        shape = np.where((tt >= 0) & (tt < 0.3), shape, 0.0)
        out += shape / (shape.max() + 1e-12)
    return out


def _p300(t: np.ndarray, onset_s: float = 0.0) -> np.ndarray:
    """Canonical P300-ish ERP: positive peak ~350 ms, 250 ms sigma."""
    tt = t - onset_s
    return np.exp(-0.5 * ((tt - 0.35) / 0.125) ** 2) - 0.6 * np.exp(
        -0.5 * ((tt - 0.55) / 0.15) ** 2
    )


def _errp(t: np.ndarray, onset_s: float) -> np.ndarray:
    """Error-related potential: negative swing at 300-500 ms (ErrP/ERN)."""
    tt = t - onset_s
    return -np.exp(-0.5 * ((tt - 0.30) / 0.05) ** 2) + 0.8 * np.exp(
        -0.5 * ((tt - 0.50) / 0.10) ** 2
    )


def _canonical_hrf(t: np.ndarray, lag_s: float) -> np.ndarray:
    """Two-gamma canonical hemodynamic response."""
    tt = np.maximum(t - lag_s, 1e-3)
    peak = 1.2
    undershoot = 4.0
    return (tt ** 6) * np.exp(-tt / peak) / (peak ** 6 * np.exp(-1)) - 0.35 * (
        (tt ** 12) * np.exp(-tt / undershoot) / (undershoot ** 12 * np.exp(-1))
    )


def _semg_burst(n: int, fs: float, rng: np.random.Generator, ch: int = 4) -> np.ndarray:
    t = np.arange(n) / fs
    env = np.exp(-0.5 * ((t - 0.9) / 0.25) ** 2)  # command at ~0.9 s
    emg = np.zeros((ch, n))
    for c in range(ch):
        carrier = rng.standard_normal(n)
        k = np.exp(-np.arange(-4, 5) ** 2 / 4.5)
        k /= k.sum()
        carrier = np.convolve(carrier, k, mode="same")
        emg[c] = 120.0 * env * (1.0 - 0.15 * c) * carrier + 8.0 * rng.standard_normal(n)
    return emg


def _motion_trace(t: np.ndarray, cfg: SubjectConfig, rng: np.random.Generator) -> np.ndarray:
    """Head yaw/pitch micro-rotation in degrees: tremor (0.5-3 Hz) plus
    occasional slow nods."""
    yaw = cfg.motion_tremor_deg * np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * t + rng.uniform(0, 6))
    n_nods = rng.poisson(0.6 * t[-1])
    for _ in range(n_nods):
        t0 = rng.uniform(0, t[-1])
        yaw += 0.6 * cfg.motion_tremor_deg * np.exp(-0.5 * ((t - t0) / 0.4) ** 2)
    return yaw


# ---------------------------------------------------------------------------
# virtual subject
# ---------------------------------------------------------------------------

class VirtualSubject:
    """One domain-randomized subject: anatomy, sensors, physiology and the
    multimodal trial generator."""

    def __init__(self, cfg: SubjectConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        head = HeadModel(
            skull_r=0.080 * cfg.skull_scale,
            scalp_r=0.080 * cfg.skull_scale + 0.007,
            sigma_skull=cfg.sigma_skull,
        )
        self.head = head
        # per-subject anatomical variability: jitter source positions and
        # orientations (inter-subject transfer becomes realistic)
        rng_s = np.random.default_rng(cfg.seed + 1000)
        self.sources = {}
        for s in CORTICAL_SOURCES.values():
            pos = np.asarray(s.pos) + rng_s.uniform(-0.006, 0.006, 3)
            ori = np.asarray(s.ori) + rng_s.uniform(-0.2, 0.2, 3)
            ori = ori / np.linalg.norm(ori)
            self.sources[s.name] = CorticalSource(s.name, tuple(pos), tuple(ori),
                                                  s.band_hz, s.amplitude_nm, s.kind)
        self.eeg_names, self.eeg_gain = self._leadfield_matrix()  # V/(A*m)
        tmr_pos, tmr_nrm = head.tmr_geometry()
        self.tmr_gain = {
            name: head.mag_leadfield(s, tmr_pos, tmr_nrm)  # T/(A*m)
            for name, s in self.sources.items()
        }
        # frontal-heavy blink topography (uV per unit blink)
        self.blink_topo = self._blink_topographies()

    def _leadfield_matrix(self):
        names = list(self.head.eeg_leadfield(self.sources["V1"]).keys())
        gains = {name: np.array([self.head.eeg_leadfield(s)[n] for n in names])
                 for name, s in self.sources.items()}
        return names, gains

    def _errp_topography(self) -> np.ndarray:
        """ErrP/ERN is maximal at fronto-central sites (Fz/Cz)."""
        from backend.physics.head_model import _electrode_set

        elec = _electrode_set(self.head.electrode_r)
        ref = np.array([0.02, 0.0, 0.075])  # between Fz and Cz
        d = np.stack([np.linalg.norm(p - ref) for p in elec.values()])
        return np.exp(-d / 0.06)  # (16,)

    def _blink_topographies(self) -> np.ndarray:
        """Blink artifact decays with distance from the frontal poles."""
        from backend.physics.head_model import _electrode_set

        elec = _electrode_set(self.head.electrode_r)
        fp_mid = np.array([0.071, 0.0, 0.056])  # Fpz
        d = np.stack([np.linalg.norm(p - fp_mid) for p in elec.values()])
        return np.exp(-d / 0.045)  # (16,)

    # -- trial generation ----------------------------------------------------
    def trial(
        self,
        label: int,
        rng: np.random.Generator,
        command: str | None = None,
        errp: bool = False,
    ) -> TrialData:
        t_fast = np.arange(int(TRIAL_S * FS_EEG)) / FS_EEG
        n_fast = t_fast.size
        cfg = self.cfg

        # ---- neural source waveforms (nA*m units) ----
        alpha_wave = cfg.alpha_nm * np.sin(2 * np.pi * 10.0 * t_fast + rng.uniform(0, 6))
        alpha_wave *= 1.0 + 0.4 * np.sin(2 * np.pi * 0.7 * t_fast + rng.uniform(0, 6))
        if label == 1:
            # target: subtle occipital alpha synchronization + weak P300
            alpha_wave = alpha_wave + cfg.alpha_nm * 0.5 * np.exp(
                -0.5 * ((t_fast - 0.6) / 0.35) ** 2
            ) * np.sin(2 * np.pi * 10.0 * t_fast)
            p3 = cfg.p300_gain * 12.0 * _p300(t_fast, 0.05)  # nA*m
        else:
            p3 = np.zeros_like(t_fast)
        mu_wave = cfg.mu_nm * np.sin(2 * np.pi * 10.0 * t_fast + rng.uniform(0, 6)) * (
            1 - 0.15 * _p300(t_fast, 0.05)
        )

        # ---- EEG: leadfield x sources + artifacts ----
        eeg = (
            np.outer(self.eeg_gain[OCCIPITAL_ALPHA.name], alpha_wave) * 1e-9 * 1e6
            + np.outer(self.eeg_gain[V1.name], p3) * 1e-9 * 1e6
            + np.outer(self.eeg_gain[V4.name], p3 * 0.5) * 1e-9 * 1e6
            + np.outer(self.eeg_gain[MOTOR_MU.name], mu_wave) * 1e-9 * 1e6
        )  # uV
        # ongoing cortical background: broadband 1/sqrt(f) activity
        # (real EEG carries 10-25 uV of ongoing rhythms the classifier
        # must survive — this is what makes single-trial detection hard)
        freqs = np.fft.rfftfreq(n_fast, d=1.0 / FS_EEG)
        bg_asd = 2.2 * np.sqrt(8.0 / np.maximum(freqs, FS_EEG / n_fast))  # uV/rtHz
        bg_asd[0] = 0.0
        for i in range(eeg.shape[0]):
            ph = rng.uniform(0, 2 * np.pi, freqs.size)
            eeg[i] += np.fft.irfft(
                bg_asd * np.sqrt(n_fast * FS_EEG / 2) * np.exp(1j * ph), n=n_fast
            )
        # per-electrode interface noise (1/f) and gain jitter
        for i in range(eeg.shape[0]):
            z = rng.standard_normal(n_fast)
            z -= z.mean()
            spec = np.fft.rfft(z)
            asd = cfg.electrode_1f_uv * np.sqrt(1.0 / np.maximum(freqs, 0.5))
            asd[0] = 0.0
            spec = spec * asd * np.sqrt(FS_EEG / 2.0)
            eeg[i] += np.fft.irfft(spec, n=n_fast)
            eeg[i] *= float(np.sqrt(100.0 / (100.0 + cfg.impedance_kohm[i])))
        # mains + harmonics (common-mode leakage scaled by impedance)
        mains = _mains(t_fast, cfg.mains_uv, cfg.mains_harmonics, rng)
        eeg += mains[None, :] * (
            0.3 + 0.004 * np.array(cfg.impedance_kohm)[:, None]
        )
        # EOG blinks with frontal topography
        n_blinks = rng.poisson(cfg.blink_rate_hz * TRIAL_S)
        onsets = rng.uniform(0.0, TRIAL_S - 0.3, size=n_blinks)
        blinks = _blink(t_fast, onsets, FS_EEG) * rng.uniform(50, 150)
        eeg += np.outer(self.blink_topo, blinks)
        # error-related potential on error feedback (fronto-central)
        if errp:
            errp_topo = self._errp_topography()
            eeg += np.outer(errp_topo, 20.0 * _errp(t_fast, 0.15))
        # head-motion EEG artifact (electrode-gel shear) -> correlated with IMU
        motion = _motion_trace(t_fast, cfg, rng)
        eeg += np.outer(
            8.0 * np.sqrt(np.array(cfg.impedance_kohm) / 50.0), np.gradient(motion) * FS_EEG
        )

        # ---- magnetic envelope: signal + module noise + motion artifact ----
        mag = np.outer(self.tmr_gain[OCCIPITAL_ALPHA.name], alpha_wave) * 1e-9 * 1e15  # fT
        if label == 1:
            # event-related alpha synchronization ...
            mag += np.outer(self.tmr_gain[OCCIPITAL_ALPHA.name], 1.5 * cfg.alpha_nm * np.exp(
                -0.5 * ((t_fast - 0.6) / 0.35) ** 2
            ) * np.sin(2 * np.pi * 10.0 * t_fast)) * 1e-9 * 1e15
            # ... plus the evoked neuromagnetic field to the oddball
            # (MEG evoked fields to visual targets are 200-500 fT)
            gp = self.tmr_gain[OCCIPITAL_ALPHA.name]
            gp = gp / (np.abs(gp).max() + 1e-30)
            evoked_ft = 400.0 * np.exp(-0.5 * ((t_fast - 0.32) / 0.12) ** 2) - 250.0 * np.exp(
                -0.5 * ((t_fast - 0.50) / 0.15) ** 2
            )
            mag += np.outer(gp, evoked_ft)
        # Earth-field residual x head rotation (before IMU cancellation)
        rot_rad = np.deg2rad(motion)
        self.last_motion_deg = motion  # exposed for QA / virtual lab
        for i in range(mag.shape[0]):
            proj = 1.0 + 0.4 * np.sin(i * 1.7)
            mag[i] += cfg.earth_residual_pt * 1e3 * proj * rot_rad  # pT -> fT
        # module white noise (input-referred envelope floor)
        mag += MAG_ENVELOPE_ASD_FT * np.sqrt(FS_MAG / 2.0) * rng.standard_normal(mag.shape)

        # ---- IMU (200 Hz): the motion reference for adaptive cancellation ----
        t_imu = np.arange(int(TRIAL_S * FS_IMU)) / FS_IMU
        motion_imu = np.interp(t_imu, t_fast, motion)
        gyro = np.zeros((3, t_imu.size))
        gyro[2] = np.gradient(motion_imu) * FS_IMU  # yaw rate, deg/s
        gyro[0] = gyro[2] * 0.3
        gyro += 0.005 * rng.standard_normal(gyro.shape)
        accel = np.zeros((3, t_imu.size))
        accel[0] = np.gradient(np.gradient(motion_imu) * FS_IMU) * FS_IMU * 1e-3
        accel[2] = 1.0 + 0.002 * motion_imu  # gravity projection
        accel += 0.002 * rng.standard_normal(accel.shape)

        # ---- sEMG ----
        n_semg = int(TRIAL_S * FS_SEMG)
        semg = 6.0 * rng.standard_normal((4, n_semg))
        if command is not None:
            semg += _semg_burst(n_semg, FS_SEMG, rng)
        elif label == 1 and rng.random() < 0.5:
            # weak covert sub-vocalization on detected targets (subtle cue)
            semg += 0.10 * _semg_burst(n_semg, FS_SEMG, rng)
        elif rng.random() < 0.12:
            # spontaneous bursts on non-target trials (false positives)
            semg += 0.3 * _semg_burst(n_semg, FS_SEMG, rng)

        # ---- fNIRS (10 Hz): delayed hemodynamic response on target ----
        t_fn = np.arange(int(TRIAL_S * FS_FNIRS)) / FS_FNIRS
        hrf = _canonical_hrf(t_fn, cfg.fnirs_lag_s) if label == 1 else np.zeros_like(t_fn)
        spont = 0.16 * np.sin(2 * np.pi * 0.1 * t_fn + rng.uniform(0, 6)) * (
            1.0 + 0.3 * rng.standard_normal((2, 1)))
        hbo = cfg.fnirs_hbo_uM * hrf + spont + 0.05 * rng.standard_normal((2, t_fn.size))
        hbr = -0.35 * cfg.fnirs_hbo_uM * hrf - 0.6 * spont + 0.05 * rng.standard_normal(
            (2, t_fn.size)
        )

        # ---- IR thermal (5 Hz): slow drift + target-evoked rise ----
        t_th = np.arange(int(TRIAL_S * FS_THERMAL)) / FS_THERMAL
        thermal = cfg.thermal_drift_c_per_min * t_th / 60.0
        if label == 1:
            thermal = thermal + 0.02 * np.exp(-0.5 * ((t_th - 1.5) / 0.8) ** 2)
        thermal = thermal + 0.01 * rng.standard_normal(t_th.size)
        thermal = thermal[None, :]

        # ---- pupillometry (20 Hz): dilation on target ----
        t_pu = np.arange(int(TRIAL_S * FS_PUPIL)) / FS_PUPIL
        pupil = np.full(t_pu.size, cfg.pupil_baseline_mm)
        if label == 1:
            pupil = pupil + cfg.pupil_dilation_mm * np.exp(
                -0.5 * ((t_pu - 1.2) / 0.5) ** 2
            )
        pupil = pupil + 0.05 * rng.standard_normal(t_pu.size)

        return TrialData(
            eeg_uv=eeg,
            mag_ft=mag,
            semg_uv=semg,
            fnirs_hbo_uM=hbo,
            fnirs_hbr_uM=hbr,
            thermal_c=thermal,
            pupil_mm=pupil,
            imu_gyro_dps=gyro,
            imu_accel_g=accel,
            label=label,
            subject_id=cfg.subject_id,
            command=command,
        )


def make_subject_pool(n_subjects: int, base_seed: int = 1234) -> list[VirtualSubject]:
    """Domain-randomized population for training / ablation / transfer."""
    rng = np.random.default_rng(base_seed)
    return [
        VirtualSubject(SubjectConfig.randomize(i, rng)) for i in range(n_subjects)
    ]
