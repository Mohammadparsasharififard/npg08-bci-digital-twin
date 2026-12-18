"""Magnetic module digital twin — TMR array + 2f piezoelectric flux chopper
+ magnetic shaking + digital lock-in (Phase 2b).

Physical chain being simulated (all parameters are explicit and realistic):

1. **TMR sensor array** — N spin-valve tunnel-magnetoresistance sensors.
   Each has a white noise floor (default 5 pT/sqrt(Hz)) plus 1/f noise below
   a corner frequency (default 500 Hz). Summing N aligned sensors improves
   the array floor by sqrt(N) (white noise averaging).

2. **Metglas flux concentrator + 2f piezoelectric chopper** — two
   anti-phase piezos (driven at 10 kHz) modulate the concentrator gap. The
   gap is a *quadratic* function of piezo displacement, so the flux gain
   oscillates at 2f = 20 kHz while the 10 kHz mechanical vibration itself
   cancels between the anti-phase pair (residual modeled explicitly,
   default -40 dB). The signal field is therefore up-converted to 20 kHz
   sidebands, where the TMR noise is purely white — this is how the chopper
   bypasses 1/f noise and piezo electrical feedthrough.

3. **Magnetic shaking** — an orthogonal coil drives the Metglas at
   1.2 kHz with a large dither. This linearizes the domain-wall (hysteresis)
   response, suppressing Barkhausen step noise; the model implements
   Barkhausen as a random-telegraph flux process whose step amplitude drops
   with shaking enabled (domain walls dithered over the hysteresis branch).

4. **Digital lock-in amplifier** referenced to 2f = 20 kHz (the same
   hardware clock as the piezo drive). Mixing + low-pass recovers the
   alpha-band envelope; the 1/f component of sensor noise never enters the
   pass band.

All field amplitudes are in fT at the array (input-referred unless stated).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sp_signal

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChopperConfig:
    fs_hz: float = 64_000.0        # sample rate of the magnetic chain
    piezo_hz: float = 10_000.0     # piezo drive (resonance)
    mod_depth: float = 0.90        # gap modulation depth m
    concentrator_gain: float = 15.0  # Metglas flux concentration factor
    n_sensors: int = 8             # parallel TMR array
    sensor_noise_pT: float = 5.0   # per-sensor white floor, pT/sqrt(Hz)
    corner_1f_hz: float = 500.0    # 1/f corner of a single TMR
    shake_hz: float = 1_200.0      # magnetic shaking (hysteresis dither)
    shake_amp_pt: float = 200.0    # shaking field at the concentrator (pT)
    bark_rate_hz: float = 60.0     # Barkhausen telegraph events / s
    bark_step_pT: float = 120.0    # Barkhausen flux step (unshaken)
    bark_metglas_lp_hz: float = 12.0  # domain-wall low-pass response
    antiphase_suppression_db: float = 40.0  # dual anti-phase piezo cancellation
    lockin_tc_s: float = 0.006     # lock-in low-pass time constant (s); 4 cascaded
    adc_bits: int = 24

    @property
    def mod_hz(self) -> float:
        """Flux modulation frequency 2f (gap ~ displacement^2)."""
        return 2.0 * self.piezo_hz


# ---------------------------------------------------------------------------
# noise sources
# ---------------------------------------------------------------------------

def tmr_sensor_noise(cfg: ChopperConfig, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n_sensors, n) TMR output noise in pT: 1/f below the corner,
    white floor above (per sensor, independent). One-sided-ASD frequency
    synthesis: X_k = ASD(f_k) * sqrt(n*fs/2) * exp(j*phi) reproduces the
    target amplitude spectral density exactly (verified by Welch in tests)."""
    freqs = np.fft.rfftfreq(n, d=1.0 / cfg.fs_hz)
    freqs_safe = np.maximum(freqs, cfg.fs_hz / n)
    asd = np.where(
        freqs_safe >= cfg.corner_1f_hz,
        cfg.sensor_noise_pT,
        cfg.sensor_noise_pT * np.sqrt(cfg.corner_1f_hz / freqs_safe),
    )
    asd[0] = 0.0
    phases = rng.uniform(0, 2 * np.pi, size=(cfg.n_sensors, freqs.size))
    spec = np.sqrt(n * cfg.fs_hz / 2.0) * asd[None, :] * np.exp(1j * phases)
    return np.fft.irfft(spec, n=n, axis=1)


def piezo_feedthrough(cfg: ChopperConfig, n: int) -> np.ndarray:
    """Residual 10 kHz mechanical feedthrough after the anti-phase pair (pT).
    Sits far outside the 20 kHz lock-in band; kept for waveform realism."""
    t = np.arange(n) / cfg.fs_hz
    amp_pt = cfg.sensor_noise_pT * 1e4  # raw feedthrough is huge (~50 nT) ...
    amp_pt *= 10 ** (-cfg.antiphase_suppression_db / 20.0)  # ... canceled by the pair
    return amp_pt * np.sin(2 * np.pi * cfg.piezo_hz * t)


def shake_field(cfg: ChopperConfig, n: int) -> np.ndarray:
    """Magnetic shaking field passing the concentrator (pT). Appears as a
    strong 1.2 kHz carrier in the raw stream — rejected by the lock-in."""
    t = np.arange(n) / cfg.fs_hz
    return cfg.shake_amp_pt * np.sin(2 * np.pi * cfg.shake_hz * t)


def barkhausen(
    cfg: ChopperConfig, n: int, shaking: bool, rng: np.random.Generator
) -> np.ndarray:
    """Barkhausen flux avalanches (pT): domain-wall snaps modeled as bounded
    decaying pulses with the Metglas low-pass response — a stationary, net-
    zero process (unlike a random walk). Shaking dithers the domain walls
    across the hysteresis branch, shrinking the avalanche amplitude ~10x."""
    step_pt = cfg.bark_step_pT * (0.1 if shaking else 1.0)
    n_events = rng.poisson(cfg.bark_rate_hz * n / cfg.fs_hz)
    starts = rng.integers(0, n, size=n_events)
    signs = rng.choice([-1.0, 1.0], size=n_events)
    tau_s = 1.0 / (2 * np.pi * cfg.bark_metglas_lp_hz)
    decay = np.exp(-np.arange(n) / (tau_s * cfg.fs_hz))
    decay = decay[: int(5 * tau_s * cfg.fs_hz)]  # 5 time constants is enough
    flux = np.zeros(n)
    for s0, sg in zip(starts, signs, strict=True):
        end = min(n, s0 + decay.size)
        flux[s0:end] += sg * step_pt * decay[: end - s0]
    return flux


# ---------------------------------------------------------------------------
# lock-in demodulation
# ---------------------------------------------------------------------------

def lock_in_demodulate(
    y: np.ndarray, fs: float, mod_hz: float, tc_s: float
) -> np.ndarray:
    """Mix y with the 2f reference and low-pass (single pole, time constant
    tc_s). Returns the recovered envelope (X channel) scaled such that the
    chopper modulation factor (m/2) is normalized out."""
    t = np.arange(y.shape[-1]) / fs
    ref = np.cos(2 * np.pi * mod_hz * t)
    mixed = y * ref
    return 2.0 * lockin_lpf(mixed, fs, tc_s)


def onepole_lpf(x: np.ndarray, fs: float, tc_s: float) -> np.ndarray:
    """Single-pole IIR low-pass (scipy implementation, fast)."""
    a = 1.0 - np.exp(-1.0 / (fs * tc_s))
    return sp_signal.lfilter([a], [1.0, -(1.0 - a)], x, axis=-1)


def lockin_lpf(x: np.ndarray, fs: float, tc_s: float, order: int = 4) -> np.ndarray:
    """Lock-in post-mixer low-pass: cascaded single-pole stages (4th order,
    as in commercial digital lock-ins) — steep rejection of the shaking
    feedthrough and 2f residuals while passing the alpha band."""
    out = x
    for _ in range(order):
        out = onepole_lpf(out, fs, tc_s)
    return out


# ---------------------------------------------------------------------------
# end-to-end capture simulation
# ---------------------------------------------------------------------------

@dataclass
class CaptureResult:
    raw_pt: np.ndarray        # (n_sensors, n) raw TMR output, pT
    demod_pt: np.ndarray      # (n,) lock-in recovered envelope, pT
    signal_pt: np.ndarray     # (n,) ground-truth signal (for SNR scoring)
    snr_db: float             # spectral peak SNR of the recovered alpha
    floor_ft_per_rthz: float  # input-referred noise floor of the chain
    mod_hz: float


def simulate_capture(
    signal_ft: np.ndarray,
    cfg: ChopperConfig | None = None,
    *,
    shaking: bool = True,
    ambient_ft: np.ndarray | None = None,
    seed: int = 42,
    peak_hz_hint: float | None = None,
) -> CaptureResult:
    """Full chain: signal (fT at array) -> gap-modulated concentrator ->
    TMR array noise + feedthrough + shake + Barkhausen -> sum -> 24-bit ADC
    -> 20 kHz lock-in -> input-referred envelope (fT).

    ``signal_ft``/``ambient_ft`` are (n,) / (n_sensors, n) fields at the
    array in fT. ``peak_hz_hint`` scores the SNR of that spectral line
    (use the expected signal frequency; None = strongest in-band line).
    """
    cfg = cfg or ChopperConfig()
    n = signal_ft.size
    t = np.arange(n) / cfg.fs_hz
    rng = np.random.default_rng(seed)
    signal_pt = signal_ft * 1e-3  # pT
    mod = 1.0 + cfg.mod_depth * np.cos(2 * np.pi * cfg.mod_hz * t)
    gain = cfg.concentrator_gain  # static concentrator gain

    per_sensor = np.zeros((cfg.n_sensors, n))
    noise = tmr_sensor_noise(cfg, n, rng)
    for s in range(cfg.n_sensors):
        # parallel array: every TMR sees the same concentrator field
        # (signal, shake, ambient are common-mode full amplitude), while
        # each sensor contributes independent electronic noise
        sig = signal_pt
        bark = barkhausen(cfg, n, shaking, rng)
        shake = shake_field(cfg, n) if shaking else 0.0
        per_sensor[s] = gain * mod * (sig + shake) + noise[s] + bark
        per_sensor[s] += piezo_feedthrough(cfg, n)
        if ambient_ft is not None:
            per_sensor[s] += gain * mod * (ambient_ft[s] * 1e-3)
    # sensor sum: signal adds coherently, noise incoherently (sqrt(N))
    y = per_sensor.sum(axis=0)
    # 24-bit ADC over the full-scale range of the chain
    adc_fullscale_pt = 1e5  # 100 nT full scale
    lsb = adc_fullscale_pt / (2 ** (cfg.adc_bits - 1))
    y = np.round(y / lsb) * lsb

    demod_pt = lock_in_demodulate(y, cfg.fs_hz, cfg.mod_hz, cfg.lockin_tc_s)
    # the recovered envelope carries n_sensors * gain * mod_depth / 2 of the
    # summed signal; normalize back to input-referred fT
    demod_ft = demod_pt / (cfg.n_sensors * gain * cfg.mod_depth) * 1e3

    snr_db, floor_ft = _spectral_snr(
        demod_ft, cfg.fs_hz, peak_hz_hint=peak_hz_hint, exclude_transient_s=0.5
    )
    return CaptureResult(
        raw_pt=per_sensor,
        demod_pt=demod_pt,
        signal_pt=signal_pt,
        snr_db=snr_db,
        floor_ft_per_rthz=floor_ft,
        mod_hz=cfg.mod_hz,
    )


def _spectral_snr(
    x: np.ndarray,
    fs: float,
    peak_hz_hint: float | None = None,
    exclude_transient_s: float = 0.5,
    band_hz: tuple[float, float] = (1.0, 20.0),
) -> tuple[float, float]:
    """Spectral SNR (dB) of the dominant line inside the analysis band
    (default 1-30 Hz, i.e. the lock-in passband) vs the mean power of the
    remaining in-band bins, plus the measured floor in fT/sqrt(Hz). With
    ``peak_hz_hint`` the peak is searched within +-2 Hz of the hint."""
    i0 = int(exclude_transient_s * fs)
    seg = np.ascontiguousarray(x[i0:])
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / fs)
    band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    in_band = np.nonzero(band)[0]
    if peak_hz_hint is None:
        k = in_band[int(np.argmax(spec[in_band]))]
    else:
        # nearest bin to the hint (a wide search window would add a
        # selection-bias of +10log10(#bins) to the SNR)
        k = in_band[np.argmin(np.abs(freqs[in_band] - peak_hz_hint))]
    # in-band noise floor: all analysis-band bins except +-3 around the peak
    floor_bins = in_band[np.abs(in_band - k) > 3]
    floor_power = float(spec[floor_bins].mean())
    # Hann window: E|X_k|^2 = sigma^2 * sum(w^2) = sigma^2 * (3/8)N and
    # sigma^2 = ASD^2 * fs/2  =>  ASD = sqrt(16 * P / (3 N fs))
    n_seg = seg.size
    floor_asd_ft = np.sqrt(16.0 * floor_power / (3.0 * n_seg * fs))
    snr = 10.0 * np.log10(spec[k] / floor_power)
    return float(snr), float(floor_asd_ft)


def simulate_alpha_capture(
    alpha_amp_ft: float = 300.0,
    duration_s: float = 2.0,
    alpha_hz: float = 10.0,
    cfg: ChopperConfig | None = None,
    shaking: bool = True,
    seed: int = 42,
) -> CaptureResult:
    """Convenience wrapper: recover a 10 Hz alpha wave of the given fT
    amplitude through the full chopping chain (the headline experiment)."""
    cfg = cfg or ChopperConfig()
    n = int(duration_s * cfg.fs_hz)
    t = np.arange(n) / cfg.fs_hz
    alpha = alpha_amp_ft * np.sin(2 * np.pi * alpha_hz * t)
    return simulate_capture(
        alpha, cfg, shaking=shaking, seed=seed, peak_hz_hint=alpha_hz
    )
