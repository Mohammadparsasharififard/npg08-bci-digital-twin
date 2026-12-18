"""IMU-adaptive real-time motion-artifact cancellation (Phase 3a).

Strips head-movement artifacts from the 100 fT magnetic channel and the
EEG using the 9-axis IMU as a reference, with two classic adaptive
filters implemented from scratch (sample-by-sample, causal, streaming):

- **LMS** (normalized least-mean-squares): O(M) per sample, robust default.
- **RLS** (recursive least squares, forgetting factor): O(M^2) per sample,
  converges an order of magnitude faster than LMS at the cost of compute.

The IMU gyro (deg/s) and accelerometer channels are resampled to the
signal rate and used as the adaptive reference vector; the filter learns
the linear transfer from head motion to the artifact seen by each sensor
and subtracts it. What remains is the neural signal.

Real-time budget: pure NumPy row operations, no FFT, no batching — the
same code path a firmware implementation would take.
"""

from __future__ import annotations

import numpy as np


class LMSFilter:
    """Normalized LMS adaptive canceller with M reference taps."""

    def __init__(self, n_ref: int, n_taps: int = 8, step: float = 0.2):
        self.n_ref = n_ref
        self.n_taps = n_taps
        self.step = step
        self.w = np.zeros((n_ref * n_taps,))

    def process(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """x: (n,) primary signal; ref: (n_ref, n) reference channels.
        Returns the error (cleaned) signal, causally, sample by sample."""
        ref = np.atleast_2d(ref)
        n = x.size
        out = np.empty(n)
        history = np.zeros((ref.shape[0], self.n_taps))
        for i in range(n):
            history = np.concatenate([ref[:, i : i + 1], history[:, :-1]], axis=1)
            r = history.T.reshape(-1)  # tap-major: [ref(i), ref(i-1), ...]
            y = float(self.w @ r)
            e = x[i] - y
            p = float(r @ r) + 1e-9
            self.w += self.step * e * r / p
            out[i] = e
        return out

    def reset(self) -> None:
        self.w[:] = 0.0


class RLSFilter:
    """Recursive least-squares adaptive canceller with forgetting factor."""

    def __init__(self, n_ref: int, n_taps: int = 4, lam: float = 0.995, delta: float = 1e-2):
        m = n_ref * n_taps
        self.n_ref = n_ref
        self.n_taps = n_taps
        self.lam = lam
        self.w = np.zeros(m)
        self.p = np.eye(m) / delta

    def process(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        ref = np.atleast_2d(ref)
        n = x.size
        out = np.empty(n)
        history = np.zeros((ref.shape[0], self.n_taps))
        for i in range(n):
            history = np.concatenate([ref[:, i : i + 1], history[:, :-1]], axis=1)
            r = history.T.reshape(-1)
            y = float(self.w @ r)
            e = x[i] - y
            k = self.p @ r / (self.lam + float(r @ self.p @ r))
            self.w = self.w + k * e
            self.p = (self.p - np.outer(k, r @ self.p)) / self.lam
            out[i] = e
        return out

    def reset(self) -> None:
        m = self.w.size
        self.w[:] = 0.0
        self.p = np.eye(m) / 1e-2


def imu_reference(
    gyro: np.ndarray, accel: np.ndarray, fs_out: float, fs_imu: float, n_out: int
) -> np.ndarray:
    """Resample the IMU to the signal rate. Only the 3 gyro axes are used as
    the adaptive reference: the accelerometer is dominated by the static
    gravity projection (a near-constant regressor that would let the filter
    absorb slow neural drift and evoked low-frequency structure), while the
    motion artifact in both EEG (electrode shear) and the magnetic envelope
    (Earth-field residual x rotation) is angular-rate coupled."""
    del accel
    t_imu = np.arange(gyro.shape[1]) / fs_imu
    t_out = np.arange(n_out) / fs_out
    ref = np.vstack([np.interp(t_out, t_imu, gyro[c]) for c in range(3)])
    return ref


def cancel_motion(
    signal: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    fs: float,
    fs_imu: float,
    method: str = "rls",
    n_taps: int = 8,
) -> dict[str, np.ndarray]:
    """Clean one signal channel with the IMU reference.

    Returns {'clean': (n,), 'artifact': (n,)} where clean + artifact = signal
    (up to the adaptive filter's causal convergence transient).
    """
    ref = imu_reference(gyro, accel, fs, fs_imu, signal.size)
    n = signal.size
    filt = (
        RLSFilter(ref.shape[0], n_taps)
        if method == "rls"
        else LMSFilter(ref.shape[0], n_taps)
    )
    clean = filt.process(signal[:n], ref[:, :n])
    return {"clean": clean, "artifact": signal[:n] - clean}


def cancellation_gain_db(
    dirty: np.ndarray, clean: np.ndarray, fs: float = 250.0, band_hz: float = 5.0
) -> float:
    """Artifact-power reduction in dB: how much of the dirt was removed,
    measured in the motion band (default 0-5 Hz)."""
    import scipy.signal as sps

    b, a = sps.butter(3, band_hz, btype="low", fs=fs)
    d = sps.filtfilt(b, a, dirty)
    c = sps.filtfilt(b, a, clean)
    return float(10.0 * np.log10(d.var() / (c.var() + 1e-30)))


class MultiOutputRLS:
    """RLS with a shared reference and independent outputs (vectorized
    across channels): the Kalman gain depends only on the reference, so
    one P matrix serves all sensor channels. Exact for our use case
    (common IMU reference, independent artifact transfer per channel)."""

    def __init__(self, n_ref: int, n_out: int, n_taps: int = 4, lam: float = 0.995):
        m = n_ref * n_taps
        self.n_ref, self.n_taps, self.n_out = n_ref, n_taps, n_out
        self.lam = lam
        self.w = np.zeros((n_out, m))
        self.p = np.eye(m) * 100.0

    def process(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """x: (n_out, n) primary channels; ref: (n_ref, n) shared reference.
        Returns the cleaned (n_out, n) signals, causally."""
        n = x.shape[1]
        out = np.empty_like(x)
        history = np.zeros((ref.shape[0], self.n_taps))
        for i in range(n):
            history = np.concatenate([ref[:, i : i + 1], history[:, :-1]], axis=1)
            r = history.T.reshape(-1)
            pr = self.p @ r
            denom = self.lam + float(r @ pr)
            k = pr / denom
            e = x[:, i] - self.w @ r
            self.w = self.w + np.outer(e, k)
            self.p = (self.p - np.outer(k, pr)) / self.lam
            out[:, i] = e
        return out


def cancel_motion_multichannel(
    signals: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    fs: float,
    fs_imu: float,
    n_taps: int = 8,
) -> np.ndarray:
    """Clean a whole sensor block (n_ch, n) against the IMU reference."""
    ref = imu_reference(gyro, accel, fs, fs_imu, signals.shape[1])
    filt = MultiOutputRLS(ref.shape[0], signals.shape[0], n_taps=n_taps)
    return filt.process(signals, ref)
