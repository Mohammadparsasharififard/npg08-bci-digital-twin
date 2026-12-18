"""Regenerate the Phase-2 physics paper outputs (tables + figures).

Every number and figure in paper_outputs/ is produced by executing this
module — no hardcoded results. Run:

    python -m backend.physics.run_paper_physics
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from backend.physics.magnetic_sim import (
    ChopperConfig,
    _spectral_snr,
    barkhausen,
    simulate_alpha_capture,
    tmr_sensor_noise,
)

OUT = Path(__file__).resolve().parents[2] / "paper_outputs"
plt.rcParams.update({
    "figure.dpi": 300,
    "font.size": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def tmr_noise_figure() -> dict[str, float]:
    cfg = ChopperConfig()
    n = int(8.0 * cfg.fs_hz)
    rng = np.random.default_rng(1)
    noise = tmr_sensor_noise(cfg, n, rng)
    f, p = signal.welch(noise[0], fs=cfg.fs_hz, nperseg=16384)
    asd = np.sqrt(p)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.loglog(f[1:], asd[1:] * 1e3, lw=0.7, color="#1a72c2")
    ax.axvline(cfg.corner_1f_hz, color="#c2341a", ls="--", lw=0.8,
               label=f"1/f corner ({cfg.corner_1f_hz:.0f} Hz)")
    ax.axhline(cfg.sensor_noise_pT * 1e3, color="#333", ls=":", lw=0.8,
               label=f"white floor ({cfg.sensor_noise_pT*1e3:.0f} fT/rtHz)")
    ax.axvline(cfg.mod_hz, color="#2a8f2a", ls="--", lw=0.8,
               label=f"2f chopping band ({cfg.mod_hz/1e3:.0f} kHz)")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("ASD (fT/sqrt(Hz))")
    ax.set_title("TMR sensor noise: 1/f below the corner, white above\n"
                 "(the 2f chopper detects in the white band)", fontsize=8)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_tmr_noise_asd.png")
    plt.close(fig)
    def at(hz):
        return float(asd[np.argmin(np.abs(f - hz))])
    return {"asd_10hz_fT": at(10.0) * 1e3, "asd_20khz_fT": at(20_000) * 1e3}


def alpha_recovery_figure() -> dict[str, float]:
    cfg = ChopperConfig()
    res = simulate_alpha_capture(alpha_amp_ft=500.0, duration_s=10.0, seed=7)
    d = res.demod_pt / (cfg.n_sensors * cfg.concentrator_gain * cfg.mod_depth) * 1e3
    fs = cfg.fs_hz
    seg = d[int(0.5 * fs):]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / fs)
    band = (freqs >= 0.5) & (freqs <= 40.0)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(freqs[band], spec[band] / (seg.size / 4), lw=0.7, color="#1a72c2")
    ax.axvline(10.0, color="#c2341a", ls="--", lw=0.8, label="alpha line (10 Hz)")
    ax.axhline(res.floor_ft_per_rthz * np.sqrt(1.5), color="#333", ls=":", lw=0.8,
               label=f"measured floor {res.floor_ft_per_rthz:.0f} fT/rtHz")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("amplitude (fT)")
    ax.set_title(f"Lock-in recovery of a 500 fT alpha wave\n"
                 f"spectral SNR = {res.snr_db:.1f} dB (10 s integration)", fontsize=8)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_alpha_recovery.png")
    plt.close(fig)
    snr200 = simulate_alpha_capture(alpha_amp_ft=200.0, duration_s=10.0, seed=7).snr_db
    return {"snr_500fT_db": res.snr_db, "snr_200ft_db": snr200,
            "floor_fT_per_rthz": res.floor_ft_per_rthz}


def sqrt_n_figure() -> dict[str, float]:
    ns = [1, 2, 4, 8]
    snrs = []
    for n in ns:
        vals = [simulate_alpha_capture(
            alpha_amp_ft=500.0, duration_s=8.0, cfg=ChopperConfig(n_sensors=n), seed=s
        ).snr_db for s in (21, 22, 23)]
        snrs.append(float(np.mean(vals)))
    theory = [snrs[0] + 10 * np.log10(n) for n in ns]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(ns, snrs, "o-", color="#1a72c2", label="measured SNR")
    ax.plot(ns, theory, "s--", color="#c2341a", label="10*log10(N) scaling")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("parallel TMR sensors N")
    ax.set_ylabel("alpha SNR (dB)")
    ax.set_title("sqrt(N) white-noise reduction of the TMR array", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sqrtn.png")
    plt.close(fig)
    return {"snr_n1_db": snrs[0], "snr_n8_db": snrs[3], "gain_db": snrs[3] - snrs[0]}


def one_over_f_bypass_figure() -> dict[str, float]:
    """Lock-in detection at 2f vs direct baseband detection."""
    cfg = ChopperConfig()
    fs = 250.0
    n = int(10.0 * fs)
    rng = np.random.default_rng(5)
    alpha = 500.0 * np.sin(2 * np.pi * 10.0 * np.arange(n) / fs)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    asd = (cfg.sensor_noise_pT * np.sqrt(cfg.n_sensors) * np.sqrt(
        cfg.corner_1f_hz / np.maximum(freqs, fs / n)))
    asd[0] = 0.0
    phases = rng.uniform(0, 2 * np.pi, freqs.size)
    noise_ft = 1e3 * np.fft.irfft(
        asd * np.sqrt(n * fs / 2) * np.exp(1j * phases), n=n)
    direct_snr, _ = _spectral_snr(alpha + noise_ft, fs, peak_hz_hint=10.0)
    lockin = simulate_alpha_capture(alpha_amp_ft=500.0, duration_s=10.0, seed=5)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    bars = ax.bar(["direct baseband\n(1/f dominated)", "2f chopper +\nlock-in"],
                  [direct_snr, lockin.snr_db], color=["#c2341a", "#1a72c2"], width=0.5)
    ax.bar_label(bars, fmt="%.1f dB", fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("alpha SNR (dB)")
    ax.set_title("1/f bypass: the 2f chopper moves detection\n"
                 "into the white-noise band", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_1f_bypass.png")
    plt.close(fig)
    return {"direct_snr_db": direct_snr, "lockin_snr_db": lockin.snr_db,
            "improvement_db": lockin.snr_db - direct_snr}


def barkhausen_table() -> dict[str, float]:
    cfg = ChopperConfig()
    n = int(10.0 * cfg.fs_hz)
    rng = np.random.default_rng(2)
    p_shaken = barkhausen(cfg, n, True, rng).var()
    rng = np.random.default_rng(2)
    p_free = barkhausen(cfg, n, False, rng).var()
    return {"barkhausen_power_unshaken_pT2": p_free,
            "barkhausen_power_shaken_pT2": p_shaken,
            "suppression_factor": p_free / p_shaken}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data: dict[str, dict] = {}
    for name, fn in [
        ("tmr_noise", tmr_noise_figure),
        ("alpha_recovery", alpha_recovery_figure),
        ("sqrt_n", sqrt_n_figure),
        ("one_over_f_bypass", one_over_f_bypass_figure),
        ("barkhausen", barkhausen_table),
    ]:
        print(f"running {name} ...")
        data[name] = fn()

    flat = {"experiment (all values measured, not assumed)": ""}
    for name, d in data.items():
        for k, v in d.items():
            flat[f"{name}.{k}"] = round(float(v), 3)
    df = pd.DataFrame([flat])
    df.to_csv(OUT / "physics_summary.csv", index=False)
    print("saved:", sorted(p.name for p in OUT.glob("*")))


if __name__ == "__main__":
    main()
