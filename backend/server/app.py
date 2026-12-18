"""Interactive Virtual Lab backend (Phase 5) — FastAPI + WebSocket.

Serves the single-file dashboard (frontend/index.html) and streams the
digital twin live over a WebSocket: environmental sliders (mains noise,
head motion, skull thickness, TMR noise floor), per-modality toggles,
real-time waveform + SNR updates, and the 'Run 5-Second Calibration &
ErrP Test' action that runs the real pipeline on a fresh domain-randomized
subject and returns the measured metrics.

    uvicorn backend.server.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from backend.ai.calibration_errp import ErrpDetector, five_second_calibration
from backend.ai.fusion_net import FusionNet
from backend.physics.domain_randomizer import SubjectConfig, VirtualSubject
from backend.physics.magnetic_sim import (
    ChopperConfig,
    simulate_alpha_capture,
)

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
FS = 250.0
WS_SEND_INTERVAL_S = 0.5

app = FastAPI(title="NPG-08 Virtual Lab", version="1.0.0")


class LabState:
    """Mutable lab configuration (sliders + toggles) and cached assets."""

    def __init__(self) -> None:
        self.mains_uv = 5.0
        self.motion_deg = 0.15
        self.skull_scale = 1.0
        self.tmr_floor_pT = 5.0
        self.modalities = {"eeg": True, "semg": True, "fnirs": True,
                           "thermal": True, "mag": True, "imu": True, "pupil": True}
        self.subject = VirtualSubject(SubjectConfig(subject_id=0, seed=11))
        self.rng = np.random.default_rng(0)
        self.last_trial = None

    def subject_for_settings(self) -> VirtualSubject:
        cfg = SubjectConfig(subject_id=0, seed=11, mains_uv=self.mains_uv,
                            motion_tremor_deg=self.motion_deg,
                            skull_scale=self.skull_scale)
        self.subject = VirtualSubject(cfg)
        return self.subject


state = LabState()


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(FRONTEND.read_text())


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "service": "npg08-virtual-lab",
        "modalities": state.modalities,
        "mains_uv": state.mains_uv,
        "motion_deg": state.motion_deg,
        "skull_scale": state.skull_scale,
        "tmr_floor_pT": state.tmr_floor_pT,
    })


def _current_trial() -> dict:
    """Generate one twin trial under the current lab settings and return a
    compact payload for the dashboard plots."""
    sub = state.subject_for_settings()
    label = int(state.rng.random() < 0.3)
    trial = sub.trial(label, state.rng)
    state.last_trial = trial
    t = np.arange(trial.eeg_uv.shape[1]) / FS
    down = slice(None, None, 5)  # 50 Hz plot decimation
    cfg = ChopperConfig(sensor_noise_pT=state.tmr_floor_pT)
    alpha = 300.0 * np.sin(2 * np.pi * 10.0 * t)
    cap = simulate_alpha_capture(alpha[ : int(1.0 * cfg.fs_hz)],
                                 ChopperConfig(fs_hz=32000.0, sensor_noise_pT=state.tmr_floor_pT),
                                 shaking=True, seed=42)
    return {
        "t": t[down].tolist(),
        "eeg_oz": trial.eeg_uv[1, down].tolist(),
        "eeg_cz": trial.eeg_uv[9, down].tolist(),
        "mag": trial.mag_ft[4, down].tolist(),
        "pupil": trial.pupil_mm.tolist(),
        "fnirs": trial.fnirs_hbo_uM[0].tolist(),
        "label": label,
        "mag_snr_db": cap.snr_db,
        "mag_floor_ft": cap.floor_ft_per_rthz,
    }


@app.post("/api/config")
async def set_config(payload: dict) -> JSONResponse:
    if "mains_uv" in payload:
        state.mains_uv = float(payload["mains_uv"])
    if "motion_deg" in payload:
        state.motion_deg = float(payload["motion_deg"])
    if "skull_scale" in payload:
        state.skull_scale = float(payload["skull_scale"])
    if "tmr_floor_pT" in payload:
        state.tmr_floor_pT = float(payload["tmr_floor_pT"])
    if "modalities" in payload:
        for key, val in payload["modalities"].items():
            if key in state.modalities:
                state.modalities[key] = bool(val)
    return JSONResponse({"status": "ok", "config": _config_payload()})


def _config_payload() -> dict:
    return {
        "mains_uv": state.mains_uv,
        "motion_deg": state.motion_deg,
        "skull_scale": state.skull_scale,
        "tmr_floor_pT": state.tmr_floor_pT,
        "modalities": state.modalities,
    }


@app.post("/api/run_calibration")
async def run_calibration() -> JSONResponse:
    """The dashboard button: 5-second calibration + ErrP test on a fresh
    domain-randomized subject (all metrics actually computed)."""
    sub = state.subject_for_settings()
    flags = {k: v for k, v in state.modalities.items()
             if k in ("eeg", "semg", "fnirs", "thermal", "mag", "pupil")}
    model = FusionNet(
        use_eeg=flags.get("eeg", True), use_semg=flags.get("semg", True),
        use_fnirs=flags.get("fnirs", True), use_thermal=flags.get("thermal", True),
        use_mag=flags.get("mag", False), use_pupil=flags.get("pupil", False),
    )
    rng_eval = np.random.default_rng(7)
    eval_trials = [sub.trial(int(i % 4 == 0), rng_eval) for i in range(12)]
    cal = five_second_calibration(model, sub, eval_trials,
                                  np.random.default_rng(3), epochs=10)
    rng_errp = np.random.default_rng(9)
    errp = [sub.trial(0, rng_errp, errp=True) for _ in range(16)]
    clean = [sub.trial(0, rng_errp, errp=False) for _ in range(16)]
    det = ErrpDetector().fit(errp[:8], clean[:8])
    hits = float(np.mean([det.detect(t) for t in errp[8:]]))
    false = float(np.mean([det.detect(t) for t in clean[8:]]))
    return JSONResponse({
        "calibration_trials": cal.n_trials,
        "accuracy_before_pct": round(cal.acc_before * 100, 1),
        "accuracy_after_pct": round(cal.acc_after * 100, 1),
        "calibration_wall_time_s": round(cal.wall_time_s, 2),
        "errp_detection_rate": round(hits, 2),
        "errp_false_alarm_rate": round(false, 2),
    })


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    """Live stream: server pushes a fresh twin trial + metrics twice per
    second; the client can push config updates at any time."""
    await ws.accept()
    try:
        while True:
            payload = _current_trial()
            await ws.send_text(json.dumps({"type": "trial", **payload,
                                           "config": _config_payload()}))
            try:
                msg = await asyncio.wait_for(ws.receive_text(), WS_SEND_INTERVAL_S)
                data = json.loads(msg)
                if data.get("type") == "config":
                    await set_config(data.get("config", {}))
            except TimeoutError:
                pass
    except (WebSocketDisconnect, RuntimeError, Exception):
        # client disconnected (or any transport error): end the stream
        return
