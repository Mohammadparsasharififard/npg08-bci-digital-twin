"""Multimodal fusion network (Phase 3b): EEGNet backbone + xDAWN spatial
filtering + cross-modal attention across fast and slow streams.

Architecture (kept deliberately small for CPU training in CI):

- fast streams: EEG (16 x 750 @250 Hz), magnetic envelope (8 x 750),
  sEMG (4 x 1500 @500 Hz, mean-pooled to 750)
- slow streams: fNIRS HbO+HbR (4 x 30 @10 Hz), thermal (1 x 15 @5 Hz),
  pupil (1 x 60 @20 Hz)
- per-stream encoder: DepthwiseConv (EEGNet-style temporal + spatial
  depthwise + separable blocks for EEG; 1D conv for the others)
- xDAWN spatial filtering for the EEG stream (closed-form, computed on
  training data, applied as a fixed linear layer)
- cross-modal attention: one token per modality -> multi-head attention
  (the "fast" tokens attend to the "slow" tokens and vice versa)
- classifier head on the attended pooled representation

The model is a torch.nn.Module; everything trains on CPU in seconds on
the digital-twin corpus.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_EEG_CH = 16
N_MAG_CH = 8
N_SEMG_CH = 4
N_FNIRS_CH = 4  # HbO + HbR, 2 sources
TRIAL_LEN = 750


# ---------------------------------------------------------------------------
# xDAWN spatial filtering (Rivet et al. 2009), closed form
# ---------------------------------------------------------------------------

def xdawn_filters(x: np.ndarray, y: np.ndarray, n_filters: int = 4) -> np.ndarray:
    """Compute xDAWN spatial filters on training data.

    x: (n_trials, n_channels, n_samples) EEG epochs
    y: (n_trials,) binary labels
    Returns W: (n_filters, n_channels) projection matrix. The evoked
    response is estimated by averaging the target class; filters maximize
    the signal-to-interference ratio via a generalized eigenproblem.
    """
    x = np.asarray(x, dtype=np.float64)
    _n_trials, n_ch, _n_s = x.shape
    labels = (np.asarray(y) == 1).astype(float)
    # evoked response estimate (target average) and its projection matrix
    evoked = x[labels > 0.5].mean(axis=0)  # (n_ch, n_s)
    evoked @ evoked.T  # (n_ch, n_ch)
    # signal matrix D = evoked outer product replicated per trial
    d = np.tile(evoked[None, :, :], (int(labels.sum()), 1, 1))
    dx = d @ d.transpose(0, 2, 1)
    dxd = dx.sum(axis=0)
    # noise covariance from non-target trials
    noise = x[labels < 0.5]
    xn = noise.transpose(1, 0, 2).reshape(n_ch, -1)
    cx = xn @ xn.T / max(1, noise.shape[0])
    # generalized eigenproblem: maximize dxd w / cx w
    try:
        eigvals, eigvecs = np.linalg.eigh(
            np.linalg.solve(cx + 1e-9 * np.eye(n_ch), dxd)
        )
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(dxd)
    order = np.argsort(eigvals)[::-1]
    w = eigvecs[:, order[:n_filters]].T  # (n_filters, n_ch)
    return w


def xdawn_snr_gain_db(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> float:
    """Evoked-response SNR improvement (dB) of the projected target average
    relative to the non-target average, pooled over filters."""
    proj = np.einsum("fc,tcs->tfs", w, x)  # (trials, filters, samples)
    tgt = proj[y == 1].mean(axis=(0, 1))
    nt = proj[y == 0].mean(axis=(0, 1))
    diff = tgt - nt
    # SNR of the evoked difference vs the projected non-target variability
    noise = proj[y == 0]
    noise_var = noise.var(axis=0).mean(axis=-1)  # per filter
    snr = float(np.mean(diff**2) / (noise_var.mean() + 1e-12))
    return 10.0 * np.log10(snr + 1e-12)


# ---------------------------------------------------------------------------
# per-stream encoders
# ---------------------------------------------------------------------------

class EEGBlock(nn.Module):
    """EEGNet-style block: temporal conv -> depthwise spatial -> separable."""

    def __init__(self, n_ch: int, dropout: float = 0.25):
        super().__init__()
        self.temporal = nn.Conv1d(n_ch, 16, 65, padding=32, bias=False)
        self.spatial = nn.Conv1d(16, 16, 1, groups=16, bias=False)
        self.sep = nn.Sequential(
            nn.Conv1d(16, 32, 1, groups=16, bias=False),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.AvgPool1d(8),
            nn.AdaptiveAvgPool1d(4),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.temporal(x))
        x = self.spatial(x)
        return self.sep(x)


class ConvBlock(nn.Module):
    """Small 1D conv encoder for the auxiliary streams."""

    def __init__(self, n_ch: int, base: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, base, 9, padding=4, bias=False),
            nn.BatchNorm1d(base),
            nn.ELU(),
            nn.AvgPool1d(4),
            nn.Conv1d(base, base * 2, 5, padding=2, bias=False),
            nn.BatchNorm1d(base * 2),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalAttention(nn.Module):
    """Tokens from each modality attend to each other (multi-head)."""

    def __init__(self, embed_dim: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (batch, n_modalities, embed_dim)
        attended, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return self.norm(tokens + attended)


# ---------------------------------------------------------------------------
# fusion network
# ---------------------------------------------------------------------------

class FusionNet(nn.Module):
    """Multimodal oddball/target classifier.

    Modality flags mirror the ablation conditions:
      use_eeg, use_semg, use_fnirs, use_thermal, use_mag, use_pupil.
    A disabled stream is replaced by zeros (the encoders see silence);
    the ablation compares architectures restricted to the enabled inputs
    by zeroing the disabled encoders' outputs (and not training them).
    """

    def __init__(
        self,
        use_eeg: bool = True,
        use_semg: bool = True,
        use_fnirs: bool = True,
        use_thermal: bool = True,
        use_mag: bool = False,
        use_pupil: bool = False,
        xdawn_w: np.ndarray | None = None,
        embed_dim: int = 32,
    ):
        super().__init__()
        self.use_eeg = use_eeg
        self.use_semg = use_semg
        self.use_fnirs = use_fnirs
        self.use_thermal = use_thermal
        self.use_mag = use_mag
        self.use_pupil = use_pupil
        # xDAWN spatial projection for the EEG stream (fixed linear layer)
        if xdawn_w is not None:
            w = torch.as_tensor(xdawn_w, dtype=torch.float32)
            self.register_buffer("xdawn", w)  # (n_f, n_ch)
            n_eeg_feat = int(w.shape[0])
        else:
            self.register_buffer("xdawn", torch.eye(N_EEG_CH)[:4])
            n_eeg_feat = 4
        self.eeg_encoder = EEGBlock(n_eeg_feat)
        self.mag_encoder = ConvBlock(N_MAG_CH)
        self.semg_encoder = ConvBlock(N_SEMG_CH)
        self.fnirs_encoder = ConvBlock(N_FNIRS_CH)
        self.thermal_encoder = ConvBlock(1)
        self.pupil_encoder = ConvBlock(1)
        n_streams = sum(
            [use_eeg, use_semg, use_fnirs, use_thermal, use_mag, use_pupil]
        )
        # EEGBlock emits 32 ch x 4 samples; ConvBlock emits 16 x 4
        self.project = nn.ModuleDict({
            "eeg": nn.Linear(32 * 4, embed_dim),
            "mag": nn.Linear(16 * 4, embed_dim),
            "semg": nn.Linear(16 * 4, embed_dim),
            "fnirs": nn.Linear(16 * 4, embed_dim),
            "thermal": nn.Linear(16 * 4, embed_dim),
            "pupil": nn.Linear(16 * 4, embed_dim),
        })
        self.n_streams = max(1, n_streams)
        self.cross_attn = CrossModalAttention(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * self.n_streams, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = []
        if self.use_eeg:
            eeg = torch.einsum("fc,bcs->bfs", self.xdawn, batch["eeg"])
            tokens.append(self.project["eeg"](self.eeg_encoder(eeg).flatten(1)))
        if self.use_semg:
            semg = F.avg_pool1d(batch["semg"], 2)  # 500 -> 250 Hz
            tokens.append(self.project["semg"](self.semg_encoder(semg).flatten(1)))
        if self.use_fnirs:
            fn = torch.cat([batch["fnirs_hbo"], batch["fnirs_hbr"]], dim=1)
            tokens.append(self.project["fnirs"](self.fnirs_encoder(fn).flatten(1)))
        if self.use_thermal:
            tokens.append(
                self.project["thermal"](self.thermal_encoder(batch["thermal"]).flatten(1))
            )
        if self.use_mag:
            tokens.append(self.project["mag"](self.mag_encoder(batch["mag"]).flatten(1)))
        if self.use_pupil:
            tokens.append(
                self.project["pupil"](self.pupil_encoder(batch["pupil"]).flatten(1))
            )
        if not tokens:  # no stream enabled: degenerate guard
            tokens = [torch.zeros(
                batch["eeg"].shape[0], self.project["eeg"].out_features,
                device=batch["eeg"].device,
            )]
        stack = torch.stack(tokens, dim=1)  # (b, n_modalities, embed)
        attended = self.cross_attn(stack)
        return self.head(attended.flatten(1))


def _zscore(x: np.ndarray) -> np.ndarray:
    """Per-channel trial z-scoring (standard BCI preprocessing: removes the
    trial-dependent background scale, keeps the evoked shape)."""
    m = x.mean(axis=-1, keepdims=True)
    s = x.std(axis=-1, keepdims=True) + 1e-6
    return (x - m) / s


def trial_to_tensors(trial) -> dict[str, torch.Tensor]:
    """Convert a physics TrialData to the model's input dict (batch of 1)."""
    t = trial
    return {
        "eeg": torch.as_tensor(_zscore(t.eeg_uv)[None], dtype=torch.float32),
        "mag": torch.as_tensor(_zscore(t.mag_ft)[None], dtype=torch.float32),
        "semg": torch.as_tensor(_zscore(t.semg_uv)[None], dtype=torch.float32),
        "fnirs_hbo": torch.as_tensor(t.fnirs_hbo_uM[None], dtype=torch.float32),
        "fnirs_hbr": torch.as_tensor(t.fnirs_hbr_uM[None], dtype=torch.float32),
        "thermal": torch.as_tensor(t.thermal_c[None], dtype=torch.float32) * 100.0,
        "pupil": torch.as_tensor(t.pupil_mm[None, None, :], dtype=torch.float32),
    }
