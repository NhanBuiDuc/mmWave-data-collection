"""The shared window model f = H(E(x)) and the augmentations.

Encoder E and head H are the best40 map CNN (parralejo_fe/dl_rdm.py `Net`, best40 section 5.1) without the
recording-type input (a session here has no Sitting / Lying / Post-exercise recordings):
    E: Conv2d(C->16, 3x3) BN GELU MaxPool2 - Conv2d(16->32) BN GELU MaxPool2 - Conv2d(32->64) BN GELU - global mean
    H: Dropout(0.3) - Linear(64->32) GELU - Linear(32->2)      (SBP, DBP in z units of the training labels)

Augmentations act on the standardised map (antenna x range bin x |f| cell, log10 power), so I/Q stays consistent:
the map is computed from the untouched complex samples and nothing warps time or frequency.
    noise    + N(0, sigma) per element
    gain     amplitude x k, k ~ U(1 - g, 1 + g): + 2 log10 k in log power, i.e. + 2 log10 k / sd per element
    chdrop   every antenna channel set to 0 (= the training mean) with probability p
    cellmask 1-2 neighbouring |f| cells set to 0 with probability p
WEAK (teacher) = noise 0.05. STRONG (student, A_aug) = noise 0.1, gain 0.1, chdrop 0.1, cellmask 0.5.
"""
from __future__ import annotations

import torch  # first: on this PC torch fails to load (WinError 1114) once numpy / pandas are loaded
import numpy as np
import torch.nn as nn

WEAK = {"noise": 0.05}
STRONG = {"noise": 0.1, "gain": 0.1, "chdrop": 0.1, "cellmask": 0.5}


class MapNet(nn.Module):
    def __init__(self, channels: int, drop: float = 0.3, width: int = 1, outputs: int = 2):
        super().__init__()
        w = width                                                         # best40 round 47: width multiplier
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 16 * w, 3, padding=1), nn.BatchNorm2d(16 * w), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16 * w, 32 * w, 3, padding=1), nn.BatchNorm2d(32 * w), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32 * w, 64 * w, 3, padding=1), nn.BatchNorm2d(64 * w), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(64 * w, 32), nn.GELU(), nn.Linear(32, outputs))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x).mean((2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def augment(x: torch.Tensor, cfg: dict, sd: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """A copy of a batch [n, C, B, F] with the augmentations of `cfg` (keys as WEAK / STRONG)."""
    if not cfg:
        return x
    x = x.clone()
    n, c, _, f = x.shape
    dev = x.device
    if cfg.get("gain"):
        k = 1 + (torch.rand(n, 1, 1, 1, generator=gen, device=dev) * 2 - 1) * cfg["gain"]
        x = x + 2 * torch.log10(k) / sd
    if cfg.get("noise"):
        x = x + cfg["noise"] * torch.randn(x.shape, generator=gen, device=dev)
    if cfg.get("chdrop"):
        keep = (torch.rand(n, c, 1, 1, generator=gen, device=dev) >= cfg["chdrop"]).float()
        x = x * keep
    if cfg.get("cellmask"):
        for i in range(n):
            if torch.rand(1, generator=gen).item() < cfg["cellmask"]:
                w = int(torch.randint(1, 3, (1,), generator=gen).item())
                f0 = int(torch.randint(0, f - w + 1, (1,), generator=gen).item())
                x[i, :, :, f0:f0 + w] = 0.0
    return x


def ema_update(teacher: nn.Module, student: nn.Module, gamma: float) -> None:
    """teacher <- gamma teacher + (1 - gamma) student, for the parameters and the floating buffers (BatchNorm
    running statistics follow the same rule; the integer batch counter is copied)."""
    with torch.no_grad():
        for t, s in zip(teacher.parameters(), student.parameters()):
            t.mul_(gamma).add_(s, alpha=1 - gamma)
        for t, s in zip(teacher.buffers(), student.buffers()):
            if t.dtype.is_floating_point:
                t.mul_(gamma).add_(s, alpha=1 - gamma)
            else:
                t.copy_(s)


def standardise(maps: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """best40: per (antenna, bin, cell) mean / SD of the TRAINING windows, then clipped at +-6."""
    mu, sd = maps[train].mean(0, keepdims=True), maps[train].std(0, keepdims=True) + 1e-6
    return np.clip((maps - mu) / sd, -6, 6).astype(np.float32), mu, sd
