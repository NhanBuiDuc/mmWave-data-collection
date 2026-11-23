"""Deep BP regressors from the papers (PyTorch, CPU is enough) and one shared trainer.

* TRCCBPNet  (TRCCBP 2023): single beat [1, 30] -> 2-branch CNN -> GRU -> multi-head attention.
* RFBPNet    (RF-BP 2024): 8 s quasi-pulse + derivative [2, L] -> multi-scale convs ->
  residual blocks with channel attention.
* DualStageNet (DualStageBP 2025): windows [S, 2, L] of (signal, 2nd derivative) -> 1-D ResNet
  with SBP/DBP branches, cross-fusion of the other target's first estimate, Transformer over
  consecutive windows.

Unstated sizes are the defaults proposed in the paper notes (ours). All nets output
[batch, (seq,) 2] = (SBP, DBP) as offsets from the training mean; `train` handles the
centring. Only the deep-learning pipelines import this module, so the rest of radarpipe works
without torch.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from radarpipe.bp.training import fit


# ------------------------------------------------------------------ TRCCBP
class TRCCBPNet(nn.Module):
    def __init__(self, beat_len: int = 30, channels: int = 32, hidden: int = 128, heads: int = 4):
        super().__init__()

        def branch(k):
            return nn.Sequential(nn.Conv1d(1, channels, k, padding=k // 2), nn.Conv1d(channels, channels, 1),
                                 nn.BatchNorm1d(channels), nn.ReLU(), nn.MaxPool1d(2))
        self.b3, self.b5 = branch(3), branch(5)
        self.gru = nn.GRU(2 * channels, hidden, batch_first=True)
        self.mha = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(hidden * (beat_len // 2), 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):                                   # [B, 1, 30]
        h = torch.cat([self.b3(x), self.b5(x)], 1).transpose(1, 2)
        h, _ = self.gru(h)
        a, _ = self.mha(h, h, h)
        return self.head(self.norm(h + a).flatten(1))


# ------------------------------------------------------------------ RF-BP
class _ChannelAttention(nn.Module):
    def __init__(self, c: int, r: int = 16):
        super().__init__()
        h = max(c // r, 4)
        self.mlp = nn.Sequential(nn.Conv1d(c, h, 1), nn.ReLU(), nn.Conv1d(h, c, 1))

    def forward(self, x):
        return torch.sigmoid(self.mlp(x.mean(-1, keepdim=True)) + self.mlp(x.amax(-1, keepdim=True)))


class _AttentionResBlock(nn.Module):
    """RF-BP pre-activation residual block: (BN, ReLU, conv) x 2, channel attention, no final ReLU."""

    def __init__(self, cin: int, cout: int, stride: int, k: int = 3):
        super().__init__()
        self.main = nn.Sequential(nn.BatchNorm1d(cin), nn.ReLU(), nn.Conv1d(cin, cout, k, stride, k // 2),
                                  nn.BatchNorm1d(cout), nn.ReLU(), nn.Conv1d(cout, cout, k, 1, k // 2))
        self.attention = _ChannelAttention(cout)
        self.shortcut = nn.Sequential(nn.Conv1d(cin, cout, 1, stride), nn.BatchNorm1d(cout))

    def forward(self, x):
        y = self.main(x)
        return self.shortcut(x) + y * self.attention(y)


class RFBPNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (64, 64, 128, 128, 256, 256, 512, 512)):
        super().__init__()
        self.scales = nn.ModuleList([nn.Sequential(nn.Conv1d(2, 8, k, padding=k // 2), nn.BatchNorm1d(8), nn.ReLU())
                                     for k in (5, 9, 13, 17)])
        chans = (32, *widths)
        self.encoder = nn.Sequential(*[_AttentionResBlock(chans[i], chans[i + 1], 2 if chans[i + 1] != chans[i] else 1)
                                       for i in range(len(widths))])
        self.head = nn.Linear(widths[-1], 2)

    def forward(self, x):                                   # [B, 2, L]
        return self.head(self.encoder(torch.cat([m(x) for m in self.scales], 1)).mean(-1))


# ------------------------------------------------------------------ DualStageBP
class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(cin, cout, 3, stride, 1), nn.BatchNorm1d(cout), nn.ReLU(),
                                  nn.Conv1d(cout, cout, 3, 1, 1), nn.BatchNorm1d(cout))
        self.skip = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride), nn.BatchNorm1d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class _PositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class DualStageNet(nn.Module):
    """Stage 1: ResNet-18 (stem conv 7/2 + max-pool 3/2, 2 basic blocks per stage, 64-512) with
    SBP / DBP feature branches (512-d, dropout) and a first estimate each, trained with their own
    loss (`aux`). Stage 2: each target's features + the *other* target's stage-1 estimate
    (cross-fusion), Transformer encoder over the window sequence (encoder-only, ours)."""

    AUX_WEIGHT = 1.0                                        # loss weight of the stage-1 estimates

    def __init__(self, widths: tuple[int, ...] = (64, 128, 256, 512), feat: int | None = None, d_model: int = 64,
                 heads: int = 4, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        blocks, cin = [nn.Conv1d(2, widths[0], 7, 2, 3), nn.BatchNorm1d(widths[0]), nn.ReLU(),
                       nn.MaxPool1d(3, 2, 1)], widths[0]
        for i, w in enumerate(widths):
            blocks += [_BasicBlock(cin, w, 1 if i == 0 else 2), _BasicBlock(w, w, 1)]
            cin = w
        self.backbone = nn.Sequential(*blocks)
        feat = feat or cin
        self.drop = nn.Dropout(dropout)
        self.feat_s, self.feat_d = nn.Linear(cin, feat), nn.Linear(cin, feat)
        self.first_s, self.first_d = nn.Linear(feat, 1), nn.Linear(feat, 1)

        def seq_model():
            layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, 0.1, batch_first=True)
            return nn.ModuleDict({"embed": nn.Linear(feat + 1, d_model), "pe": _PositionalEncoding(d_model),
                                  "enc": nn.TransformerEncoder(layer, layers), "out": nn.Linear(d_model, 1)})
        self.seq_s, self.seq_d = seq_model(), seq_model()

    @staticmethod
    def _run(m, x):
        return m["out"](m["enc"](m["pe"](m["embed"](x)))).squeeze(-1)

    def forward(self, x):                                   # [B, S, 2, L]
        b, s = x.shape[:2]
        h = self.drop(self.backbone(x.flatten(0, 1)).mean(-1))
        fs, fd = torch.relu(self.feat_s(h)), torch.relu(self.feat_d(h))
        ys, yd = self.first_s(fs), self.first_d(fd)
        self.aux = torch.cat([ys, yd], -1).view(b, s, 2)     # stage-1 estimates, supervised too
        xs = torch.cat([fs, yd], -1).view(b, s, -1)          # cross-fusion
        xd = torch.cat([fd, ys], -1).view(b, s, -1)
        return torch.stack([self._run(self.seq_s, xs), self._run(self.seq_d, xd)], -1)   # [B, S, 2]


ARCHITECTURES = {"trccbp": TRCCBPNet, "rfbp": RFBPNet, "dualstage": DualStageNet}


# ------------------------------------------------------------------ losses and training
def pseudo_huber(delta: float):
    return lambda a, b: (delta ** 2 * (torch.sqrt(1 + ((a - b) / delta) ** 2) - 1)).mean()


def weighted_huber(delta: float = 15.0, sbp_weight: float = 1.5):
    huber = nn.HuberLoss(delta=delta)
    return lambda a, b: sbp_weight * huber(a[..., 0], b[..., 0]) + huber(a[..., 1], b[..., 1])


LOSSES = {"trccbp": lambda: nn.L1Loss(), "rfbp": lambda: weighted_huber(), "dualstage": lambda: pseudo_huber(5.0)}


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-3
    batch: int = 32
    weight_decay: float = 1e-4
    seed: int = 0


def train(arch: str, inputs: np.ndarray, targets: np.ndarray, config: TrainConfig = TrainConfig(),
          log=print, **arch_kwargs) -> dict:
    """Fit a net on inputs [n, ...] and BP targets [n, 2] (or [n, S, 2]) in mmHg.
    Returns a bundle {arch, kwargs, state, target_mean} usable by `predict` and `torch.save`."""
    torch.manual_seed(config.seed)
    net = ARCHITECTURES[arch](**arch_kwargs)
    x = torch.as_tensor(inputs, dtype=torch.float32)
    mean = targets.reshape(-1, 2).mean(axis=0)
    y = torch.as_tensor(targets - mean, dtype=torch.float32)
    loss_fn = LOSSES[arch]()

    def batch_loss(idx):
        loss = loss_fn(net(x[idx]), y[idx])
        if getattr(net, "aux", None) is not None:              # intermediate estimates with their own loss
            loss = loss + net.AUX_WEIGHT * loss_fn(net.aux, y[idx])
        return loss

    fit(net, len(x), batch_loss, torch.optim.AdamW(net.parameters(), lr=config.lr, weight_decay=config.weight_decay),
        config.epochs, config.batch, log=log, log_every=max(1, config.epochs // 5), min_batch=2)
    return {"arch": arch, "kwargs": arch_kwargs, "state": net.state_dict(), "target_mean": mean.tolist()}


_BUILT: dict[int, tuple[dict, nn.Module]] = {}


def built(bundle: dict, factory) -> nn.Module:
    """The eval-mode module of a bundle, built once per process (the live view predicts every
    2 s; rebuilding and loading the weights each time cost more than the forward pass). Kept in a
    side table keyed by the bundle's state dict, not in the bundle, so saving a bundle never
    pickles a module. `factory(**kwargs)` creates the architecture."""
    state = bundle["state"]
    hit = _BUILT.get(id(state))
    if hit is None or hit[0] is not state:
        net = factory(**bundle["kwargs"])
        net.load_state_dict(state)
        if len(_BUILT) > 8:
            _BUILT.clear()
        hit = _BUILT[id(state)] = (state, net.eval())
    return hit[1]


def predict(bundle: dict, inputs: np.ndarray) -> np.ndarray:
    net = built(bundle, ARCHITECTURES[bundle["arch"]])
    with torch.no_grad():
        out = net(torch.as_tensor(inputs, dtype=torch.float32)).numpy()
    return out + np.asarray(bundle["target_mean"])
