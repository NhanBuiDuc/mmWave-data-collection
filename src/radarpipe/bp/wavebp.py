"""WaveBP (Hu et al., IMWUT 2024): radar -> continuous arterial BP waveform, then SBP/DBP per beat.

mmFormer as described in the paper: IQ conv, 4-level UNet with (1 x 11) convs, InstanceNorm and
LeakyReLU(0.3), spatially-aware attention shortcuts across N_b range bins, a Transformer
bottleneck, transposed-conv decoder, and 5 expert regressors gated by the AHA BP category
(Type I personalisation). Loss: alpha * MSE + beta * (1 - Pearson), alpha = 1, beta = 100.

Adaptation (ours), because the only public radar set with a continuous BP waveform is the
Erlangen 24 GHz CW dataset (1 channel, no range bins) while we use a 60 GHz FMCW radar:
* the 2 input channels are chest displacement (mm, carrier independent) and its 2nd derivative
  instead of raw I/Q (whose phase scales with the carrier: 2.5x larger at 60 GHz);
* N_b = 1 range bin for training; the architecture keeps N_b as a parameter;
* smaller Transformer (4 layers, width 128) so it trains on a CPU; the paper used 12 x 256;
* no ECG/PPG teacher (CMKT) and no BeamDA (single channel in the training data).

Second model, in the section `wavebp_sbpdbp` at the end of this file: the network of the same paper
for our own IWR6843AOP recordings, where the only reference is a cuff reading before and after each
piece. Its input is the I and Q of 4 range bins of one steered view, [B, 2, 4, 1024] at 125 Hz, and
only the output step of an expert differs from the paper: the mean of the middle 896 steps and a
Linear 16 -> 2 give the (SBP, DBP) of the window, where the paper has a conv 16 -> 1 that gives the
waveform. It is called `wavebp_sbpdbp` everywhere, never "WaveBP" alone. The MmFormer path above
stays as it is for the Erlangen data and for the models already trained on it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from radarpipe.bp.training import fit

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
from radarpipe.bp.wavebp_inputs import (  # noqa: F401  (one import for model + inputs)
    EDGE, FS, WINDOW, aha_category, beat_values, bp_from_waveform, normalise_window, radar_channels, windows)


# ------------------------------------------------------------------ model
def _block(ci: int, co: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(ci, co, (1, 11), (1, stride), (0, 5)), nn.InstanceNorm2d(co, affine=True),
                         nn.LeakyReLU(0.3))


class SpatialAttentionShortcut(nn.Module):
    """Eq. 5: per feature channel a bin-to-bin attention C = softmax(Q K^T / sqrt(D)), then an FC
    that collapses the N_b bins -> [B, D, T]."""

    def __init__(self, d: int, n_bins: int):
        super().__init__()
        self.q, self.k, self.v = (nn.Conv2d(d, d, (1, 11), padding=(0, 5)) for _ in range(3))
        self.fc = nn.Linear(n_bins, 1)

    def forward(self, f):                                           # [B, D, Nb, T]
        q, k, v = self.q(f), self.k(f), self.v(f)
        c = torch.softmax(torch.einsum("bdnt,bdmt->bdnm", q, k) / math.sqrt(q.shape[1] * q.shape[-1]), -1)
        return self.fc(torch.einsum("bdnm,bdmt->bdnt", c, v).permute(0, 1, 3, 2)).squeeze(-1)


def sinusoidal_positions(length: int, d: int) -> torch.Tensor:
    """[length, d] fixed sin / cos positional encoding (Vaswani 2017)."""
    pos = torch.arange(length)[:, None]
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class MmFormer(nn.Module):
    """`positional` adds the positional encoding the Transformer needs to know where in the window
    a beat is (default False only so models trained before 2026-10 still load unchanged)."""

    def __init__(self, n_bins: int = 1, widths=(16, 32, 64, 128), d_model: int = 128, layers: int = 4,
                 heads: int = 8, n_experts: int = 5, positional: bool = False):
        super().__init__()
        self.positional = positional
        self.iq = nn.Conv2d(2, widths[0], 1)
        self.enc = nn.ModuleList([_block(widths[max(i - 1, 0)], w) for i, w in enumerate(widths)])
        self.down = nn.ModuleList([_block(w, w, 2) for w in widths])
        self.shortcut = nn.ModuleList([SpatialAttentionShortcut(w, n_bins) for w in widths])
        self.bottleneck = _block(widths[-1], d_model)
        self.bins = nn.Linear(n_bins, 1)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, 0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        c_in = d_model
        for w in widths[::-1]:
            self.up.append(nn.ConvTranspose1d(c_in, w, 2, 2))
            self.dec.append(nn.Sequential(nn.Conv1d(2 * w, w, 11, padding=5), nn.InstanceNorm1d(w, affine=True),
                                          nn.LeakyReLU(0.3)))
            c_in = w
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Conv1d(widths[0], 64, 11, padding=5), nn.LeakyReLU(0.3),
            nn.Conv1d(64, 32, 11, padding=5), nn.LeakyReLU(0.3),
            nn.Conv1d(32, 16, 11, padding=5), nn.LeakyReLU(0.3),
            nn.Conv1d(16, 1, 11, padding=5)) for _ in range(n_experts)])

    def features(self, x):                                          # [B, 2, Nb, T]
        h, skips = self.iq(x), []
        for enc, down, sc in zip(self.enc, self.down, self.shortcut):
            h = enc(h)
            skips.append(sc(h))
            h = down(h)
        h = self.bins(self.bottleneck(h).permute(0, 1, 3, 2)).squeeze(-1)       # [B, D, T/16]
        h = h.transpose(1, 2)
        if self.positional:
            h = h + sinusoidal_positions(h.shape[1], h.shape[2]).to(h.device)
        h = self.transformer(h).transpose(1, 2)
        for up, dec, skip in zip(self.up, self.dec, skips[::-1]):
            h = dec(torch.cat([up(h), skip], 1))
        return h                                                    # [B, 16, T]

    def forward(self, x, category=None):
        """ABP waveform [B, T] in mmHg (offset from the training mean). category [B] selects the
        expert (Type I); None averages all experts (no cuff information)."""
        f = self.features(x)
        outs = torch.stack([e(f).squeeze(1) for e in self.experts], 1)          # [B, E, T]
        if category is None:
            return outs.mean(1)
        return outs[torch.arange(len(x)), category]


def pearson(a, b):
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)


def loss_fn(pred, target, alpha: float = 1.0, beta: float = 100.0):
    return alpha * nn.functional.mse_loss(pred, target) + beta * (1 - pearson(pred, target)).mean()


# ------------------------------------------------------------------ training
@dataclass
class TrainConfig:
    epochs: int = 12
    lr: float = 2e-4
    batch: int = 32
    seed: int = 0
    flip: bool = False          # random sign flip of each window: the sign of radar displacement
                                # depends on the radar (phase convention, I/Q order), so the model
                                # must not rely on it when it moves from Erlangen to our radar


def forward_batches(net: nn.Module, x: np.ndarray, category: int | None = None, batch: int = 64) -> np.ndarray:
    """Waveforms [n, T] (offset from the training mean) of a net already on DEVICE, in eval mode."""
    was_training = net.training
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.as_tensor(x[i: i + batch]).to(DEVICE)
            cat = None if category is None else torch.full((len(xb),), category, dtype=torch.long, device=DEVICE)
            out.append(net(xb, cat).cpu().numpy())
    net.train(was_training)
    return np.concatenate(out)


def train(x: np.ndarray, y: np.ndarray, category: np.ndarray, config: TrainConfig = TrainConfig(),
          log=print, checkpoint: Path | None = None, on_epoch=None, **model_kwargs) -> dict:
    """x [n, 2, Nb, T], y [n, T] mmHg, category [n] (from each window's own BP during training).

    `on_epoch(epoch, net, target_mean) -> str | None` runs after every epoch (validation on
    held-out people); its text is appended to the epoch's log line.

    With `checkpoint`, the full training state (weights, optimiser, LR schedule, RNG, epoch) is
    written after every epoch and training resumes from it when the file exists. The checkpoint
    records the data size and config; resuming with different ones is refused.
    """
    torch.manual_seed(config.seed)
    net = MmFormer(n_bins=x.shape[2], **model_kwargs).to(DEVICE)
    mean = float(y.mean())
    xt, yt, ct = torch.as_tensor(x), torch.as_tensor(y - mean), torch.as_tensor(category, dtype=torch.long)
    opt = torch.optim.Adam(net.parameters(), lr=config.lr)
    steps = config.epochs * math.ceil(len(x) / config.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=config.lr / 20)
    signature = {"n": len(x), "config": vars(config), "model": model_kwargs}

    def batch_loss(idx):
        xb = xt[idx].to(DEVICE)
        if config.flip:
            xb = xb * (torch.randint(0, 2, (len(idx), 1, 1, 1), device=DEVICE) * 2 - 1)
        return loss_fn(net(xb, ct[idx].to(DEVICE)), yt[idx].to(DEVICE))

    fit(net, len(x), batch_loss, opt, config.epochs, config.batch, sched, checkpoint, signature,
        (lambda epoch: on_epoch(epoch, net, mean)) if on_epoch else None, log)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    return {"arch": "wavebp", "kwargs": {"n_bins": x.shape[2], **model_kwargs}, "state": state,
            "target_mean": mean}


def predict(bundle: dict, x: np.ndarray, category: int | None = None, batch: int = 64) -> np.ndarray:
    from radarpipe.bp.nets import built
    return forward_batches(built(bundle, MmFormer).to(DEVICE), x, category, batch) + bundle["target_mean"]


# ------------------------------------------------------------------ wavebp_sbpdbp: model with (SBP, DBP) output
# The reference code of implementation.md (section 5 and Appendix B.1). It is a second set of classes and not
# more switches on MmFormer because the layers differ (three convs per encoder level, attention blocks with
# norm and one at level 5 too, pre-norm Transformer, (1 x 11) transposed convs, two convs per decoder level):
# the two models share no state_dict key, and the files trained with MmFormer must keep loading. Module names
# and the order in which the layers are created are the reference's, so the same seed gives the same weights.
# From the code above only sinusoidal_positions and WINDOW are used.
# Source tags: [PAPER] = as in WaveBP; [OURS] = our choice, listed under `deviations` in every model card.
SLOPE_LRELU = 0.3                       # [PAPER] negative slope of every LeakyReLU (WaveBP Sec. 6)
KERNEL = 11                             # [PAPER] every conv is (1 x 11); only the I/Q conv and V are (1 x 1)
NB = 4                                  # [OURS] range bins of the input: chest bin k-1 .. k+2
KEEP = (64, 960)                        # [OURS] an expert averages steps 64 .. 959 of the 1024: 0.512 s at
#                                         each end are left out, where the paper reports the larger error
TF_LAYERS, TF_HEADS = 12, 8             # [PAPER] Transformer at level 5 (its width 256 is the level's)
TF_FF, TF_DROPOUT = 1024, 0.1           # [OURS] the paper gives neither
N_EXPERTS = 5                           # [PAPER] one expert per AHA group
ATT_SCALES = ("sqrt_d", "sqrt_t")       # divisor in the attention softmax: sqrt(D) [PAPER]; sqrt(T) [OURS] is
#                                         only the side trial of plan 5.2 and goes into `deviations` when used


def conv2d_block(cin: int, cout: int, k: tuple[int, int] = (1, KERNEL),
                 stride: tuple[int, int] = (1, 1)) -> nn.Sequential:
    """Conv (1 x k) + InstanceNorm + LeakyReLU on [B, C, Nb, T]. The norm is per window (no batch statistics),
    with learned scale and offset [OURS]."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=(0, k[1] // 2)),
                         nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(SLOPE_LRELU))


def conv1d_block(cin: int, cout: int, k: int = KERNEL) -> nn.Sequential:
    """The same block on [B, C, T] (decoder: the bin axis is gone after the attention shortcuts)."""
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2),
                         nn.InstanceNorm1d(cout, affine=True), nn.LeakyReLU(SLOPE_LRELU))


class BinAttention(nn.Module):
    """Spatially-aware attention (WaveBP Eq. 5): F_in [B, D, Nb, T] -> F_out [B, D, T].

    Q, K: conv (1 x 11) + norm + LeakyReLU; V: conv (1 x 1) + norm + LeakyReLU. C = softmax(Q K^T / sqrt(D)) is
    one Nb x Nb matrix per channel (the product sums over T); an FC maps the Nb bins to 1.
    `last_entropy` is the mean entropy of the rows of C (nats, at most ln Nb) in the last forward call, NaN
    before the first one. The training log follows it: with T = 1024 summed and sqrt(D) small it starts near
    0.2 at level 1, and an attention stuck near 0 at every level is the case for scale 'sqrt_t' (plan 5.2).
    """

    def __init__(self, d: int, nb: int = NB, scale: str = "sqrt_d"):
        super().__init__()
        if scale not in ATT_SCALES:
            raise ValueError(f"attention scale {scale!r} is not one of {ATT_SCALES}")
        self.q, self.k = conv2d_block(d, d), conv2d_block(d, d)
        self.v = conv2d_block(d, d, k=(1, 1))
        self.fc = nn.Linear(nb, 1)
        self.d, self.scale = d, scale
        self.last_entropy = float("nan")

    def forward(self, f):
        q, k, v = self.q(f), self.k(f), self.v(f)                               # [B, D, Nb, T]
        s = 1.0 / math.sqrt(self.d if self.scale == "sqrt_d" else f.shape[-1])
        c = torch.softmax(torch.einsum("bdnt,bdmt->bdnm", q, k) * s, dim=-1)    # [B, D, Nb, Nb]
        self.last_entropy = float(-(c * torch.log(c + 1e-12)).sum(-1).mean().detach())
        o = torch.einsum("bdnm,bdmt->bdnt", c, v)                               # [B, D, Nb, T]
        return self.fc(o.transpose(2, 3)).squeeze(-1)                           # [B, D, T]


class EncLevel(nn.Module):
    """Down-Conv of one resolution level (Fig. 7a): conv -> conv -> conv with stride 2. The shortcut (bin
    attention) is taken before the stride, so it keeps the level's own length."""

    def __init__(self, cin: int, c: int, att_scale: str = "sqrt_d"):
        super().__init__()
        self.conv = nn.Sequential(conv2d_block(cin, c), conv2d_block(c, c))
        self.down = conv2d_block(c, c, stride=(1, 2))
        self.att = BinAttention(c, scale=att_scale)

    def forward(self, x):                                           # [B, cin, Nb, T]
        f = self.conv(x)                                            # [B, c, Nb, T]
        return self.down(f), self.att(f)                            # [B, c, Nb, T/2], shortcut [B, c, T]


class Bottom(nn.Module):
    """Level 5: conv to 256 channels at 64 steps, bin attention 4 -> 1, Transformer (12 layers, 8 heads).

    [OURS], the paper is silent: sinusoidal positions added before the first layer, feed-forward 1024,
    dropout 0.1, GELU, pre-norm and a LayerNorm after the last layer."""

    def __init__(self, cin: int = 128, d: int = 256, layers: int = TF_LAYERS, heads: int = TF_HEADS,
                 ff: int = TF_FF, dropout: float = TF_DROPOUT, att_scale: str = "sqrt_d"):
        super().__init__()
        self.conv = conv2d_block(cin, d)
        self.att = BinAttention(d, scale=att_scale)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

    def forward(self, x):                                           # [B, 128, Nb, 64]
        h = self.att(self.conv(x)).transpose(1, 2)                  # [B, 64, 256]
        h = self.tf(h + sinusoidal_positions(h.shape[1], h.shape[2]).to(h))
        return h.transpose(1, 2)                                    # [B, 256, 64]


class DecLevel(nn.Module):
    """Up-Conv (Fig. 7a): transposed conv (1 x 11, stride 2: exactly twice the length) + norm + LeakyReLU ->
    concat with the shortcut of the same level -> conv -> conv."""

    def __init__(self, cin: int, c: int):
        super().__init__()
        self.up = nn.Sequential(nn.ConvTranspose1d(cin, c, KERNEL, stride=2, padding=KERNEL // 2, output_padding=1),
                                nn.InstanceNorm1d(c, affine=True), nn.LeakyReLU(SLOPE_LRELU))
        self.conv = nn.Sequential(conv1d_block(2 * c, c), conv1d_block(c, c))

    def forward(self, x, skip):                                     # [B, cin, T], [B, c, 2T]
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class Expert(nn.Module):
    """WaveBP expert body [PAPER, Fig. 7b]: conv + LeakyReLU 16 -> 64 -> 32 -> 16, no norm. Output step [OURS]:
    mean over the steps `keep`, then Linear 16 -> 2 = (SBP, DBP) of the window in label z-scores. The paper's
    last step is Conv1d(16, 1, 11), the waveform, which a cuff reading cannot train."""

    def __init__(self, keep: tuple[int, int] = KEEP):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(16, 64, KERNEL, padding=KERNEL // 2), nn.LeakyReLU(SLOPE_LRELU),
                                  nn.Conv1d(64, 32, KERNEL, padding=KERNEL // 2), nn.LeakyReLU(SLOPE_LRELU),
                                  nn.Conv1d(32, 16, KERNEL, padding=KERNEL // 2), nn.LeakyReLU(SLOPE_LRELU))
        self.out = nn.Linear(16, 2)
        self.keep = keep

    def forward(self, o):                                           # features O [B, 16, 1024]
        h = self.body(o)[..., self.keep[0]:self.keep[1]].mean(-1)   # [B, 16]
        return self.out(h)                                          # [B, 2]


def pick(y_all: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
    """y_all [B, E, 2], cat [B] long (expert index of each window) -> [B, 2]. Every expert is computed (39 570
    parameters each); an expert that no window of the batch chose gets an all-zero gradient."""
    return y_all[torch.arange(y_all.shape[0], device=y_all.device), cat]


class WaveBPSBPDBP(nn.Module):
    """Main model of wavebp_sbpdbp (the paper's structure): I/Q conv, four encoder levels with attention
    shortcuts, level 5 with the Transformer, four decoder levels, then one expert per group.

    x [B, 2, NB, T] float32: I and Q of NB range bins of one steered view, T = WINDOW steps at 125 Hz (T must
    be a multiple of 16). cat [B] long: the expert of each window. Returns [B, 2], (SBP, DBP) in the z-scores
    of the training labels. There is no path without `cat`: unlike MmFormer, the experts are never averaged.
    """

    def __init__(self, n_experts: int = N_EXPERTS, tf_layers: int = TF_LAYERS, att_scale: str = "sqrt_d"):
        super().__init__()
        self.first = conv2d_block(2, 16, k=(1, 1))
        self.enc = nn.ModuleList([EncLevel(16, 16, att_scale), EncLevel(16, 32, att_scale),
                                  EncLevel(32, 64, att_scale), EncLevel(64, 128, att_scale)])
        self.bottom = Bottom(128, 256, layers=tf_layers, att_scale=att_scale)
        self.dec = nn.ModuleList([DecLevel(256, 128), DecLevel(128, 64), DecLevel(64, 32), DecLevel(32, 16)])
        self.experts = nn.ModuleList([Expert() for _ in range(n_experts)])

    def features(self, x):                                          # [B, 2, NB, T] -> O [B, 16, T]
        h, skips = self.first(x), []
        for level in self.enc:
            h, s = level(h)
            skips.append(s)
        h = self.bottom(h)
        for level, s in zip(self.dec, reversed(skips)):
            h = level(h, s)
        return h

    def forward(self, x, cat):
        o = self.features(x)
        return pick(torch.stack([e(o) for e in self.experts], 1), cat)


class CompactSBPDBP(nn.Module):
    """Variant `compact` (plan 5.3, D2), for comparison: the same encoder, attention and Transformer, no decoder.

    The time mean of the four shortcuts and of the Transformer output, each without the share of steps that
    KEEP drops at the ends of a window (1/16), gives 16 + 32 + 64 + 128 + 256 = 496 numbers per window; one
    head per expert maps them 496 -> 64 -> 2. Input and output as WaveBPSBPDBP.
    """

    def __init__(self, n_experts: int = N_EXPERTS, tf_layers: int = TF_LAYERS, att_scale: str = "sqrt_d"):
        super().__init__()
        self.first = conv2d_block(2, 16, k=(1, 1))
        self.enc = nn.ModuleList([EncLevel(16, 16, att_scale), EncLevel(16, 32, att_scale),
                                  EncLevel(32, 64, att_scale), EncLevel(64, 128, att_scale)])
        self.bottom = Bottom(128, 256, layers=tf_layers, att_scale=att_scale)
        pooled = 16 + 32 + 64 + 128 + 256
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(pooled, 64), nn.LeakyReLU(SLOPE_LRELU), nn.Linear(64, 2))
                                    for _ in range(n_experts)])

    @staticmethod
    def _mid_mean(h):                                               # [B, C, T] -> [B, C]
        edge = h.shape[-1] * KEEP[0] // WINDOW                      # 1/16 of the level's own length
        return h[..., edge: h.shape[-1] - edge].mean(-1)

    def forward(self, x, cat):
        h, pooled = self.first(x), []
        for level in self.enc:
            h, s = level(h)
            pooled.append(self._mid_mean(s))
        pooled.append(self._mid_mean(self.bottom(h)))
        z = torch.cat(pooled, 1)                                    # [B, 496]
        return pick(torch.stack([head(z) for head in self.heads], 1), cat)


VARIANTS = {"main": WaveBPSBPDBP, "compact": CompactSBPDBP}


def build_sbpdbp(variant: str = "main", tf_layers: int = TF_LAYERS, n_experts: int = N_EXPERTS,
                 att_scale: str = "sqrt_d") -> nn.Module:
    """The wavebp_sbpdbp model of plan 5.3 by its config names: variant 'main' | 'compact', 12 or 4 Transformer
    layers. One place builds it for training and for use, so both read the same four settings. They belong
    in the model card: `att_scale` changes the output and leaves no trace in a state_dict."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown wavebp_sbpdbp variant {variant!r}; known: {', '.join(VARIANTS)}")
    return VARIANTS[variant](n_experts=n_experts, tf_layers=tf_layers, att_scale=att_scale)


def attention_entropies(model: nn.Module) -> list[float]:
    """Mean attention entropy (nats, at most ln NB = 1.386) of encoder levels 1-4 and of level 5, in that
    order, as the model's last forward call left them: of that call's windows only, NaN before any call."""
    return [level.att.last_entropy for level in (*model.enc, model.bottom)]


def count_parameters(model: nn.Module) -> int:
    """Number of weights (plan 5.4: 13 850 003 main, 7 531 923 main with 4 layers, 12 612 883 and 6 294 803
    compact)."""
    return sum(p.numel() for p in model.parameters())
