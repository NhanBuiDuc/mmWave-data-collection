"""One training loop for every BP network.

The networks differ in what one optimisation step computes (inputs, augmentation, loss); the
loop around it is the same: shuffled mini-batches, a finite-loss check, an optional resumable
checkpoint written atomically after every epoch, an optional per-epoch callback (validation on
held-out people). `fit` owns that loop; a model module supplies `batch_loss`.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Callable

import torch
from torch import nn


def save_atomic(obj, path: Path) -> None:
    """Write to a temporary file, then rename: an interrupted save never corrupts a checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(net: nn.Module, n: int, batch_loss: Callable[[torch.Tensor], torch.Tensor],
        optimizer: torch.optim.Optimizer, epochs: int, batch: int, scheduler=None,
        checkpoint: Path | None = None, signature: dict | None = None,
        on_epoch: Callable[[int], str | None] | None = None, log=print, log_every: int = 1,
        min_batch: int = 1) -> nn.Module:
    """Train `net` on `n` examples. `batch_loss(indices)` returns the loss of one mini-batch
    (it moves its own tensors to the device). `scheduler` steps once per batch.

    With `checkpoint`, the full state (weights, optimiser, schedule, RNG, epoch) is saved after
    every epoch and training resumes from it when the file exists; `signature` describes the
    data and settings, and a checkpoint made with another one is refused.
    `on_epoch(epoch)` returns text appended to the epoch's log line.
    """
    start = 0
    if checkpoint is not None and Path(checkpoint).exists():
        state = torch.load(checkpoint, weights_only=True)
        if state["signature"] != signature:
            raise ValueError(f"{checkpoint} was made with {state['signature']}, not {signature}: "
                             "delete it (or use --fresh) to start over")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        start = state["epoch"]
        if log:
            log(f"    resuming from {Path(checkpoint).name}: {start}/{epochs} epochs done")
    started = time.perf_counter()
    for epoch in range(start, epochs):
        net.train()
        order, total = torch.randperm(n), 0.0
        for i in range(0, n, batch):
            indices = order[i: i + batch]
            if len(indices) < min_batch:                       # batch norm needs more than one example
                continue
            optimizer.zero_grad()
            loss = batch_loss(indices)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {float(loss)} in epoch {epoch + 1}: check the "
                                         "inputs for NaN / Inf (the last checkpoint is still valid)")
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total += float(loss.detach()) * len(indices)
        if checkpoint is not None:
            save_atomic({"signature": signature, "epoch": epoch + 1, "model": net.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict() if scheduler is not None else None,
                         "rng": torch.get_rng_state()}, Path(checkpoint))
        note = on_epoch(epoch + 1) if on_epoch else None
        if log and ((epoch + 1) % log_every == 0 or epoch + 1 == epochs):
            log(f"    epoch {epoch + 1}/{epochs}: loss {total / n:.2f} ({time.perf_counter() - started:.0f} s)"
                f"{' [checkpoint saved]' if checkpoint else ''}{' | ' + note if note else ''}")
    return net
