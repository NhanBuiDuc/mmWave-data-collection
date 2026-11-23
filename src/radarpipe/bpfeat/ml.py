"""Classical regressors written here (no scikit-learn on this PC); every one fits on its training rows only:
    ridge        closed form on standardised inputs, alpha fixed
    elastic net  coordinate descent, alpha, l1_ratio fixed
    forest       bagged CART regression trees (depth 3, sqrt(p) candidate features per split, 200 trees)
    boosting     gradient boosting of depth-2 CART trees on the squared loss (100 rounds, learning rate 0.1)
Inputs with NaN take the training median. Targets: one column at a time.
"""
from __future__ import annotations

import numpy as np


def _prep(Xtr, Xte):
    med = np.nanmedian(Xtr, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge(Xtr, y, Xte, alpha=10.0):
    Z, Q = _prep(Xtr, Xte)
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return Q @ w + y.mean()


def elastic_net(Xtr, y, Xte, alpha=1.0, l1_ratio=0.5, iters=500):
    Z, Q = _prep(Xtr, Xte)
    n, p = Z.shape
    yc = y - y.mean()
    w = np.zeros(p)
    l1, l2 = alpha * l1_ratio * n, alpha * (1 - l1_ratio) * n
    for _ in range(iters):
        for j in range(p):
            r = yc - Z @ w + Z[:, j] * w[j]
            rho = Z[:, j] @ r
            w[j] = np.sign(rho) * max(abs(rho) - l1, 0) / (Z[:, j] @ Z[:, j] + l2)
    return Q @ w + y.mean()


def _tree(Z, y, depth, rng, m):
    if depth == 0 or len(y) < 4 or np.ptp(y) == 0:
        return float(y.mean())
    best = (np.inf, None)
    for j in rng.choice(Z.shape[1], min(m, Z.shape[1]), replace=False):
        for t in np.unique(Z[:, j])[:-1]:
            L = Z[:, j] <= t
            if L.sum() < 2 or (~L).sum() < 2:
                continue
            e = ((y[L] - y[L].mean()) ** 2).sum() + ((y[~L] - y[~L].mean()) ** 2).sum()
            if e < best[0]:
                best = (e, (j, t))
    if best[1] is None:
        return float(y.mean())
    j, t = best[1]
    L = Z[:, j] <= t
    return (j, t, _tree(Z[L], y[L], depth - 1, rng, m), _tree(Z[~L], y[~L], depth - 1, rng, m))


def _apply(node, Q):
    if not isinstance(node, tuple):
        return np.full(len(Q), node)
    j, t, a, b = node
    out = np.empty(len(Q))
    L = Q[:, j] <= t
    out[L], out[~L] = _apply(a, Q[L]), _apply(b, Q[~L])
    return out


def forest(Xtr, y, Xte, trees=200, depth=3, seed=0):
    Z, Q = _prep(Xtr, Xte)
    rng = np.random.default_rng(seed)
    m = max(1, int(np.sqrt(Z.shape[1])))
    preds = []
    for _ in range(trees):
        i = rng.integers(0, len(y), len(y))
        preds.append(_apply(_tree(Z[i], y[i], depth, rng, m), Q))
    return np.mean(preds, 0)


def boosting(Xtr, y, Xte, rounds=100, lr=0.1, depth=2, seed=0):
    Z, Q = _prep(Xtr, Xte)
    rng = np.random.default_rng(seed)
    f_tr, f_te = np.full(len(y), y.mean()), np.full(len(Q), y.mean())
    for _ in range(rounds):
        node = _tree(Z, y - f_tr, depth, rng, Z.shape[1])
        f_tr += lr * _apply(node, Z)
        f_te += lr * _apply(node, Q)
    return f_te


MODELS = {"ridge": ridge, "elastic_net": elastic_net, "forest": forest, "boosting": boosting}
