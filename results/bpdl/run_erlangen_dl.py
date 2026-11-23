"""ERLANGEN_PLAN.md E4: the run_dl CNN (window mean beat of the 18-35 / 7-35 Hz envelopes + RR) with Erlangen.
    E4a LOSO over the 30 Erlangen people: trained on every window (all scenarios) of the training people, window label
        = the window's BP (tfm_bp waveform); a person's prediction = median over its Resting windows and 5 seeds;
        scored on its valid Resting windows (as E1)
    E4b our 15 (LOSO as D0): a CNN pretrained on all 30 Erlangen people (labels standardised on Erlangen), then
        T1 every layer fine-tuned on the 14 training persons (lr 3e-4, 40 epochs), T2 encoder frozen (BatchNorm
        statistics included), the MLP head trained (lr 1e-3, 80 epochs). Inputs standardised per data set.
python results/bpdl/run_erlangen_dl.py E4a|E4b -> results/bpdl/erlangen/e4a.csv, e4b_T1.csv, e4b_T2.csv, e4.csv
python results/bpdl/run_erlangen_dl.py perm T1 k0 k1; ... permsum T1 -> perm_T1.csv, p columns in e4.csv"""
import torch
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_dl as D  # noqa: E402

OUT = Path("results/bpdl/erlangen")


def erl_windows() -> tuple[pd.DataFrame, np.ndarray]:
    rows, X = [], []
    for f in sorted((OUT / "beatset").glob("*.npz")):
        z = np.load(f)
        for i in range(len(z["t0"])):
            w = C.ensembles(z, i)
            if "x" not in w or not np.isfinite(w["rr_ms"]):
                continue
            X.append(w["x"])
            rows.append({"record": f.stem, "subject": f.stem.split("_")[0], "scenario": f.stem.split("_")[-1],
                         "t0_s": w["t0"], "rr_ms": w["rr_ms"]})
    W = pd.DataFrame(rows).merge(pd.read_csv(OUT / "ref_windows.csv")[["record", "t0_s", "tfm_sBP", "tfm_dBP"]],
                                 on=["record", "t0_s"], how="left")
    W["sbp"], W["dbp"] = W.tfm_sBP, W.tfm_dBP                              # ERLANGEN_PLAN 2b: calibrated beat values
    W["bp_valid"] = W.sbp.notna() & W.dbp.notna()
    return W, np.stack(X)


def tune(net, X, rr, y, seed, lr, epochs, freeze):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = copy.deepcopy(net)
    if freeze:
        for p in net.enc.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=D.WD)
    for _ in range(epochs):
        net.train()
        if freeze:
            net.enc.eval()
        for b in np.array_split(g.permutation(len(X)), max(1, len(X) // D.BATCH)):
            loss = ((net(X[b], rr[b]) - y[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def e4a():
    W, X = erl_windows()
    x, rr = D.tensors(W, X)
    lab = W.bp_valid.fillna(False).astype(bool).to_numpy()
    R = W[lab & (W.scenario == "Resting")][["subject", "sbp", "dbp"]].reset_index(drop=True)
    persons = sorted(R.subject.unique())
    P = {}
    for s in persons:
        t = time.time()
        L = lab & (W.subject != s).to_numpy()
        y = W.loc[L, ["sbp", "dbp"]].to_numpy(float)
        mu, sd = y.mean(0), y.std(0)
        yt = torch.tensor((y - mu) / sd, dtype=torch.float32)
        T = ((W.subject == s) & (W.scenario == "Resting")).to_numpy()
        ps = []
        for seed in range(D.SEEDS):
            net = D.fit("D0", x[L], rr[L], yt, torch.ones(L.sum()), None, None, None, seed)
            with torch.no_grad():
                ps.append(np.median(net(x[T], rr[T]).numpy(), 0) * sd + mu)
        P[s] = np.median(ps, 0)
        print(f"  E4a {s} pred {P[s][0]:6.1f}/{P[s][1]:5.1f} true {R[R.subject == s].sbp.mean():5.1f}/"
              f"{R[R.subject == s].dbp.mean():5.1f}  {time.time() - t:.0f}s", flush=True)
    P = pd.DataFrame(P, index=["sbp", "dbp"]).T
    P.to_csv(OUT / "e4a.csv")
    E, B = C.score(R, P), C.score(R, C.median_baseline(R))
    return {"arm": "E4a CNN LOSO Erlangen 30", "sbp": E.sbp.mean(), "dbp": E.dbp.mean(), "base_sbp": B.sbp.mean(),
            "base_dbp": B.dbp.mean(), "wins_sbp": int((E.sbp < B.sbp).sum()), "wins_dbp": int((E.dbp < B.dbp).sum())}


ARMS = {"T1": (3e-4, 40, False), "T2": (1e-3, 80, True)}


def pretrained() -> list:
    """the 5 seeds' CNN on all Erlangen windows with a label (standardised on Erlangen), cached as pre_<seed>.pt."""
    nets = []
    if not all((OUT / f"pre_{seed}.pt").exists() for seed in range(D.SEEDS)):
        We, Xe = erl_windows()
        xe, re_ = D.tensors(We, Xe)
        lab = We.bp_valid.to_numpy()
        ye = We.loc[lab, ["sbp", "dbp"]].to_numpy(float)
        yet = torch.tensor((ye - ye.mean(0)) / ye.std(0), dtype=torch.float32)
    for seed in range(D.SEEDS):
        f = OUT / f"pre_{seed}.pt"
        if f.exists():
            net = D.Net()
            net.load_state_dict(torch.load(f))
            net.eval()
        else:
            net = D.fit("D0", xe[lab], re_[lab], yet, torch.ones(lab.sum()), None, None, None, seed)
            torch.save(net.state_dict(), f)
        nets.append(net)
    return nets


def ours():
    R = C.label_table()
    W, X = C.windows()
    keep = W.rr_ms.notna().to_numpy()
    W, X = W[keep].reset_index(drop=True), X[keep]
    x3, rr = D.tensors(W, X)
    return R, W, x3[:, :2], rr


def transfer(arm, pre, R, W, x, rr, Ys, verbose=True) -> pd.DataFrame:
    lr, ep, fr = ARMS[arm]
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    P = {}
    for s in Y.index:
        tr = [p for p in Y.index if p != s]
        mu, sd = Y.loc[tr].mean().to_numpy(), Y.loc[tr].std().to_numpy()
        L = W.labelled.to_numpy() & W.person.isin(tr).to_numpy()
        yt = torch.tensor((Ys.loc[W.session[L]].to_numpy(float) - mu) / sd, dtype=torch.float32)
        T = (W.person == s).to_numpy()
        ps = []
        for seed in range(D.SEEDS):
            net = tune(pre[seed], x[L], rr[L], yt, seed, lr, ep, fr)
            with torch.no_grad():
                ps.append(np.median(net(x[T], rr[T]).numpy(), 0) * sd + mu)
        P[s] = np.median(ps, 0)
        if verbose:
            print(f"  E4b-{arm} {s:12s} pred {P[s][0]:6.1f}/{P[s][1]:5.1f} true {Y.loc[s, 'sbp']:5.1f}/{Y.loc[s, 'dbp']:5.1f}",
                  flush=True)
    return pd.DataFrame(P, index=["sbp", "dbp"]).T


def e4b():
    pre = pretrained()
    print("pretrained", flush=True)
    R, W, x, rr = ours()
    Ys = R.groupby("session")[["sbp", "dbp"]].mean()
    B = C.score(R, C.median_baseline(R))
    rows = []
    for arm in ARMS:
        P = transfer(arm, pre, R, W, x, rr, Ys)
        P.to_csv(OUT / f"e4b_{arm}.csv")
        rows.append(C.summary(f"E4b-{arm}", C.score(R, P), B))
    return rows


def perm(arm: str, k0: int, k1: int):
    """as run_dl.perm: person p is scored on the readings of to[p], sessions' labels follow; pretrained nets fixed
    (they never see our labels) -> erlangen/perm_<arm>_<k>.csv."""
    pre = pretrained()
    R0, W, x, rr = ours()
    persons = sorted(R0.subject.unique())
    for k in range(k0, k1):
        f = OUT / f"perm_{arm}_{k}.csv"
        if f.exists():
            continue
        g = np.random.default_rng(1000 + k)
        to = dict(zip(persons, g.permutation(persons)))
        R = pd.concat([R0[R0.subject == to[p]].assign(subject=p, session=lambda d, p=p: d.session + "->" + p)
                       for p in persons], ignore_index=True)
        src = {p: R0[R0.subject == to[p]] for p in persons}
        Ys = pd.DataFrame({s: src[W.person[W.session == s].iloc[0]][["sbp", "dbp"]].mean()
                           for s in W.session[W.labelled].unique()}).T
        P = transfer(arm, pre, R, W, x, rr, Ys, verbose=False)
        P.to_csv(OUT / f"perm_pred_{arm}_{k}.csv")                         # E5 (ERLANGEN_PLAN 2c) reuses them
        E = C.score(R, P)
        pd.DataFrame([{"k": k, "sbp": E.sbp.mean(), "dbp": E.dbp.mean()}]).to_csv(f, index=False)
        print(f"perm {k} {E.sbp.mean():.2f} / {E.dbp.mean():.2f}", flush=True)


def permsum(arm: str):
    N = pd.concat([pd.read_csv(f) for f in OUT.glob(f"perm_{arm}_*.csv")]).sort_values("k")
    N.to_csv(OUT / f"perm_{arm}.csv", index=False)
    for f in OUT.glob(f"perm_{arm}_*.csv"):
        f.unlink()
    E = C.score(C.label_table(), pd.read_csv(OUT / f"e4b_{arm}.csv", index_col=0))
    S = pd.read_csv(OUT / "e4.csv")
    i = S.arm == f"E4b-{arm}"
    S.loc[i, "n_perm"] = len(N)
    S.loc[i, "p_sbp"] = float((N.sbp <= E.sbp.mean()).mean())
    S.loc[i, "p_dbp"] = float((N.dbp <= E.dbp.mean()).mean())
    S.to_csv(OUT / "e4.csv", index=False)
    print(S.round(3).to_string(index=False))


def main():
    arm = sys.argv[1]
    if arm == "perm":
        return perm(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if arm == "permsum":
        return permsum(sys.argv[2])
    rows = [e4a()] if arm == "E4a" else e4b()
    S = pd.DataFrame(rows)
    f = OUT / "e4.csv"
    if f.exists():
        S = pd.concat([pd.read_csv(f)[lambda d: ~d.arm.isin(S.arm)], S], ignore_index=True)
    S.to_csv(f, index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
