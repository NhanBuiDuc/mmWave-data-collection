"""Blind test of E5 (SBP) and E7 (DBP) on the NEXT labelled session (ERLANGEN_PLAN.md 2c / 2e; frozen 10/11 after the
15 people, before any new one; the user agreed to add them). Never reads the new session's BP.
    fit      (no new data) T1: the 5 Erlangen-pretrained CNNs (erlangen/pre_*.pt) fine-tuned on all 15 people as in
             E4b-T1; E6: the 5 ICG-LVET CNNs retrained as run_e6.py, the 15 people's Td_net / HR and the W-map-hr fit on
             them (tau, MAP, HR median); input standardisation frozen on the current beat set -> blind/
    predict  the new session's beat set (build_beatset.run), then
             E5 SBP = mean of E2 ((W-map-hr DBP + median PP + hr5 population slope) / 2, the frozen
                      run_prereg_windkessel predictions) and the T1 SBP (median over windows and seeds)
             E7 DBP = mean of W-map-hr[td_ms, SP5] (L34, frozen) and W-map-hr on Td_net (RR - network LVET)
             no usable radar window -> E5 = E2, E7 = L34 (set now). Rows appended to the session's
             36_prereg_windkessel/predictions_<session>.csv, so run_prereg_windkessel.py score scores them too.
python results/bpdl/blind_dl.py fit | predict <session folder>   (predict is run by bpfeat/run_blind_next.py)"""
import torch
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_dl as D  # noqa: E402
import run_e6 as E6  # noqa: E402
import run_erlangen_dl as ED  # noqa: E402

OUT = Path("results/bpdl/blind")
PREREG = Path("results/bpfeat/36_prereg_windkessel")
SEEDS = range(D.SEEDS)


def stats(W: pd.DataFrame, X: np.ndarray) -> dict:
    """D.tensors' standardisation of the current beat set, frozen (env_hf, env_lf channels; RR)."""
    r = W.rr_ms.to_numpy(float)
    return {"x_mu": X.mean((0, 2))[:2].tolist(), "x_sd": X.std((0, 2))[:2].tolist(), "rr_mu": float(np.nanmean(r)),
            "rr_sd": float(np.nanstd(r))}


def inputs(X: np.ndarray, rr: np.ndarray, S: dict):
    x = (X[:, :2] - np.array(S["x_mu"])[None, :, None]) / np.array(S["x_sd"])[None, :, None]
    return torch.tensor(x, dtype=torch.float32), torch.tensor((rr - S["rr_mu"]) / S["rr_sd"], dtype=torch.float32)


def load(name: str):
    net = D.Net(n_out=1 if name.startswith("lvet") else 2)
    net.load_state_dict(torch.load(OUT / f"{name}.pt"))
    net.eval()
    return net


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    R = C.label_table()
    W, X = C.windows()
    keep = W.rr_ms.notna().to_numpy()
    W, X = W[keep].reset_index(drop=True), X[keep]
    S = stats(W, X)
    x, rr = inputs(X, W.rr_ms.to_numpy(float), S)
    x0, _ = D.tensors(W, X)
    assert torch.allclose(x, x0[:, :2], atol=1e-4)                         # same inputs as the LOSO runs
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    Ys = R.groupby("session")[["sbp", "dbp"]].mean()
    mu, sd = Y.mean().to_numpy(), Y.std().to_numpy()
    L = W.labelled.to_numpy()
    yt = torch.tensor((Ys.loc[W.session[L]].to_numpy(float) - mu) / sd, dtype=torch.float32)
    pre = ED.pretrained()
    for seed in SEEDS:
        torch.save(ED.tune(pre[seed], x[L], rr[L], yt, seed, *ED.ARMS["T1"]).state_dict(), OUT / f"t1_{seed}.pt")
    We, Xe = ED.erl_windows()
    xe, re_ = D.tensors(We, Xe)
    lv = E6.lvet_targets(We)
    ok = np.isfinite(lv)
    models = [E6.train(xe[ok], re_[ok], lv[ok], seed) for seed in SEEDS]
    for seed, (net, _, _) in zip(SEEDS, models):
        torch.save(net.state_dict(), OUT / f"lvet_{seed}.pt")
    W["lvet_net"] = E6.predict(models, x, rr)
    old = pd.read_csv(Path("results/bpdl/erlangen/e6_windows.csv"))
    diff = float(np.max(np.abs(W.lvet_net.to_numpy() - old.lvet_net.to_numpy())))
    W["td_net"] = W.rr_ms - W.lvet_net
    Lw = W[W.labelled]
    td, hr = Lw.groupby("person").td_net.median(), 60e3 / Lw.groupby("person").rr_ms.median()
    F = S | {"subjects": sorted(Y.index), "t1_mu": mu.tolist(), "t1_sd": sd.tolist(),
             "lvet_mu": float(lv[ok].mean()), "lvet_sd": float(lv[ok].std()),
             "tau_net_ms": float(np.median(-td[Y.index] / np.log(Y.dbp / Y.sbp))),
             "map": float(((Y.sbp + 2 * Y.dbp) / 3).median()), "hr_median": float(hr[Y.index].median()),
             "beta_map": C.BETA_MAP, "lvet_net_max_diff_vs_e6_ms": diff, "frozen": "2026-11-10",
             "script_sha1": hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:8]}
    (OUT / "fit.json").write_text(json.dumps(F, indent=2), encoding="utf-8")
    print(json.dumps(F, indent=2))


def predict(folder: Path):
    F = json.loads((OUT / "fit.json").read_text(encoding="utf-8"))
    f = PREREG / f"predictions_{folder.name}.csv"
    P = pd.read_csv(f)
    assert not P.method.str.startswith("E5").any(), f"{f} already has E5 / E7"
    subject = str(P.test.iloc[0])
    assert subject not in F["subjects"], f"{subject} is a training subject"
    pick = lambda m: float(P.loc[P.method == m, "pred"].iloc[0])
    e2 = (pick("W-map-hr DBP + median PP") + pick("hr5 population slope")) / 2
    l34 = pick("W-map-hr[td_ms, SP5]")
    npz = C.BS / f"{folder.name}.npz"
    if not npz.exists():
        import build_beatset as bb
        bb.run(folder, True)
    z = np.load(npz)
    ws = [w for w in (C.ensembles(z, i) for i in range(len(z["t0"]))) if "x" in w and np.isfinite(w["rr_ms"])]
    t1 = dbp_net = td = hr = np.nan
    if ws:
        X = np.stack([np.vstack([w["x"], w["xd"][None]]) for w in ws])
        rr_ms = np.array([w["rr_ms"] for w in ws])
        x, rr = inputs(X, rr_ms, F)
        with torch.no_grad():
            t1 = float(np.median([np.median(load(f"t1_{s}")(x, rr).numpy(), 0) * F["t1_sd"] + F["t1_mu"] for s in SEEDS], 0)[0])
            lv = np.median([load(f"lvet_{s}")(x, rr)[:, 0].numpy() * F["lvet_sd"] + F["lvet_mu"] for s in SEEDS], 0)
        td, hr = float(np.median(rr_ms - lv)), float(60e3 / np.median(rr_ms))
        r = float(np.exp(-td / F["tau_net_ms"]))
        dbp_net = r * 3 * (F["map"] + F["beta_map"] * (hr - F["hr_median"])) / (1 + 2 * r)
    new = pd.DataFrame([
        {"test": subject, "target": "sbp", "method": "E5 = (E2 + CNN pretrained on Erlangen) / 2", "td_ms": np.nan,
         "pred": (e2 + t1) / 2 if np.isfinite(t1) else e2},
        {"test": subject, "target": "dbp", "method": "E7 = (W-map-hr[td_ms, SP5] + W-map-hr[Td_net]) / 2", "td_ms": td,
         "pred": (l34 + dbp_net) / 2 if np.isfinite(dbp_net) else l34},
        {"test": subject, "target": "sbp", "method": "E2 (record)", "td_ms": np.nan, "pred": e2},
        {"test": subject, "target": "sbp", "method": "CNN pretrained on Erlangen, T1 (record)", "td_ms": np.nan, "pred": t1},
        {"test": subject, "target": "dbp", "method": "W-map-hr[Td_net] (record)", "td_ms": td, "pred": dbp_net}])
    P = pd.concat([P, new], ignore_index=True)
    P.to_csv(f, index=False)
    print(new.round(1).to_string(index=False), f"\nwindows {len(ws)}, HR {hr:.1f}")
    print("frozen", f, hashlib.sha1(f.read_bytes()).hexdigest()[:8])


if __name__ == "__main__":
    {"fit": lambda: fit(), "predict": lambda: predict(Path(sys.argv[2]))}[sys.argv[1]]()
