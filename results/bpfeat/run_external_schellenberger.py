"""External test of the radar diastolic-time (Windkessel) mechanism on Schellenberger et al., Scientific Data 7:291
(2020), 'A dataset of clinically recorded radar vital signs with synchronised reference sensor signals' (figshare
10.6084/m9.figshare.12186516, CC BY 4.0): 30 healthy subjects lying on a tilt table, 24-GHz six-port CW radar at
~40 cm on the chest (radar_I / radar_Q, fs_radar ~2000 Hz), Task Force Monitor continuous BP (tfm_bp, mmHg), one .mat
per scenario (Resting, Valsalva, Apnea, TiltUp, TiltDown) in a folder per subject (GDN00xx). Variable names checked
against the authors' gitlab.com/sven_schellenberger/scidata_phase1 plotData.m: radar_i, radar_q, fs_radar, tfm_bp,
fs_bp (their displacement comes from a closed elreko.p; here a Taubin circle fit does the ellipse-centre step).
Written before any of its data was seen (05/11 night); the analyses below are fixed here.
Radar chain, as close as possible to ours: ellipse (Taubin circle) centre removed from I + jQ, unwrapped phase ->
displacement, resampled to 200 Hz, 2nd derivative, the 18-35 / 7-35 Hz envelopes, beat period, marks, per-beat
refinement and AO / AC on the window ensemble (run_cardiac_timing.py / run_beat_refine.py functions, one radar signal
instead of the 525 chest signals) -> per 30-s window (step 15 s) HR, LVET, Td = RR - LVET. Reference per window:
SBP / DBP = median of the beat maxima / minima of tfm_bp.
    A  between subjects (Resting): Spearman rho(Td, DBP/SBP) over subjects; LOSO MAE of W-map[Td] DBP and of
       W-map-hr DBP + median PP for SBP (tau, MAP, PP refitted within this cohort - supine, other radar) vs the median
    B  within subjects (all scenarios pooled per subject): Spearman rho over windows of Td vs DBP/SBP; median rho over
       subjects and a sign test (Windkessel predicts rho < 0)
    C  the frozen 14-subject fit (36_prereg_windkessel/fit.json) applied as is: MAE and mean bias (expected offset:
       supine posture, other cohort)
python results/bpfeat/run_external_schellenberger.py <folder with GDN00xx subfolders> -> results/bpfeat/46_external/"""
import torch  # noqa: F401  (before numpy on this PC)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, signal, stats
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).parent))
import run_beat_refine as rb  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.dsp import slowtime  # noqa: E402

OUT = Path("results/bpfeat/46_external")
FS = 200.0
LAM = 3e8 / 24e9
WIN, STEP = 30.0, 15.0


def load(f: Path) -> dict:
    try:
        m = io.loadmat(f, squeeze_me=True)
    except NotImplementedError:                                            # MATLAB v7.3 = HDF5
        import h5py
        with h5py.File(f, "r") as h:
            m = {k: np.array(h[k]).squeeze() for k in h.keys() if isinstance(h[k], h5py.Dataset)}
    return m


def displacement(m: dict) -> np.ndarray:
    i, q = (m["radar_i"], m["radar_q"]) if "radar_i" in m else (m["radar_I"], m["radar_Q"])   # authors' plotData.m:
    z = np.asarray(i, float) + 1j * np.asarray(q, float)                                      # lowercase names
    fs = float(m.get("fs_radar", 2000))
    zc = z - slowtime.circle_fit(z)[0]
    d = np.unwrap(np.angle(zc)) * LAM / (4 * np.pi) * 1e3                   # mm
    return signal.resample_poly(d, int(FS), int(round(fs))) if abs(fs - FS) > 1e-6 else d


def reference(m: dict, n_s: float) -> tuple[np.ndarray, float]:
    bp = np.asarray(m["tfm_bp"], float)
    fs = len(bp) / n_s                                                     # stored rate ~2 x nominal; from length
    if "fs_bp" in m:                                                       # stored with each dataset (plotData.m)
        fs = float(m["fs_bp"])
    return bp, fs


def window(d: np.ndarray) -> dict:
    acc = (np.gradient(np.gradient(d)) * FS * FS)[None].astype(np.float32)
    B = {k: ct.envelopes(acc, FS, band) for k, band in ct.BANDS.items()}
    T = ct.beat_period(B, FS)
    if not np.isfinite(T):
        return {}
    lags = slice(int(0.9 * T * FS), int(1.1 * T * FS) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in B.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    m, good = ct.beat_marks(e, raw, FS, T)
    pre, post, pad = int(ct.PRE_S * FS), int(ct.POST_S * FS), int(rb.PAD_S * FS)
    g = m[good & (m >= pre + pad) & (m + post + pad <= len(e))]
    if len(g) < 6:
        return {}
    g = g + rb.shifts(np.stack([e[i - pre - pad:i + post + pad] for i in g]), pad)
    g = g[(g >= pre) & (g + post <= len(e))]
    rr = np.diff(g) / FS
    rr = rr[(rr >= 0.7 * np.median(rr)) & (rr <= 1.3 * np.median(rr))]
    z = env[ct.PRIMARY][0]
    ao, ac, prom, h = ct.ao_ac(np.stack([z[i - pre:i + post] for i in g]).mean(0), FS, T)
    if not (np.isfinite(ac) and len(rr) >= 5):
        return {}
    return {"hr": 60 / np.median(rr), "lvet_ms": (ac - ao) * 1e3, "td_ms": 1e3 * (np.median(rr) - (ac - ao)), "beats": len(g)}


def bp_window(bp: np.ndarray, fs: float) -> dict:
    pk, _ = find_peaks(bp, distance=int(0.33 * fs), prominence=10)
    tr, _ = find_peaks(-bp, distance=int(0.33 * fs), prominence=10)
    if len(pk) < 5 or len(tr) < 5:
        return {}
    return {"sbp": float(np.median(bp[pk])), "dbp": float(np.median(bp[tr]))}


def run(root: Path) -> pd.DataFrame:
    rows = []
    for sub in sorted(p for p in root.rglob("GDN*") if p.is_dir()):
        for f in sorted(sub.glob("*.mat")):
            scen = next((s for s in ("Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown") if s.lower() in f.stem.lower()), f.stem)
            m = load(f)
            d = displacement(m)
            n_s = len(d) / FS
            bp, fsb = reference(m, n_s)
            for t0 in np.arange(0, n_s - WIN + 1e-9, STEP):
                r = window(d[int(t0 * FS):int((t0 + WIN) * FS)])
                b = bp_window(bp[int(t0 * fsb):int((t0 + WIN) * fsb)], fsb)
                if r and b:
                    rows.append({"subject": sub.name, "scenario": scen, "t0_s": t0} | r | b)
            print(sub.name, scen, len(rows), flush=True)
            del m, d, bp
    return pd.DataFrame(rows)


def analyse(W: pd.DataFrame) -> None:
    W = W.assign(ratio=W.dbp / W.sbp)
    rest = W[W.scenario == "Resting"].groupby("subject")[["td_ms", "hr", "sbp", "dbp", "ratio"]].median().dropna()
    print("A  rest, subjects", len(rest), "rho(Td, DBP/SBP)", round(stats.spearmanr(rest.td_ms, rest.ratio)[0], 2))
    err = []
    for s in rest.index:
        Y = rest.drop(s)
        tau = float(np.median(-Y.td_ms / np.log(Y.ratio)))
        r = np.exp(-rest.td_ms[s] / tau)
        mp = float(((Y.sbp + 2 * Y.dbp) / 3).median()) + 0.15 * (rest.hr[s] - Y.hr.median())
        dbp = r * 3 * mp / (1 + 2 * r)
        sbp = dbp + float((Y.sbp - Y.dbp).median())
        err.append({"s": s, "dbp": abs(dbp - rest.dbp[s]), "sbp": abs(sbp - rest.sbp[s]),
                    "dbp_med": abs(Y.dbp.median() - rest.dbp[s]), "sbp_med": abs(Y.sbp.median() - rest.sbp[s])})
    E = pd.DataFrame(err)
    print("A  LOSO  SBP", round(E.sbp.mean(), 2), "vs median", round(E.sbp_med.mean(), 2), "| DBP", round(E.dbp.mean(), 2),
          "vs median", round(E.dbp_med.mean(), 2))
    rho = W.groupby("subject").apply(lambda g: stats.spearmanr(g.td_ms, g.ratio)[0] if len(g) >= 8 else np.nan).dropna()
    print("B  within subjects", len(rho), "median rho(Td, DBP/SBP)", round(rho.median(), 2), "negative in", int((rho < 0).sum()),
          "sign test p", round(stats.binomtest(int((rho < 0).sum()), len(rho), 0.5, alternative="greater").pvalue, 4))
    F = json.loads(Path("results/bpfeat/36_prereg_windkessel/fit.json").read_text(encoding="utf-8"))
    r = np.exp(-rest.td_ms / F["tau_ms"])
    dbp = r * 3 * (F["map"] + 0.15 * (rest.hr - F["hr_sp5_median"])) / (1 + 2 * r)
    sbp = dbp + F["pp_median"]
    print("C  frozen fit: DBP MAE", round((dbp - rest.dbp).abs().mean(), 2), "bias", round((dbp - rest.dbp).mean(), 2),
          "| SBP MAE", round((sbp - rest.sbp).abs().mean(), 2), "bias", round((sbp - rest.sbp).mean(), 2))
    E.to_csv(OUT / "loso_rest.csv", index=False)
    rho.rename("rho").to_csv(OUT / "within_rho.csv")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "windows.csv"
    if not f.exists():
        run(Path(sys.argv[1])).to_csv(f, index=False)
    analyse(pd.read_csv(f))


if __name__ == "__main__":
    main()
