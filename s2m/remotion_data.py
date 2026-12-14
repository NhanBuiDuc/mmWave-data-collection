"""Export one run of s2m.pipeline (out/<run>/steps.npz + trace.json) as data for the Remotion video:
s2m/remotion/public/run/data.json (curves, numbers, texts) + heatmap PNGs (already colour-mapped).

    python -m s2m.remotion_data latest
    python -m s2m.remotion_data s2m/out/20261125_Ha_lan1_P5
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

from s2m.frontend import DELTA, crop                                 # noqa: E402
from s2m.videos import DIV, NET_INFO, ORDER, SEQ                     # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "remotion" / "public" / "run"
BIN_CM = 4.682


def r(a, nd=4):
    """array -> nested list of floats with nd significant decimals (NaN -> None)."""
    a = np.asarray(a, np.float64)
    out = np.round(a, nd).tolist()
    if np.isnan(a).any():
        def fix(v):
            return [fix(x) for x in v] if isinstance(v, list) else (None if v != v else v)
        out = fix(out)
    return out


class Png:
    def __init__(self, root: Path):
        self.root = root
        self.n = 0

    def __call__(self, name, M, cmap="seq", lo=None, hi=None, flip=False):
        """colour-map a 2-D array to a PNG (row 0 at the top unless flip) and return its path under public/."""
        M = np.asarray(M, np.float32)
        if flip:
            M = M[::-1]
        if cmap == "div":
            v = hi if hi is not None else float(np.nanmax(np.abs(M)) + 1e-9)
            lo, hi, cm = -v, v, DIV
        else:
            lo = float(np.nanpercentile(M, 2)) if lo is None else lo
            hi = float(np.nanpercentile(M, 99.5)) if hi is None else hi
            cm = SEQ
        p = self.root / f"{name}.png"
        plt.imsave(p, np.clip(M, lo, hi), cmap=cm, vmin=lo, vmax=hi)
        self.n += 1
        return f"run/{name}.png"


def export(run_dir: Path):
    x = dict(np.load(run_dir / "steps.npz", allow_pickle=True))
    T = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    png = Png(OUT)
    D = {"session": T["session"], "point": T["point"], "L": T["L"], "offset_s": T["offset_s"],
         "checks": {k: v for k, v in T["checks"].items() if not isinstance(v, (list, dict))}}

    # 1 raw bytes
    c0 = x["s01_c_frame0"][0, 0, 0]
    sd, st = x["s01_spec_deployed"].copy(), x["s01_spec_two_lane"].copy()
    sd[0] = st[0] = np.nan                                            # DC bin
    D["s1"] = {"head": x["s01_int16_head"][:32].tolist(), "re": r(c0.real, 1), "im": r(c0.imag, 1),
               "spec_dep": r(sd, 2), "spec_two": r(st, 2),
               "mirror_dep": T["checks"]["mirror_db_deployed"], "mirror_two": T["checks"]["mirror_db_two_lane"]}

    # 2 frame layout
    A = x["s02_frame0_abs"].reshape(48, 256)
    W = x["s02_chirp_tx1rx1"]
    D["s2"] = {"frame": png("s2_frame", A, lo=0, hi=float(np.percentile(A, 99))),
               "chirps": png("s2_chirps", W, "div")}

    # 3 lost frames
    dt, inv = x["s03_dt_ms"], x["s03_invalid"]
    k = 4
    n = len(dt) // k * k
    dts = dt[:n].reshape(-1, k).max(1)
    z = x["s07_z_chest"][:400, 0].real
    mask = np.zeros(400, bool)
    mask[120:150] = True
    mask[260:268] = True
    t4 = np.arange(400) / 200
    fill = z.copy()
    fill[mask] = np.interp(t4[mask], t4[~mask], z[~mask])
    D["s3"] = {"dt": r(dts, 2), "dt_step_s": k / 200, "lost": int(inv.sum()), "frames": int(len(inv)),
               "sig": r(np.where(mask, np.nan, z), 2), "fill": r(np.where(mask, fill, np.nan), 2),
               "ymax": float(max(12, np.percentile(dt, 99.9) * 1.3)),
               "session_bad": T["checks"]["session_frames_with_missing_bytes"],
               "session_frames": T["checks"]["session_frames_in_clock"]}

    # 4 range FFT
    P = x["s04_profile512_frame0"].mean(0)[:42]
    rt = 20 * np.log10(x["s04_rt512"] + 1e-6)
    rt_ds = rt.reshape(600, 10, 42).mean(1)
    D["s4"] = {"P": r(P, 2), "rt": png("s4_rt", rt_ds, lo=float(np.percentile(rt, 5)), hi=float(rt.max())),
               "seconds": len(rt) / 200,
               # the three grids, in units of the 256-point bin: 512 -> k/2, odd 1024 -> (2j+1)/4, odd 2048 -> (2j+1)/8
               "g512": {"pos": r(np.arange(42) / 2 * BIN_CM, 3), "v": r(P, 2)},
               "g1024": {"pos": r((2 * np.arange(42) + 1) / 4 * BIN_CM, 3), "v": r(x["s04_q_frame0"].mean(0), 2)},
               "g2048": {"pos": r((2 * np.arange(84) + 1) / 8 * BIN_CM, 3), "v": r(x["s04_e_frame0"].mean(0), 2)}}

    # 5 gain
    D["s5"] = {"gain": r(x["s05_gain_db"], 3), "before": r(x["s05_before"], 3), "after": r(x["s05_after"], 3)}

    # 6 nine readings
    pos, gos = x["s06_pos"], x["s06_gos"]
    order = np.argsort([DELTA[int(g)] for g in gos])
    def grid_of(dl):
        return "512" if abs(dl * 2 - round(dl * 2)) < 1e-9 else ("1024" if abs(dl * 4 - round(dl * 4)) < 1e-9 else "2048")
    D["s6"] = {"rows": [{"delta": DELTA[int(gos[i])], "delta_cm": DELTA[int(gos[i])] * BIN_CM, "grid": grid_of(DELTA[int(gos[i])]),
                         "pos_cm": r(pos[i] * BIN_CM, 2), "mag": r(x["s06_mag"][i], 2)} for i in order],
               "bins_cm": r(np.arange(3, 21) * BIN_CM, 2)}

    # 7 windows / complex plane
    zc = x["s07_z_chest"][:, 0]
    s = zc.mean()
    D["s7"] = {"starts": T["window_starts_s"], "re": r(zc.real[::2], 2), "im": r(zc.imag[::2], 2),
               "s": [float(s.real), float(s.imag)], "rad": float(np.abs(zc - s).max()),
               "dyn": r((zc - s).real[::4], 2), "dyn_t": 4 / 200}

    # 8 spectra
    jc = T["chest"]["dbp_bin"][0] - 3
    Pl = x["s08_P_logmean"][:, jc]
    m40, sb = x["s08_m40"][0], x["s08_sbp"][0]
    lo1, hi1 = float(np.percentile(m40, 2)), float(np.percentile(m40, 99.5))
    lo2, hi2 = float(np.percentile(sb, 2)), float(np.percentile(sb, 99.5))
    D["s8"] = {"f": r(np.arange(1, 400) * 0.25, 3), "P": r(Pl[1:], 3), "cells": r(x["s08_cells"], 4),
               "dbp": [png(f"s8_dbp_{c}", m40[c], lo=lo1, hi=hi1, flip=True) for c in range(12)],
               "sbp": [png(f"s8_sbp_{c}", sb[c], lo=lo2, hi=hi2, flip=True) for c in range(12)],
               "tap_dbp": r(x["s08_tapers_dbp"][:, ::2], 4), "tap_sbp": r(x["s08_tapers_sbp"][:, ::5], 4)}

    # 9 chest
    rr, cf = x["s09_r"], x["s09_cfrac"]
    c0b = int(x["s09_chest"][0, 0])
    csb = int(np.round(x["s09_cfrac_sbp"][0]))
    D["s9"] = {"bins_cm": r(np.arange(3, 21) * BIN_CM, 2), "r": r(rr[0], 3), "chest_cm": float(cf[0, 0] * BIN_CM),
               "chest_bin": float(cf[0, 0]), "chest_bins_win": r(cf[0], 2),
               "sbp_bins": crop(csb, 1, 9).tolist(), "dbp_bins": crop(c0b, 1, 5).tolist(),
               "sbp_crop_cm": r(crop(csb, 1, 9) * BIN_CM, 2), "dbp_crop_cm": r(crop(c0b, 1, 5) * BIN_CM, 2)}

    # 10 extra DBP maps
    items = [("beat shape (bsm)", x["s10_bsm"][0][0]), ("link to chest (xr)", x["s10_xr"][0][2]),
             ("link to neighbour (xra)", x["s10_xra"][0][2]), ("50-100 Hz noise (hf)", x["s10_hf"][0][0])]
    D["s10"] = [{"name": nm, "img": png(f"s10_{i}", M, "div" if M.min() < 0 else "seq",
                                        lo=None if M.min() < 0 else float(M.min()),
                                        hi=None if M.min() < 0 else float(M.max()), flip=True)}
                for i, (nm, M) in enumerate(items)]

    # 11 beats
    B = T["beat"]
    ci = B["ci"]
    Wt, m = x["s11_W"].astype(np.float32), x["s11_m"]
    kept = np.nonzero(m)[0]
    D["s11"] = {"ph": r(x["s11_ph"][0, ci], 4), "tk": r(x["s11_tk"], 3), "acf": r(x["s11_acf_env"][:250], 4),
                "T": B["T"], "bpm": 60 / B["T"], "beats": r(Wt[kept, ci, 0], 4), "n": int(m.sum()),
                "slots": int(len(m))}

    # 12 chest candidates
    bpl, cb, cw = x["s12_bpl"], x["s12_cand_bins"], x["s12_cand_w"]
    rp = np.log10(np.mean(10.0 ** bpl[0][..., 0].astype(np.float64), 0))
    D["s12"] = {"bins_cm": r(np.arange(4, 20) * BIN_CM, 2), "r": r(rp, 3),
                "cand": [{"cm": float(int(cb[0, j]) * BIN_CM), "w": float(cw[0, j]), "r": float(rp[int(cb[0, j]) - 4])}
                         for j in range(cb.shape[1]) if cb[0, j] >= 0],
                "table": [{"bins": [int(b) for b in bb], "w": [float(w) for w in ww]}
                          for bb, ww in zip(T["candidates"]["bins"], T["candidates"]["weights"])]}

    # 13 model inputs: one PNG per channel (map nets) or per kept beat (beat nets)
    nets = []
    for key in ORDER:
        kz, kw = f"s13_{key}_z", f"s13_{key}_W"
        title, desc = NET_INFO[key]
        if kz in x:
            Az = x[kz][0]
            v = float(np.percentile(np.abs(Az), 99) + 1e-9)
            nets.append({"key": key, "title": title, "desc": desc, "params": T["models"][key]["params"], "kind": "map", "shape": list(Az.shape),
                         "dims": ["channels", "distance bins", "frequency cells"],
                         "slices": [png(f"s13_{key}_{c}", Az[c], "div", hi=v, flip=True) for c in range(Az.shape[0])]})
        elif kw in x:
            Aw = x[kw][0]
            mk = x[f"s13_{key}_m"][0]
            kk = np.nonzero(mk)[0]
            v = float(np.percentile(np.abs(Aw[kk]), 99) + 1e-9)
            nets.append({"key": key, "title": title, "desc": desc, "params": T["models"][key]["params"], "kind": "beat", "shape": list(Aw.shape),
                         "used": int(len(kk)), "dims": ["beat slots", "channels", "bands", "points per beat"],
                         "slices": [png(f"s13_{key}_{b}", Aw[b, :, 0, :], "div", hi=v) for b in kk]})
    D["s13"] = nets

    # 14 inside XSxikdO
    key = "XSxikdO_sbp"
    want = {"Conv2d": "convolution", "MaxPool2d": "down-sample", "Pool": "pool to a vector", "GLinear": "dense layer"}
    layers = [l_ for l_ in T["models"][key]["layers"] if l_["type"] in want and not l_["name"].startswith("me.se")]
    A0 = x[f"s13_{key}_z"][0]
    seq = [{"name": "input", "shape": list(A0.shape), "maps": [png("s14_0_%d" % i, A0[c], "div", flip=True)
                                                               for i, c in enumerate(np.linspace(0, 13, 4).astype(int))]}]
    for i, l_ in enumerate(layers, 1):
        a = x.get(f"s14_{key}::{l_['name']}")
        maps = []
        if a is not None:
            a = np.asarray(a, np.float32)
            if a.ndim == 3:
                per = a.shape[0] // 12 if a.shape[0] % 12 == 0 else a.shape[0]
                maps = [png(f"s14_{i}_{j}", a[c], "div", flip=True)
                        for j, c in enumerate(np.linspace(0, max(per - 1, 0), 4).astype(int))]
            elif a.ndim == 2:
                maps = [png(f"s14_{i}_0", a, "div")]
        seq.append({"name": want[l_["type"]], "layer": l_["name"], "shape": l_["out"], "maps": maps})
    D["s14"] = {"key": key, "params": T["models"][key]["params"], "seq": seq}

    # physics view: chest bin over 10 s -> circle fit -> angle -> displacement -> breathing / heart bands
    from scipy.signal import butter, sosfiltfilt
    LAM_MM = 4.8198                                                   # wavelength at 62.2 GHz (config_used.cfg)
    z = x["s07_z_chest"][:, 0].astype(np.complex128)
    A = np.c_[z.real, z.imag, np.ones(len(z))]
    bq = -(z.real ** 2 + z.imag ** 2)
    a_, b_, c_ = np.linalg.lstsq(A, bq, rcond=None)[0]                # Kasa circle fit
    cen = complex(-a_ / 2, -b_ / 2)
    rad = float(np.sqrt(max(abs(cen) ** 2 - c_, 1e-9)))
    ang_w = np.angle(z - cen)
    ang = np.unwrap(ang_w)
    disp = (ang - ang.mean()) * LAM_MM / (4 * np.pi)
    sos_b = butter(2, [0.1, 0.5], "bandpass", fs=200, output="sos")
    sos_h = butter(2, [0.8, 2.5], "bandpass", fs=200, output="sos")
    br, hr = sosfiltfilt(sos_b, disp), sosfiltfilt(sos_h, disp)
    sp = np.abs(np.fft.rfft((disp - disp.mean()) * np.hanning(len(disp)), 8 * len(disp))) ** 2
    fq = np.fft.rfftfreq(8 * len(disp), 1 / 200)
    keep = fq <= 4.0
    D["iq"] = {"lam_mm": LAM_MM, "mm_per_rad": LAM_MM / (4 * np.pi), "fs": 200 / 4,
               "re": r(z.real[::4], 1), "im": r(z.imag[::4], 1), "cen": [cen.real, cen.imag], "rad": rad,
               "amp": r(np.abs(z)[::4], 1), "ang_w": r(ang_w[::4], 3), "ang": r(ang[::4] - ang[0], 3),
               "disp": r(disp[::4], 4), "breath": r(br[::4], 4), "heart": r(hr[::4], 4),
               "spec_f": r(fq[keep][::2], 3), "spec": r(10 * np.log10(sp[keep][::2] / sp[keep].max() + 1e-12), 2),
               "disp_pp": float(np.ptp(br)), "heart_pp": float(np.percentile(hr, 98) - np.percentile(hr, 2))}

    # 15 results
    R = T["result"]
    D["s15"] = {"sbp": R["sbp"], "dbp": R["dbp"], "omron": R["omron"], "members": R["members"], "cen": R["cen"], "a3_w": R["a3_w"],
                "points": sorted(T.get("points") or [], key=lambda d: d["point"])}
    if D["s15"]["points"]:
        ps = D["s15"]["points"]
        D["s15"]["mae"] = {"sbp": float(np.mean([abs(p["sbp"] - p["sbp_ref"]) for p in ps])),
                           "dbp": float(np.mean([abs(p["dbp"] - p["dbp_ref"]) for p in ps]))}
    (OUT / "data.json").write_text(json.dumps(D, separators=(",", ":")), encoding="utf-8")
    print(f"{png.n} PNGs + data.json ({(OUT / 'data.json').stat().st_size / 1e3:.0f} kB) -> {OUT}")


def main():
    ap = argparse.ArgumentParser(prog="python -m s2m.remotion_data")
    ap.add_argument("run_dir")
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    if a.run_dir == "latest":
        run_dir = HERE / "out" / (HERE / "out" / "latest.txt").read_text(encoding="utf-8").strip()
    export(run_dir)


if __name__ == "__main__":
    main()
