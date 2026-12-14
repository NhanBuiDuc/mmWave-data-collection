"""One B1 (9-point) measurement, raw ADC -> SBP / DBP, step by step (05_README_Signal_to_Model.pdf, deployed v8.2).

Writes  s2m/out/<session>_<point>/
    steps.npz      every array the videos draw, one key prefix per step (s01_ ... s15_)
    trace.json     shapes, checks against the deployed code, per-layer shapes of the 9 networks, products, 9-point table
    trace.js       the same JSON as `window.TRACE = ...` (the app opens it from file://)

    python -m s2m.pipeline --session 20261125_Ha_lan1 --point P5 --offset 60 --L 30 [--points all]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from s2m import bridge
from s2m import frontend as FE

OUT = Path(__file__).resolve().parent / "out"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f"array{tuple(x.shape)} {x.dtype}"
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def shape_of(x):
    return list(np.shape(x))


def maxdiff(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    ok = np.isfinite(a) & np.isfinite(b) if not np.iscomplexobj(a) else np.ones(a.shape, bool)
    return float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0


# ================================================================================================ model hooks
class Tracer:
    """Records, for every member network, the model input it receives and every module's output shape (first call per module)."""
    def __init__(self, P):
        self.P = P
        self.layers = {k: [] for k in P.m}
        self.inputs = {k: None for k in P.m}
        self.acts = {k: {} for k in P.m}
        self.hooks = []
        for key, M in P.m.items():
            seen = set()
            for name, mod in M.net.named_modules():
                if name == "":
                    continue
                self.hooks.append(mod.register_forward_hook(self._hook(key, name, mod, seen)))
            self._wrap_inputs(key, M)

    def _hook(self, key, name, mod, seen):
        def f(m, inp, out):
            if name in seen:
                return
            seen.add(name)
            o = out[0] if isinstance(out, (tuple, list)) else out
            if not hasattr(o, "shape"):
                return
            ins = [list(t.shape) for t in inp if hasattr(t, "shape")]
            nparam = int(sum(p.numel() for p in m.parameters(recurse=False)))
            leaf = len(list(m.children())) == 0
            self.layers[key].append(dict(name=name, type=type(m).__name__, out=list(o.shape), inp=ins[:2], params=nparam,
                                         leaf=leaf, depth=name.count(".")))
            if o.ndim >= 2 and o.numel() <= 4_000_000:
                self.acts[key][name] = o[0].detach().float().cpu().numpy().astype(np.float16)
        return f

    def _wrap_inputs(self, key, M):
        if hasattr(M, "inputs"):
            orig = M.inputs

            def inputs(X, X2=None, _o=orig, _k=key):
                z, idx, cf = _o(X, X2)
                if self.inputs[_k] is None:
                    self.inputs[_k] = dict(z=np.asarray(z), idx=np.asarray(idx), cf=np.asarray(cf))
                return z, idx, cf
            M.inputs = inputs
        else:
            orig = M.raw

            def raw(D, _o=orig, _k=key):
                if self.inputs[_k] is None:
                    self.inputs[_k] = {k: np.asarray(v) for k, v in D.items()}
                return _o(D)
            M.raw = raw

    def close(self):
        for h in self.hooks:
            h.remove()


# ================================================================================================ the run
def run(session: str, point: str, offset_s: float = 60.0, L: int = 30, dev: str = "cpu", points: str = "one"):
    t_all = time.time()
    V8, V81, V82 = bridge.setup()
    steps = bridge.b1_steps(session)
    row = steps[steps.point == point].iloc[0]
    frame0 = int(row.frame_start + round(offset_s * FE.FS))
    out_dir = OUT / f"{session}_{point}"
    out_dir.mkdir(parents=True, exist_ok=True)
    D, T = {}, dict(session=session, point=point, point_xy_cm=bridge_point(point), offset_s=offset_s, L=L, frame0=frame0,
                    step_row=_jsonable(row.to_dict()), checks={}, shapes={}, timings={})
    log = lambda *a: print(f"[{time.time() - t_all:6.1f} s]", *a, flush=True)          # noqa: E731

    # ------------------------------------------------------------------ s01 A.2 bytes -> complex samples
    adc, inv, q = bridge.read_measurement(session, frame0, L)
    T["frames"] = q
    log("read", adc.shape, q)
    D["s01_int16_head"] = adc[0, :64].astype(np.int16)
    D["s01_int16_frame0"] = adc[0].astype(np.int16)
    c0 = FE.decode(adc[:1])[0]
    D["s01_c_frame0"] = c0
    D["s01_c_twolane_frame0"] = FE.decode_two_lane(adc[:1])[0]
    x = adc[:2000].astype(np.float64).reshape(2000, -1, 4)
    T["checks"]["iq_corr_n_n1"] = float(np.mean([np.corrcoef(x[:, :, 0].ravel(), x[:, :, 1].ravel())[0, 1],
                                                 np.corrcoef(x[:, :, 2].ravel(), x[:, :, 3].ravel())[0, 1]]))
    T["checks"]["iq_corr_n_n2"] = float(np.corrcoef(x[:, :, 0].ravel(), x[:, :, 2].ravel())[0, 1])
    spec = {}
    for name, dec in (("deployed", FE.decode), ("two_lane", FE.decode_two_lane)):
        acc = np.zeros(256)
        for a in range(0, 2000, 250):
            cc = dec(adc[a:a + 250])
            S = np.fft.fft(cc - cc.mean(-1, keepdims=True), axis=-1).mean(1)          # loop mean, (n, 3, 4, 256)
            acc += (np.abs(S - S.mean(0)) ** 2).mean((0, 1, 2))                       # dynamic power
        spec[name] = acc / 8
        D[f"s01_spec_{name}"] = 10 * np.log10(spec[name] + 1e-12)
    T["checks"]["mirror_db_deployed"] = float(10 * np.log10(spec["deployed"][3:21].sum() / spec["deployed"][236:254].sum()))
    T["checks"]["mirror_db_two_lane"] = float(10 * np.log10(spec["two_lane"][3:21].sum() / spec["two_lane"][236:254].sum()))
    T["shapes"]["adc_int16"] = shape_of(adc)
    T["shapes"]["decoded"] = [len(adc), 4, 3, 4, 256]

    # ------------------------------------------------------------------ s02 A.3 frame layout
    sl = FE.decode(adc[:400])                                                          # (400, 4, 3, 4, 256)
    D["s02_chirp_tx1rx1"] = sl[:, 0, 0, 0, :].real.astype(np.float32)                 # fast time x slow time, loop 0
    D["s02_frame0_abs"] = np.abs(c0).astype(np.float32)                                # (4, 3, 4, 256)
    del sl

    # ------------------------------------------------------------------ s03 A.4 invalid / zero frames
    import pandas as pd
    clk = pd.read_csv(bridge.B1_ROOT / session / "frame_clock.csv")
    seg = clk[(clk.frame >= frame0) & (clk.frame < frame0 + len(adc))]
    D["s03_invalid"] = inv
    D["s03_zero"] = ~np.any(adc != 0, axis=1)
    D["s03_dt_ms"] = (np.diff(seg.pc_perf_s.to_numpy()) * 1e3).astype(np.float32)
    D["s03_missing_bytes"] = seg.missing_bytes.to_numpy().astype(np.int32)
    whole = clk.missing_bytes.to_numpy()
    T["checks"]["session_frames_with_missing_bytes"] = int((whole > 0).sum())
    T["checks"]["session_frames_in_clock"] = int(len(clk))

    # ------------------------------------------------------------------ s04 / s05 A.5 range FFT, A.6 HPF gain
    t0 = time.time()
    g512, gq, ge = FE.range_grids_from_adc(adc)
    T["timings"]["range_grids_own"] = time.time() - t0
    log("grids", g512.shape, gq.shape, ge.shape)
    full = FE.range_fft(FE.decode(adc[:1]), 512)[0]                                    # one frame, whole 512 grid (12, 512)
    D["s04_profile512_frame0"] = np.abs(full).astype(np.float32)
    D["s04_rt512"] = np.abs(g512).mean(1).astype(np.float32)                           # (n, 42) range-time magnitude
    D["s04_q_frame0"] = np.abs(gq[0]).astype(np.float32)
    D["s04_e_frame0"] = np.abs(ge[0]).astype(np.float32)
    D["s05_gain_db"] = FE.hpf_gain_db(np.arange(42) / 2).astype(np.float32)
    D["s05_before"] = np.abs(g512).mean((0, 1)).astype(np.float32)
    D["s05_after"] = np.abs(FE.hpf_compensate(g512, np.arange(42) / 2)).mean((0, 1)).astype(np.float32)
    T["shapes"].update(rF512=shape_of(g512), rQ=shape_of(gq), rE=shape_of(ge))

    # ------------------------------------------------------------------ s06 A.7 nine readings (+ fill, A.4)
    R0 = FE.readings(g512, gq, ge, FE.GS9)
    RF = {go: FE.fill_invalid(R0[go], inv) for go in FE.GS9}
    D["s06_mag"] = np.stack([np.abs(RF[go]).mean((0, 1)) for go in FE.GS9]).astype(np.float32)          # (9, 18)
    D["s06_pos"] = np.stack([FE.reading_positions(go) for go in FE.GS9]).astype(np.float32)             # (9, 18)
    D["s06_gos"] = np.array(FE.GS9)
    T["shapes"]["reading"] = shape_of(RF[0])

    # ------------------------------------------------------------------ s07..s09 A.8 windows, A.9 spectra, A.10 chest
    starts = FE.window_starts(L)
    T["window_starts_s"] = [a / FE.FS for a in starts]
    own = {}
    for go in FE.GS9:
        for a in starts:
            own[(go, a)] = FE.window_maps(RF[go][a:a + FE.W10].astype(np.complex128))
    w0 = own[(0, starts[0])]
    z0 = RF[0][starts[0]:starts[0] + FE.W10]
    jc = w0["chest"] - 3
    D["s07_z_chest"] = z0[:, :, jc].astype(np.complex64)                              # (2000, 12)
    D["s07_s"] = w0["s"].astype(np.complex64)                                         # (12, 18)
    D["s07_absmean"] = np.abs(z0).mean(0).astype(np.float32)                          # (12, 18)
    D["s08_tapers_dbp"] = FE.TAPERS_DBP.astype(np.float32)
    D["s08_tapers_sbp"] = FE.TAPERS_SBP.astype(np.float32)
    D["s08_P_logmean"] = np.log10(w0["P"][:400].mean(1) + 1e-12).astype(np.float32)  # (400 positive freqs, 18)
    D["s08_m40"] = np.stack([own[(0, a)]["m40"] for a in starts])                     # (nW, 12, 18, 40)
    D["s08_hf"] = np.stack([own[(0, a)]["hf"] for a in starts])
    D["s08_sbp"] = np.stack([own[(0, a)]["sbp_c40"] for a in starts])
    D["s08_cells"] = FE.CELLS
    D["s09_r"] = np.stack([[own[(go, a)]["r"] for a in starts] for go in FE.GS9]).astype(np.float32)   # (9, nW, 18)
    D["s09_chest"] = np.array([[own[(go, a)]["chest"] for a in starts] for go in FE.GS9])
    D["s09_cfrac"] = np.array([[own[(go, a)]["c_frac"] for a in starts] for go in FE.GS9])
    D["s09_r_sbp"] = np.stack([own[(0, a)]["r_sbp"] for a in starts]).astype(np.float32)
    D["s09_cfrac_sbp"] = np.array([own[(0, a)]["c_frac_sbp"] for a in starts])
    T["shapes"].update(window=[FE.W10, 12, 18], P=[800, 12, 18], m40=[12, 18, 40], hf=[12, 18, 40], sbp_c40=[12, 18, 40])
    T["chest"] = dict(dbp=[float(x) for x in D["s09_cfrac"][0]], sbp=[float(x) for x in D["s09_cfrac_sbp"]],
                      dbp_bin=[int(x) for x in D["s09_chest"][0]])
    log("own maps", len(own))

    # ------------------------------------------------------------------ deployed front end + models (with hooks)
    t0 = time.time()
    P = bridge.predictor(dev)
    T["timings"]["load_models"] = time.time() - t0
    t0 = time.time()
    F = P.fe.features(adc, inv, L, P.need(L))
    T["timings"]["deployed_front_end"] = time.time() - t0
    log("deployed front end", F["seconds"])
    ck = T["checks"]
    ck["grids_rF512_max_abs_diff"] = maxdiff(g512, F["grids"]["rF512"])
    ck["grids_rQ_max_abs_diff"] = maxdiff(gq, F["grids"]["rQ"])
    ck["grids_rE_max_abs_diff"] = maxdiff(ge, F["grids"]["rE"])
    ck["grid_rF512_scale"] = float(np.abs(g512).max())
    dm = [maxdiff(np.stack([own[(go, a)]["m40"] for a in starts]), F["dbp"][go]["m40"]) for go in FE.GS9]
    dh = [maxdiff(np.stack([own[(go, a)]["hf"] for a in starts]), F["dbp"][go]["hf"]) for go in FE.GS9]
    sg = list(F["sbp"].keys())
    ds = [maxdiff(np.stack([own[(go, a)]["sbp_c40"] for a in starts]), F["sbp"][go]) for go in sg]
    ck.update(m40_max_abs_diff=max(dm), hf_max_abs_diff=max(dh), sbp_c40_max_abs_diff=max(ds), sbp_readings=list(sg))

    # s10 A.11 DBP streams (deployed), go 0
    for k in ("bsm", "xr", "xra", "hf"):
        D[f"s10_{k}"] = np.asarray(F["dbp"][0][k])
    D["s10_xr_rx"] = np.asarray(F["grp"][0]["xr_rx"])
    D["s10_xra_rx"] = np.asarray(F["grp"][0]["xra_rx"])
    T["shapes"].update({k: shape_of(F["dbp"][0][k][0]) for k in ("bsm", "xr", "xra", "hf")})
    T["shapes"].update(xr_rx=shape_of(F["grp"][0]["xr_rx"][0]), xra_rx=shape_of(F["grp"][0]["xra_rx"][0]))

    # s11 A.12 beat pipeline internals on window 0, reading 0 (deployed functions)
    beat = beat_internals(V8, R0[0][:FE.W10], inv[:FE.W10])
    D.update({f"s11_{k}": v for k, v in beat.items() if isinstance(v, np.ndarray)})
    T["beat"] = {k: _jsonable(v) for k, v in beat.items() if not isinstance(v, np.ndarray) or v.size <= 64}
    tk10 = F["tok10"][0]
    T["shapes"]["tok10_W"] = shape_of(tk10["W"])
    if "tok20" in F:
        T["shapes"]["tok20_W"] = shape_of(F["tok20"][0]["W"])
    ck["beat_tokens_max_abs_diff"] = maxdiff(beat["W"].astype(np.float32), np.asarray(tk10["W"][0], np.float32))

    # s12 A.13 chest candidates
    from fivemin import ccand_n12 as CC, beatsel_rb as B
    cci, ccf, cwr, cwc = CC.beat_candidates(np.asarray(tk10["bpl"]))
    D["s12_bpl"] = np.asarray(tk10["bpl"])                                            # (nW, 3, 16, 4)
    D["s12_cand_bins"] = np.where(cci >= 0, cci + B.S0, -1)
    D["s12_cand_frac"] = ccf
    D["s12_cand_w"] = cwr
    T["candidates"] = dict(bins=_jsonable(D["s12_cand_bins"]), weights=_jsonable(np.round(cwr, 4)))

    # s13..s15 models
    tr = Tracer(P)
    t0 = time.time()
    res = P.predict_features(F, L, diag=True)
    T["timings"]["models"] = time.time() - t0
    tr.close()
    log("models", res["sbp"], res["dbp"])
    missing = [k for k, v in tr.inputs.items() if v is None]
    if missing:                                    # the 10-s members (PSxikdO, RBSt_Laug) only run in the 10-s branch
        F10 = P.fe.features(adc[:FE.W10], inv[:FE.W10], 10, P.need(10))
        tr10 = Tracer(P)
        res10 = P.predict_features(F10, 10, diag=False)
        tr10.close()
        for k in missing:
            tr.inputs[k], tr.layers[k], tr.acts[k] = tr10.inputs[k], tr10.layers[k], tr10.acts[k]
        T["result_10s_first_window"] = dict(sbp=res10["sbp"], dbp=res10["dbp"], members=res10["members"])
        T["traced_in_10s_branch"] = missing
        log("10-s branch for", missing, res10["sbp"], res10["dbp"])
    T["result"] = dict(sbp=res["sbp"], dbp=res["dbp"], sbp_v81=res.get("sbp_v81"), members=res["members"], cen=res["cen"],
                       omron=dict(sbp=float(row.sbp_ref), dbp=float(row.dbp_ref), sbp_before=float(row.sbp_before),
                                  dbp_before=float(row.dbp_before), sbp_after=float(row.sbp_after), dbp_after=float(row.dbp_after)),
                       a3_w=P.choices[f"a3_{L}"]["w"])
    T["models"] = {}
    for key, M in P.m.items():
        inp = tr.inputs[key]
        info = dict(kind="map" if hasattr(M, "inputs") else "beat", layers=tr.layers[key], module=M.S.get("module"),
                    params=int(sum(p.numel() for p in M.net.parameters())), seeds=len(M.S.get("seeds", [])))
        if inp is not None:
            info["input_shapes"] = {k: shape_of(v) for k, v in inp.items()}
            for k, v in inp.items():
                if v.dtype.kind in "fc" and v.ndim >= 2:
                    D[f"s13_{key}_{k}"] = v[:1].astype(np.float32)
                elif v.ndim >= 1 and v.size <= 4096:
                    D[f"s13_{key}_{k}"] = v[:1]
        T["models"][key] = info
    for key, acts in tr.acts.items():
        if key in ("XSxikdO_sbp", "BSXaDHn_dbp", "RBNdm_dbp"):
            for name, a in acts.items():
                if a.size <= 600_000:
                    D[f"s14_{key}::{name}"] = a
    T["ridge"] = dict(blocks=list(V8.RIDGE_BLOCKS), dims=_jsonable(P.R.get("dims")))
    raw = res["raw"]
    D["s15_raw_keys"] = np.array(list(raw.keys()))
    for k, v in raw.items():
        D[f"s15_raw_{k}"] = np.asarray(v, np.float32)

    # ------------------------------------------------------------------ the 9 points of the session
    if points != "one":
        tab = []
        for _, r in steps.iterrows():
            a, iv, _ = bridge.read_measurement(session, int(r.frame_start + round(offset_s * FE.FS)), L)
            o = P.predict_segment(a, iv, L, diag=False)
            tab.append(dict(point=r.point, x_cm=bridge_point(r.point)[0], y_cm=bridge_point(r.point)[1], order=int(r.step // 2),
                            sbp=o["sbp"], dbp=o["dbp"], sbp_ref=float(r.sbp_ref), dbp_ref=float(r.dbp_ref)))
            log("point", r.point, round(o["sbp"], 1), round(o["dbp"], 1), "Omron", r.sbp_ref, r.dbp_ref)
        T["points"] = sorted(tab, key=lambda d: d["point"])

    T["timings"]["total"] = time.time() - t_all
    np.savez_compressed(out_dir / "steps.npz", **D)
    js = json.dumps(_jsonable(T), indent=1)
    (out_dir / "trace.json").write_text(js, encoding="utf-8")
    (out_dir / "trace.js").write_text("window.TRACE = " + js + ";\n", encoding="utf-8")
    (OUT / "latest.txt").write_text(out_dir.name, encoding="utf-8")                    # the app opens the last run
    (OUT / "latest.js").write_text(f"window.LATEST_RUN = {json.dumps(out_dir.name)};\n", encoding="utf-8")
    log("saved", out_dir)
    return out_dir


def bridge_point(p):
    return list(bridge.B1_POINTS[p])


def beat_internals(V8, rw, invw):
    """A.12 on one 10-s window (deployed functions, same order as final_v8.window_tokens) + the curves the video shows."""
    from scipy import signal as sg
    from fivemin import beatsel_rb as B, wb_features3 as WF3
    ph, env = WF3.window(rw, invw)                                     # (3, 18, 1000) each
    bp = V8._bandpow(rw, invw)                                         # (3, 18, 4)
    s_ = slice(1, 1 + B.NS_BIN)
    ph, env, bp = ph[:, s_], env[:, s_], bp[:, s_]
    old = B.TOKTX
    B.TOKTX = [0, 1, 2]
    try:
        ci, cf = B.chest(bp)
        cb = B.seg_candidates("P", ci, bp)
        tk, info = B.seg3g(ph, env, cb)
        T = info["T"]
        W, m, tkn, rr, ns = B.beat_waves(ph, env, tk, T, V8._KD[10])
        n = ph.shape[-1]
        eh = sg.sosfiltfilt(B.SOS_H, env[:, cb].reshape(-1, n), axis=-1)
        ch = B._top_curve(eh, 10)
        cc = B._top_curve(sg.sosfiltfilt(B.SEG_SOS_C, ph[:, cb].reshape(-1, n), axis=-1), 10)
    finally:
        B.TOKTX = old
    return dict(ph=ph.astype(np.float32), env=env.astype(np.float32), bpl=bp.astype(np.float32), ci=int(ci), cf=float(cf),
                cand_bins=np.asarray(cb), tk=np.asarray(tk, np.float32), T=float(T), view=info["view"], q=float(info["q"]),
                acf_env=ch.astype(np.float32), acf_card=cc.astype(np.float32), W=W.astype(np.float16), m=m, rr=rr,
                n_beats=int(m.sum()), S0=int(B.S0))


def main():
    ap = argparse.ArgumentParser(prog="python -m s2m.pipeline")
    ap.add_argument("--session", default="20261125_Ha_lan1")
    ap.add_argument("--point", default="P5")
    ap.add_argument("--offset", type=float, default=60.0, help="seconds after the start of the radar step")
    ap.add_argument("--L", type=int, default=30, choices=(10, 20, 30))
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--points", default="all", choices=("one", "all"), help="also predict the 9 points of the session")
    a = ap.parse_args()
    run(a.session, a.point, a.offset, a.L, a.dev, a.points)


if __name__ == "__main__":
    main()
