"""Improvement log: every attempt so far against ONE baseline, read from the result files (rerun after each new
experiment; add its row to rows()). Baseline = the median BP of the training subjects, leave one subject out over every
subject with real Omron readings (each subject's MAE over its own readings, subjects weighted equally). Each row is
compared with the baseline OF THE SAME PROTOCOL (same subjects, same split), so rows from different cohorts never mix.
How the method was picked decides how far a gain can be trusted:
    written before scoring / frozen blind / nested   honest
    picked after scoring (best of a family)          optimistic
verdict per target: 'giảm MAE' = lower than the baseline, honest selection and (blind, or permutation p < 0.05; a
nested choice without a p is not enough); 'giảm, chưa chắc' = lower, but optimistic or not shown significant;
'không giảm' = not lower.
-> results/bpfeat/IMPROVEMENT_LOG.csv, IMPROVEMENT_LOG.md"""
import torch  # noqa: F401  (before numpy on this PC)
from pathlib import Path

import numpy as np
import pandas as pd

from labelled import sessions

R = Path("results/bpfeat")
HONEST = {"viết trước khi chấm", "chốt trước, mù", "lồng nhau", "mốc"}
N_SUBJ = len({"_".join(p.name.split("_")[1:-1]) for p in sessions()})                  # labelled subjects (Manh's two days: one)


def loso14() -> tuple[dict, list]:
    S = pd.read_csv(R / "33_search14/summary.csv", header=[0, 1], index_col=0)
    get = lambda m, t, sam=True: float(S.loc[m, ("LOSO" if sam else "LOSO w/o SamChen", t)])
    base = {"sbp": get("median", "sbp"), "dbp": get("median", "dbp"), "sbp_ns": get("median", "sbp", False),
            "dbp_ns": get("median", "dbp", False)}
    P = f"LOSO {N_SUBJ} người"
    rows = [dict(area="mốc", what="Trung vị của những người huấn luyện (không radar)", protocol=P, selection="mốc",
                 **base, src="(23) run_radar_search14.py")]
    N = pd.read_csv(R / "33_search14/nested.csv")
    n = lambda D, t, sam=True: float(D[(D.target == t) & ((D.subject != "SamChen") | sam)].mae.mean())
    rows.append(dict(area="đặc trưng radar", what="Chọn lồng nhau trong họ: cơ thể, nhịp thở, HR, Td, LVET (17 phương pháp)",
                     protocol=P, selection="lồng nhau", sbp=n(N, "sbp"), dbp=n(N, "dbp"), sbp_ns=n(N, "sbp", False),
                     dbp_ns=n(N, "dbp", False), src="(23) run_radar_search14.py"))
    for m, what in (("knn3", "kNN-3 trên mọi đặc trưng radar"), ("ridge a=100", "Ridge a=100 trên mọi đặc trưng radar"),
                    ("line[range_extent_m]", "Đường theo bề dày cơ thể (range extent)"),
                    ("line[td_ms]", "Đường theo Td (thời gian tâm trương)"), ("line[hr_bpm]", "Đường theo HR dải SCG")):
        rows.append(dict(area="đặc trưng radar", what=what, protocol=P, selection="chọn sau khi chấm",
                         sbp=get(m, "sbp"), dbp=get(m, "dbp"), sbp_ns=get(m, "sbp", False), dbp_ns=get(m, "dbp", False),
                         src="(23) run_radar_search14.py"))
    for d, fam, sec, script in (("34_pulse_map", "Thời gian đến của mạch", "(25)", "run_pulse_map.py"),
                                ("35_scg_morph", "Hình dạng nhịp SCG", "(26)", "run_scg_morph.py"),
                                ("37_hrv", "Biến thiên nhịp tim (HRV)", "(29)", "run_hrv.py"),
                                ("38_scg_wave_aligned", "Sóng SCG liền pha (IVCT)", "(30)", "run_scg_wave.py --align"),
                                ("39_chest_pulse", "Hình dạng mạch tần thấp ở ngực", "(33)", "run_chest_pulse.py"),
                                ("41_hrv_refined", "HRV từng nhịp trên mốc đã tinh chỉnh", "(36)", "run_hrv_refined.py")):
        if not (R / d / "bp.csv").exists():
            continue
        B = pd.read_csv(R / d / "bp.csv")
        L = B[B.kind == "loso"].set_index("method").drop("median", errors="ignore")
        own = [f"line[{f}_new]" if f"line[{f}_new]" in L.index else f"line[{f}]"   # renamed on a clash (run_pulse_bp)
               for f in pd.read_csv(R / d / "stability.csv").query("stable").feature]
        L = L[L.index.isin(own)]                                           # the family's own (stable) features only
        C = B[B.kind == "corr"]
        for t in ("sbp", "dbp"):                                           # the best line of the family per target
            if not len(L):
                continue
            m = L[t].idxmin()
            f = m[5:-1]
            p = C[(C.feature == f) & (C.target == t)].p_family
            rows.append(dict(area="đặc trưng radar", what=f"{fam}: đường theo {f} (tốt nhất họ cho {t.upper()})", protocol=P,
                             selection="chọn sau khi chấm", sbp=L.loc[m, "sbp"] if t == "sbp" else np.nan,
                             dbp=L.loc[m, "dbp"] if t == "dbp" else np.nan,
                             sbp_ns=L.loc[m, "sbp w/o SamChen"] if t == "sbp" else np.nan,
                             dbp_ns=L.loc[m, "dbp w/o SamChen"] if t == "dbp" else np.nan,
                             p=float(p.iloc[0]) if len(p) else np.nan, src=f"{sec} {script}"))
        Nn = B[B.kind == "nested"]
        if len(Nn):
            rows.append(dict(area="đặc trưng radar", what=f"Chọn lồng nhau: họ cũ + {fam.lower()}", protocol=P,
                             selection="lồng nhau", sbp=n(Nn, "sbp"), dbp=n(Nn, "dbp"), sbp_ns=n(Nn, "sbp", False),
                             dbp_ns=n(Nn, "dbp", False), src=f"{sec} {script}"))
    K = pd.read_csv(R / "33_search14/windkessel.csv")
    for td, sel, what in (("td_ms", "viết trước khi chấm", "Windkessel W-map trên Td (DBP); SBP = trung vị"),
                          ("td_ens_ms", "viết trước khi chấm", "Windkessel W-map trên Td cả buổi (DBP); SBP = trung vị"),
                          ("td_wave_ms", "viết trước khi chấm", "Windkessel W-map trên Td từ sóng SCG đã căn nhịp (DBP); SBP = trung vị")):
        g = K[(K.td == td) & (K.model == "W-map")]
        m = K[(K.td == td) & (K.model == "median")]
        rows.append(dict(area="mô hình sinh lý", what=what, protocol=P, selection=sel, sbp=m.sbp.mean(), dbp=g.dbp.mean(),
                         sbp_ns=m[m.subject != "SamChen"].sbp.mean(), dbp_ns=g[g.subject != "SamChen"].dbp.mean(),
                         p=0.022 if td == "td_ms" else np.nan, src="(27) run_windkessel.py"))
    if (R / "33_search14/hr_popslope.csv").exists():
        H = pd.read_csv(R / "33_search14/hr_popslope.csv")
        for _, h in H.iterrows():
            pre = h.hr == "hr_sp5"                                         # exactly the 05/11 pre-registered spec
            t = h.target
            rows.append(dict(area="mô hình sinh lý", protocol=P, p=h.p, src="(31) run_hr_popslope.py",
                             what=f"HR × hệ số góc quần thể WHO ({'SP5, như đã chốt' if pre else 'HR dải SCG'}), {t.upper()}",
                             selection="viết trước khi chấm" if pre else "chọn sau khi chấm",
                             **{t: h.mae, f"{t}_ns": h.mae_ns},
                             note=f"SamChen giảm {h.samchen_gain:.1f}; bỏ SamChen {h.median_mae_ns:.2f} → {h.mae_ns:.2f}"))
    if (R / "33_search14/windkessel_hr.csv").exists():
        K2 = pd.read_csv(R / "33_search14/windkessel_hr.csv")
        for _, h in K2.iterrows():
            pre = h.hr in ("hr_sp5", "hr_sp5 + PP")
            rows.append(dict(area="mô hình sinh lý", protocol=P, p=h.p, src="(32) run_windkessel_hr.py",
                             what=f"Windkessel, MAP theo HR × hệ số WHO ({ {'hr_sp5': 'SP5', 'hr_bpm': 'HR dải SCG', 'hr_sp5 + PP': 'SP5; SBP = DBP này + PP trung vị'}.get(h.hr, 'SP5 + cổng chất lượng: trung vị khi Td radar không tin cậy') }), {h.target.upper()}",
                             selection="viết trước khi chấm" if pre else "chọn sau khi chấm",
                             **{h.target: h.mae, f"{h.target}_ns": h.mae_ns}))
    W = pd.read_csv(R / "33_search14/windkessel_pp.csv")
    for z, sel in (("one", "viết trước khi chấm"), ("w50", "chọn sau khi chấm")):
        g = W[W.z == z]
        rows.append(dict(area="mô hình sinh lý", what=f"SBP = DBP Windkessel + PP (z = {z})", protocol=P, selection=sel,
                         sbp=g.sbp.mean(), dbp=np.nan, sbp_ns=g[g.subject != "SamChen"].sbp.mean(), dbp_ns=np.nan,
                         p=0.23 if z == "w50" else np.nan, src="(28) run_windkessel_pp.py"))
    return base, rows


def loso13() -> list:
    P = "LOSO 13 người (chưa có Bảo)"
    L = pd.read_csv(R / "29_prereg_0511/loso13.csv")
    s = [c for c in L.columns if c.startswith("s_")]
    L["ns"] = L[[c for c in s if c != "s_SamChen"]].mean(1)
    v = lambda m, t, k="loso_mae": float(L[(L.method == m) & (L.target == t)][k].iloc[0])
    base = {"sbp": v("median (subjects)", "sbp"), "dbp": v("median (subjects)", "dbp"),
            "sbp_ns": v("median (subjects)", "sbp", "ns"), "dbp_ns": v("median (subjects)", "dbp", "ns")}
    rows = [dict(area="mốc", what="Trung vị của những người huấn luyện (không radar)", protocol=P, selection="mốc", **base,
                 src="(21) run_prereg_0511.py")]
    for m, t, what in (("hr5 population slope", "sbp", "HR (SP5) với hệ số góc quần thể WHO"),
                       ("P1[rdm4best] + quality gate", "dbp", "P1[rdm4best] + cổng tim yếu"),
                       ("nearest subject[bf beamshape] k=1", "dbp", "Người gần nhất theo hình dạng beam")):
        rows.append(dict(area="đặc trưng radar", what=what, protocol=P, selection="viết trước khi chấm",
                         **{t: v(m, t), t + "_ns": v(m, t, "ns")}, src="(21) run_prereg_0511.py",
                         note="thiết kế trên 7-11 người đầu, nằm trong 13 người này"))
    D = pd.read_csv(Path("results/bpstudy/loso14/report_summary.csv"))
    for mode, label in (("plain", "CNN trên bản đồ range-time"), ("gate", "CNN, bỏ người tim yếu khỏi huấn luyện")):
        g = D[D["mode"] == mode]
        best = {t: g[g.target == t].sort_values("mae").iloc[0] for t in ("sbp", "dbp")}
        rows.append(dict(area="deep learning", what=f"{label} (biến thể tốt nhất mỗi chỉ số)", protocol="LOSO 13 người (CNN)",
                         selection="chọn sau khi chấm", sbp=best["sbp"].mae, dbp=best["dbp"].mae,
                         sbp_ns=best["sbp"].mae_noSam, dbp_ns=best["dbp"].mae_noSam,
                         base_sbp=best["sbp"].median_mae, base_dbp=best["dbp"].median_mae,
                         base_sbp_ns=best["sbp"].median_mae_noSam, base_dbp_ns=best["dbp"].median_mae_noSam,
                         src="(24) run_dl_loso14.py", note=f"SBP {best['sbp'].arm}, DBP {best['dbp'].arm}; ρ thứ hạng ≤ 0"))
    return rows


def blind(new: bool = False) -> list:
    """new: the blind tests of the frozen Windkessel fit (36_prereg_windkessel, from 06/11), logged after every other row
    so that adding a session never shifts the ids the reports cite."""
    B = pd.read_csv(R / "dashboard/blind.csv")
    wk = {pd.read_csv(p).test.iloc[0] for p in (R / "36_prereg_windkessel").glob("scored_*.csv")}
    B = B[B.subject.isin(wk) == new]
    rows = []
    for g, d in B.groupby("group", sort=False):
        r = dict(area="kiểm tra mù", what=f"Phương pháp radar tốt nhất trong các phương pháp đã chốt", protocol=f"mù {g}",
                 selection="chọn sau khi chấm", added="-".join(g.split(":")[0].split("/")[::-1]),
                 src="run_prereg_windkessel.py score" if new else "REPORT (15)-(23)")
        for t in ("sbp", "dbp"):
            x = d[d.target == t].groupby("method").mae.mean()
            if "median" in x and len(x) > 1:
                o = x.drop("median")
                r[f"base_{t}"] = x["median"]
                r[t] = o.min()
                r["note"] = (r.get("note", "") + f" {t.upper()}: {o.idxmin()}, {int((o < x['median']).sum())}/{len(o)}"
                             f" phương pháp chốt thắng trung vị;").strip()
        rows.append(r)
    return rows


def history() -> list:
    """earlier cohorts, numbers from REPORT.md (no file of their own kept in one place)."""
    H = [("LOSO 7 người", "HR (E0) Theil-Sen + cổng, SBP", 2.90, np.nan, 3.43, np.nan, "(9)-(14)", "p hoán vị 0,034; không lặp lại khi mù (Ha, Phuc, Minh: 11,52 so với 9,36)"),
         ("LOSO 7 người", "P1[rdm4best] + cổng, DBP", np.nan, 3.59, np.nan, 4.24, "(14)", "không lặp lại khi mù"),
         ("LOSO 7 người", "CNN A + cổng, DBP", np.nan, 3.71, np.nan, 4.37, "(14) run_loso7g.sh", "mốc là trung bình huấn luyện"),
         ("LOSO 10 người", "P1[rdm4best] + cổng, DBP", np.nan, 4.48, np.nan, 5.07, "(16)", ""),
         ("LOSO 11 người", "hr5 TS + cổng, DBP", np.nan, 5.00, np.nan, np.nan, "(19)", "trung vị SBP 5,61 là tốt nhất cho SBP")]
    return [dict(area="lịch sử", what=w, protocol=p, selection="chọn sau khi chấm", sbp=s, dbp=d, base_sbp=bs, base_dbp=bd,
                 src=f"REPORT {src}", note=note) for p, w, s, d, bs, bd, src, note in H]


def signal() -> list:
    """heart-rate error vs the Polar H10 (bpm), the signal-processing chain; not BP."""
    H = pd.read_csv(R / "dashboard/hr_check.csv").dropna(subset=["h10"])
    rows = [dict(area="xử lý tín hiệu", what="HR live: E0 → SP1 (±14 cm bin + STFT 4 s), phát lại 11 bản ghi", protocol="HR so với H10 (bpm)",
                 selection="viết trước khi chấm", hr=3.11, base_hr=6.24, src="spbench FINDINGS (vòng 9-11)"),
            dict(area="xử lý tín hiệu", what="HR bench: SP1 → SP4 (63 beam) → SP5 (+|s″|)", protocol="HR so với H10 (bpm)",
                 selection="viết trước khi chấm", hr=1.77, base_hr=3.04, src="spbench FINDINGS (vòng 14, 21)",
                 note="select: E0 3,04 → SP1 2,11 → SP4 2,01 → SP5 1,77"),
            dict(area="xử lý tín hiệu", what="HR từ đường bao 18-35 Hz (dải SCG) so với SP5, cấp buổi",
                 protocol="HR so với H10 (bpm)", selection="viết trước khi chấm",
                 hr=float((H.hr_bpm - H.h10).abs().median()), base_hr=float((H.hr_sp5 - H.h10).abs().median()),
                 src="(22) run_cardiac_timing.py", note=f"trung vị |sai số| trên {len(H)} buổi có H10")]
    o, f = Path("results/bpfeat/25_cardiac_timing"), Path("results/bpfeat/25_cardiac_timing_refined")
    if (f / "windows.csv").exists():                                       # (35) per-beat refined marks
        A, B = pd.read_csv(o / "windows.csv"), pd.read_csv(f / "windows.csv")
        for k, what in (("jit_ao_ms", "Mốc AO lệch so với đỉnh R của H10"), ("ibi_mae_ms", "Sai số khoảng nhịp so với H10")):
            rows.append(dict(area="xử lý tín hiệu", what=f"{what}: tinh chỉnh từng nhịp theo mẫu đường bao",
                             protocol="mốc nhịp so với H10 (ms)", selection="viết trước khi chấm", unit="ms",
                             hr=float(B[k].median()), base_hr=float(A[k].median()), src="(35) run_beat_refine.py",
                             note="trung vị theo cửa sổ 30 s; Windkessel DBP không đổi (6,43 / 6,16)"))
    c = Path("results/bpfeat/43_beat_config/windows.csv")
    if c.exists():                                                         # (39) which chest signals make the marks
        Cc = pd.read_csv(c).groupby("config").jit_ms.median()
        best = Cc.drop("base").idxmin()
        rows.append(dict(area="xử lý tín hiệu", what=f"Chọn tín hiệu làm mốc nhịp: tốt nhất trong top5 / top60 / ±6 bin ({best})",
                         protocol="mốc nhịp so với H10 (ms)", selection="viết trước khi chấm", unit="ms", hr=float(Cc[best]),
                         base_hr=float(Cc["base"]), src="(39) run_beat_config.py",
                         note="mốc AO lệch so với R; mặc định 20 tín hiệu, ±3 bin vẫn tốt nhất"))
    dr = Path("results/bpfeat/40_beat_refine/datarec.csv")
    if dr.exists():                                                        # (43) out of sample: Data Recorder 15/10
        Q = pd.read_csv(dr).groupby("method").jit_ms.median()
        rows.append(dict(area="xử lý tín hiệu", what="Tinh chỉnh từng nhịp, kiểm tra ngoài mẫu trên 6 bản ghi Data Recorder",
                         protocol="mốc nhịp so với H10 (ms)", selection="viết trước khi chấm", unit="ms", hr=float(Q["env"]),
                         base_hr=float(Q["raw"]), src="(43) run_beat_refine_datarec.py",
                         note="bản ghi độc lập, không dùng để chọn cách tinh chỉnh"))
    cd = Path("results/bpfeat/25_cardiac_timing/datarec.csv")
    if cd.exists():                                                        # (44) SCG-band HR out of sample
        Q = pd.read_csv(cd).assign(err=lambda d: (d.hr_radar - d.hr_h10).abs()).groupby("marks").err.median()
        rows.append(dict(area="xử lý tín hiệu", what="HR dải SCG, ngoài mẫu (6 bản ghi Data Recorder): mốc gốc → mốc tinh chỉnh",
                         protocol="HR so với H10 (bpm)", selection="viết trước khi chấm", unit="bpm", hr=float(Q["refined"]),
                         base_hr=float(Q["raw"]), src="(44) run_cardiac_timing_datarec.py",
                         note="trung vị |HR buổi − H10|; cửa sổ đạt 14 → 16,5 / 19"))
    tb = Path("results/bpfeat/45_td_breath/sessions.csv")
    if tb.exists():                                                        # (41) Td on expiration beats only
        S = pd.read_csv(tb)
        dif = lambda k: float((S[k + "_h1"] - S[k + "_h2"]).abs().median())
        rows.append(dict(area="xử lý tín hiệu", what="Td chỉ trên các nhịp thì thở ra (bỏ dao động do hô hấp)",
                         protocol="độ ổn định Td giữa hai nửa buổi (ms)", selection="viết trước khi chấm", unit="ms",
                         hr=dif("td_exp"), base_hr=dif("td_all"), src="(41) run_td_breath.py",
                         note="chênh trung vị giữa hai nửa; không đạt quy tắc nên không chạy BP"))
    g = Path("results/bpfeat/42_ibi_bruser/windows.csv")
    if g.exists():                                                         # (38) Brueser 2013 interval estimator
        G = pd.read_csv(g)
        rows.append(dict(area="xử lý tín hiệu", what="Khoảng nhịp kiểu Brüser 2013 (corr × AMDF × MAP) thay cho mốc đã tinh chỉnh",
                         protocol="mốc nhịp so với H10 (ms)", selection="viết trước khi chấm", unit="ms",
                         hr=float(G.bruser_ms.median()), base_hr=float(G.marks_ms.median()), src="(38) run_ibi_bruser.py",
                         note=f"phủ {int(G.n_bruser.sum())} so với {int(G.n_marks.sum())} khoảng H10; thắng ở Jeff, YingLi, ChengChun, SamChen"))
        if "hybrid_ms" in G:
            rows.append(dict(area="xử lý tín hiệu", what="Lai: cặp mốc quanh thời điểm nếu hợp lý, không thì Brüser",
                             protocol="mốc nhịp so với H10 (ms)", selection="viết trước khi chấm", unit="ms",
                             hr=float(G.hybrid_ms.median()), base_hr=float(G.marks_fair_ms.median()), src="(38) run_ibi_bruser.py",
                             note=f"phủ {int(G.n_bruser.sum())} so với {int(G.n_marks_fair.sum())} khoảng H10 (+{G.n_bruser.sum() / G.n_marks_fair.sum() - 1:.0%})"))
    return rows


def calibration(base: dict) -> list:
    K = pd.read_csv(R / "dashboard/calibrated.csv").groupby("target")[["carry_forward", "minus_drop"]].mean()
    extra = []
    w = R / "44_windkessel_within/within.csv"
    if w.exists():                                                         # (40) Windkessel inside one session
        V = pd.read_csv(w)
        extra.append(dict(area="hiệu chuẩn", what="Một lần cuff + Windkessel: DBP lần 2 = tỉ lệ lần 1 × exp(−ΔTd/τ) × SBP dự đoán",
                          protocol=f"1 lần cuff / người ({len(V)} buổi, Td đã tinh chỉnh)", selection="viết trước khi chấm",
                          dbp=V.dbp_windkessel.mean(), base_dbp=V.dbp_drop.mean(), src="(40) run_windkessel_within.py",
                          note="mốc: lần 1 − mức giảm trung vị; ΔTd so với Δ(DBP/SBP) ρ −0,52 (p 0,07)"))
    return extra + [dict(area="hiệu chuẩn", what="Một lần đo cuff: lần 2 = lần 1 − mức giảm học từ người khác", protocol="1 lần cuff / người",
                 selection="viết trước khi chấm", sbp=K.loc["sbp", "minus_drop"], dbp=K.loc["dbp", "minus_drop"],
                 base_sbp=base["sbp"], base_dbp=base["dbp"], src="(19)-(20) run_one_point.py",
                 note=f"không hiệu chuẩn (trung vị LOSO {N_SUBJ}) làm mốc; giữ nguyên lần 1: {K.loc['sbp', 'carry_forward']:.1f} / {K.loc['dbp', 'carry_forward']:.1f}")]


def label_noise() -> list:
    """(LABEL_NOISE.md, run_label_noise.py) SamChen's labels edited (sensitivity: never an official gain) and rule-based
    label fixes (label_qc.py, LQC-1) on LOSO 14. The numbers are always MAE against the ORIGINAL Omron readings; the
    baseline of each row is the same model on the original labels."""
    d = R / "label_noise"
    if not (d / "fixes.csv").exists():
        return []
    S, F = pd.read_csv(d / "sensitivity.csv"), pd.read_csv(d / "fixes.csv")
    P = f"LOSO {N_SUBJ} người"
    o = S[S.variant == "original"].set_index(["model", "target"])
    rows = []
    name = {"mean": "hai lần đo = trung bình của chúng", "reading2": "chỉ giữ lần 2 (143/105)",
            "minus5": "SBP và DBP − 5", "plus5": "SBP và DBP + 5"}
    for v, g in S[S.variant != "original"].groupby("variant", sort=False):
        g = g.set_index(["model", "target"])
        w, m = ("W-map-hr", "sbp"), ("W-map-hr", "dbp")
        rows.append(dict(area="nhãn (độ nhạy)", what=f"Sửa nhãn SamChen: {name[v]}; W-map-hr (DBP) + PP (SBP)", protocol=P,
                         selection="nhãn đã sửa", edited=True, sbp=g.loc[w, "mae14_orig"], dbp=g.loc[m, "mae14_orig"],
                         sbp_ns=g.loc[w, "mae13_orig"], dbp_ns=g.loc[m, "mae13_orig"], base_sbp=o.loc[w, "mae14_orig"],
                         base_dbp=o.loc[m, "mae14_orig"], base_sbp_ns=o.loc[w, "mae13_orig"], base_dbp_ns=o.loc[m, "mae13_orig"],
                         src="LABEL_NOISE.md run_label_noise.py",
                         note=f"số chính = chấm trên nhãn gốc; chấm trên nhãn sửa {g.loc[w, 'mae14_edited']:.2f} / "
                              f"{g.loc[m, 'mae14_edited']:.2f} (trung vị {g.loc[('median', 'sbp'), 'mae14_edited']:.2f} / "
                              f"{g.loc[('median', 'dbp'), 'mae14_edited']:.2f}), phần đổi là sai số của chính SamChen (vòng tròn); "
                              f"{N_SUBJ - 1} người kia đổi {g.loc[w, 'd13_vs_original']:+.2f} / {g.loc[m, 'd13_vs_original']:+.2f}"))
    fx = {"qc_weighted": "Nhãn huấn luyện có trọng số QC (label_qc LQC-1)",
          "qc_clean": "Nhãn huấn luyện chỉ từ các lần đo không bị cờ (LQC-1)",
          "drop_first": "Nhãn huấn luyện bỏ lần đo đầu của mỗi buổi (ESH lấy trung bình 2 lần sau)",
          "drop_ood": "Bỏ người có nhãn ≥ 140/90 (ngoài phân bố) khỏi huấn luyện",
          "huber": "Mất mát Huber thay cho trung vị khi khớp mọi hằng số"}
    raw = F[F.fix == "none"].set_index(["model", "target"])
    for f, what in fx.items():
        g = F[F.fix == f].set_index(["model", "target"])
        for (ms, md), label, ref in (((("median", "sbp"), ("median", "dbp")), "trung vị", "L01"),
                                     ((("W-map-hr", "sbp"), ("W-map-hr", "dbp")), "W-map-hr (DBP) + PP (SBP)", "L37 / L34")):
            note = f"chấm trên nhãn Omron gốc; mốc = cùng mô hình với nhãn gốc ({ref}); SamChen {g.loc[ms, 'samchen']:.1f} / {g.loc[md, 'samchen']:.1f}"
            if ms[0] == "median":
                note += (f"; hr-pop {g.loc[('hr-pop', 'sbp'), 'mae14']:.2f} / {g.loc[('hr-pop', 'dbp'), 'mae14']:.2f} "
                         f"(gốc {raw.loc[('hr-pop', 'sbp'), 'mae14']:.2f} / {raw.loc[('hr-pop', 'dbp'), 'mae14']:.2f}), "
                         f"W-map DBP {g.loc[('W-map', 'dbp'), 'mae14']:.2f} (gốc {raw.loc[('W-map', 'dbp'), 'mae14']:.2f})")
            rows.append(dict(area="nhãn (QC)", what=f"{what}; {label}", protocol=P, selection="viết trước khi chấm",
                             sbp=g.loc[ms, "mae14"], dbp=g.loc[md, "mae14"], sbp_ns=g.loc[ms, "mae13"], dbp_ns=g.loc[md, "mae13"],
                             base_sbp=raw.loc[ms, "mae14"], base_dbp=raw.loc[md, "mae14"], base_sbp_ns=raw.loc[ms, "mae13"],
                             base_dbp_ns=raw.loc[md, "mae13"], src="LABEL_NOISE.md run_label_noise.py", note=note))
    return rows


def bpdl(base: dict) -> list:
    """(results/bpdl/PLAN.md, 08/11) physics variant tau = c x RR, Td noise handling chosen by split-half reliability
    without BP, and the DNN / semi-supervised / pseudo-label families on the beat dataset (labelled + unlabelled)."""
    d, P, rows = Path("results/bpdl"), f"LOSO {N_SUBJ} người", []
    one = lambda **k: rows.append(dict(protocol=P, added="11-08", base_sbp=base["sbp"], base_dbp=base["dbp"],
                                       base_sbp_ns=base["sbp_ns"], base_dbp_ns=base["dbp_ns"]) | k)
    if (d / "tau_rr.csv").exists():
        T = pd.read_csv(d / "tau_rr.csv").set_index(["model", "target"])
        for m, sel, what in (("W-map-hr crr", "viết trước khi chấm", "Windkessel τ = c·RR (Bikia 2024), MAP theo HR × WHO (SP5)"),
                             ("W-map crr", "chọn sau khi chấm", "Windkessel W-map τ = c·RR (Bikia 2024)")):
            for t, col, tail in (("dbp", "dbp", ", DBP"), ("sbp", "sbp_pp", "; SBP = DBP này + PP trung vị")):
                x = T.loc[(m, col)]
                one(area="mô hình sinh lý", what=what + tail, selection=sel, **{t: x.mae, f"{t}_ns": x.mae_wo_samchen},
                    p=x.p, src="bpdl run_tau_rr.py",
                    note=f"p hoán vị {x.p:.3f}; τ hằng tốt hơn (L34 DBP 6.32, L37 SBP 7.05)")
    if (d / "noise/bp_perm.csv").exists():
        Rl = pd.read_csv(d / "noise/reliability.csv").set_index("variant")
        rel = "; ".join(f"{k} {v.half_diff_med_ms:.1f} ms (ICC {v.icc31:.2f})" for k, v in Rl.iterrows())
        Bp = pd.read_csv(d / "noise/bp.csv").set_index("arm")
        for r in pd.read_csv(d / "noise/bp_perm.csv").itertuples():
            b = Bp.loc[r.arm]
            for t, tail in (("dbp", "DBP"), ("sbp", "SBP = DBP + PP trung vị")):
                one(area="xử lý nhiễu", what=f"{r.arm}, {tail} (N0 = chuỗi DSP dựng lại trên bộ nhịp mới; N1 = chỉ nhịp có "
                                             f"tương quan ≥ 0,5 với mẫu; chọn bằng độ ổn định nửa buổi, không dùng BP)",
                    selection="viết trước khi chấm", **{t: getattr(r, t), f"{t}_ns": b[f"{t}_wo_samchen"]},
                    p=getattr(r, f"p_{t}"), src="bpdl run_noise.py",
                    note=f"p hoán vị {getattr(r, f'p_{t}'):.3f}; chênh Td giữa hai nửa buổi (trung vị, 23 buổi): {rel}; "
                         f"vẫn kém Td cũ (L34 6.32 / L37 7.05)")
    if (d / "n4.csv").exists():
        N4 = pd.read_csv(d / "n4.csv").set_index("chain")
        rel = (f"chênh LVET hai nửa buổi {N4.loc['original', 'half_diff_med_ms']:.1f} → "
               f"{N4.loc['sqi', 'half_diff_med_ms']:.1f} ms")
        what = "N4: chuỗi 200 Hz của L34 + chỉ nhịp có tương quan ≥ 0,5 với mẫu (SQI nhịp)"
        if "dbp" in N4:
            x = N4.loc["sqi"]
            for t, tail in (("dbp", ", DBP (W-map-hr)"), ("sbp", ", SBP (W-map-hr + PP trung vị)")):
                one(area="xử lý nhiễu", what=what + tail, selection="viết trước khi chấm", **{t: x[t], f"{t}_ns": x[f"{t}_wo_samchen"]},
                    p=x[f"p_{t}"], src="bpdl run_n4.py", note=f"p hoán vị {x[f'p_{t}']:.3f}; {rel} (chấp nhận không dùng BP)")
        else:
            one(area="xử lý nhiễu", what=what, selection="viết trước khi chấm", src="bpdl run_n4.py",
                note=f"không chấp nhận theo tiêu chí không dùng BP ({rel}), BP không chấm")
    if (d / "e2.csv").exists():
        x = pd.read_csv(d / "e2.csv").iloc[0]
        one(area="tổ hợp", what="SBP = trung bình hr-pop (L29) và W-map-hr + PP trung vị (L37)", selection="viết trước khi chấm",
            sbp=x.sbp, sbp_ns=x.sbp_wo_samchen, p=x.p_sbp, src="bpdl run_e2.py",
            note=f"p hoán vị {x.p_sbp:.3f}; L29 {x.sbp_l29:.2f}, L37 {x.sbp_l37:.2f}: hơn L29 chỉ {x.sbp_l29 - x.sbp:.2f}")
    if (d / "dl/summary.csv").exists():
        name = {"REF": ("mô hình sinh lý", "W-map-hr trên Td / HR của bộ nhịp mới (tham chiếu cho D3, D4, D6)"),
                "D0": ("deep learning", "CNN 1-D trên nhịp trung bình cửa sổ (đường bao 18-35 / 7-35 Hz) + RR, có giám sát"),
                "D1": ("bán giám sát", "D0 + phạt phương sai dự đoán trong mỗi buổi không nhãn (nhất quán buổi)"),
                "D2": ("bán giám sát", "D0 + mean teacher (EMA, tăng cường, nhất quán trên cửa sổ không nhãn)"),
                "D3": ("pseudo-label", "Noisy Student: thầy W-map-hr gán nhãn giả cho buổi không nhãn, trò CNN"),
                "D4": ("deep learning", "W-map-hr + CNN học phần dư (× 0,5)"),
                "D5": ("tự giám sát", "Bộ mã hoá tiền huấn luyện (che 30 % rồi tái tạo + RR) trên mọi cửa sổ; ridge trên embedding"),
                "D6": ("tự giám sát", "CNN đoán Td / LVET của DSP (nhãn giả sinh lý, không BP); W-map-hr trên Td của mạng"),
                "D7": ("deep learning", "D0 + C-Mixup (trộn cặp cửa sổ gần nhãn)"),
                "D8": ("bán giám sát", "D0 + đầu phụ đoán Td / LVET / RR của DSP trên mọi cửa sổ (đa nhiệm)"),
                "D9": ("bán giám sát", "D0 + ràng buộc vật lý kiểu PINN: DBP/SBP của mạng ≈ exp(−Td/τ) trên mọi cửa sổ"),
                "D10": ("deep learning", "D0 + AdaBN (BatchNorm thích nghi theo radar của người kiểm tra)"),
                "E1": ("tổ hợp", "Trung bình W-map-hr (L34 / L37) và CNN D0"),
                "D11": ("deep learning", "CNN chỉ đoán áp lực mạch PP; SBP = DBP W-map-hr (L34) + PP của CNN"),
                "D12": ("deep learning", "D0 + kênh sóng dịch chuyển 0,7-12 Hz (mạch ở ngực) làm đầu vào thứ 3")}
        pm = pd.read_csv(d / "dl/perm_summary.csv").set_index("arm") if (d / "dl/perm_summary.csv").exists() else None
        for r in pd.read_csv(d / "dl/summary.csv").itertuples():
            a, w = name[r.arm]
            note = (f"thắng trung vị {r.wins_sbp}/{r.wins_dbp} người; " +
                    ("5 seed, trung vị cửa sổ" if r.arm != "REF" else "SBP của W-map-hr (không + PP)"))
            p = np.nan
            if pm is not None and r.arm in pm.index:                       # SBP of every arm is not lower than the
                x = pm.loc[r.arm]                                          # baseline, so the row's p is the DBP one
                assert r.sbp >= r.base_sbp - 0.05
                p = x.p_dbp
                note += f"; p hoán vị DBP {x.p_dbp:.3f} ({int(x.n_perm)} lần)"
            if r.arm == "D11":                                             # its DBP is L34's: only SBP is new
                one(area=a, what=w, selection="viết trước khi chấm", sbp=r.sbp, sbp_ns=r.sbp_wo_samchen, p=p,
                    src="bpdl run_dl.py D11", note=f"thắng trung vị {r.wins_sbp} người; 5 seed; so với L37 (PP trung vị) 7.05")
                continue
            one(area=a, what=w, selection="viết trước khi chấm", sbp=r.sbp, dbp=r.dbp, sbp_ns=r.sbp_wo_samchen,
                dbp_ns=r.dbp_wo_samchen, p=p, src=f"bpdl run_dl.py {r.arm}", note=note)
    return rows


def erlangen(base: dict) -> list:
    """(results/bpdl/ERLANGEN_PLAN.md, 09/11) the public Erlangen set (Schellenberger 2020: 24-GHz CW radar, supine,
    TFM beat-to-beat BP): Windkessel and CNN on its 26 people with tfm_param (own median baseline), tau and a pretrained
    CNN carried over to our people."""
    d, P, rows = Path("results/bpdl/erlangen"), f"LOSO {N_SUBJ} người", []
    one = lambda **k: rows.append(dict(protocol=P, added="11-09", base_sbp=base["sbp"], base_dbp=base["dbp"],
                                       base_sbp_ns=base["sbp_ns"], base_dbp_ns=base["dbp_ns"], selection="viết trước khi chấm") | k)
    ext = lambda **k: rows.append(dict(protocol="Erlangen 26 người (bộ ngoài, nằm, HA CNAP)", added="11-09",
                                       selection="viết trước khi chấm") | k)
    if not (d / "e1.csv").exists():
        return rows
    E1 = pd.read_csv(d / "e1.csv").set_index("arm")
    b = E1.loc["E1-B median"]
    for arm, area, what in (("E1-W W-map-hr radar", "mô hình sinh lý", "W-map-hr trên Td / HR radar 24 GHz (chuỗi AO/AC của mình)"),
                            ("E1-H HR only", "mô hình sinh lý", "chỉ HR (MAP theo HR, tỷ số DBP/SBP trung vị)"),
                            ("E1-R W-map-hr reference timing", "mô hình sinh lý", "W-map-hr trên Td / HR tham chiếu (RRI − LVET từ ICG)"),
                            ("E1-T W-map-hr radar, tau ours", "mô hình sinh lý", "W-map-hr radar, τ lấy từ 15 người của mình")):
        x = E1.loc[arm]
        ext(area=area, what=what, base_sbp=b.sbp, base_dbp=b.dbp, sbp=x.sbp, dbp=x.dbp, p=x.p_dbp, src="bpdl run_erlangen.py E1",
            note=f"p hoán vị SBP {x.p_sbp:.3f} / DBP {x.p_dbp:.3f}; HA giữa người hẹp (SBP SD 11, DBP SD 7)")
    E3 = pd.read_csv(d / "e3.csv")
    for x in E3[E3.arm.str.startswith("E3")].itertuples():
        src = "Td radar Erlangen" if "radar" in x.arm else "Td tham chiếu ICG Erlangen"
        one(area="mô hình sinh lý", what=f"W-map-hr (L34) với τ cố định từ bộ ngoài Erlangen ({src}), DBP", dbp=x.dbp,
            dbp_ns=x.dbp_wo_samchen, p=x.p_dbp, src="bpdl run_erlangen.py E3",
            note=f"τ {x.tau:.0f} ms (người của mình: {E1.loc['E1-T W-map-hr radar, tau ours', 'tau']:.0f}); p hoán vị {x.p_dbp:.3f}; kém L34 6.32: τ không khớp trên người "
                 f"của mình vẫn thắng trung vị")
    if (d / "e4.csv").exists():
        for x in pd.read_csv(d / "e4.csv").itertuples():
            if x.arm.startswith("E4a"):                                    # finished last: its row goes last (stable ids)
                continue
            else:
                w = ("tinh chỉnh toàn mạng trên 14 người (lr 3e-4, 40 epoch)" if x.arm.endswith("T1") else
                     "đóng băng bộ mã hoá, chỉ học đầu MLP")
                what = f"CNN D0 tiền huấn luyện trên Erlangen (26 người), {w}"
                note = f"thắng trung vị {x.wins_sbp}/{x.wins_dbp} người; 5 seed; D0 không tiền huấn luyện 8.01 / 6.90"
                if pd.notna(getattr(x, "p_sbp", np.nan)):                  # permuted: one row per target, its own p
                    for t, tail in (("sbp", ", SBP"), ("dbp", ", DBP")):
                        p = getattr(x, f"p_{t}")
                        one(area="học chuyển giao", what=what + tail, **{t: getattr(x, t), f"{t}_ns": getattr(x, f"{t}_wo_samchen")},
                            p=p, src=f"bpdl run_erlangen_dl.py {x.arm}",
                            note=note + f"; p hoán vị {p:.2f} ({int(x.n_perm)} lần); trung bình người huấn luyện (không mô hình) "
                                        f"SBP 8.64")
                    continue
                one(area="học chuyển giao", what=what, sbp=x.sbp, dbp=x.dbp, sbp_ns=x.sbp_wo_samchen, dbp_ns=x.dbp_wo_samchen,
                    src=f"bpdl run_erlangen_dl.py {x.arm}", note=note)
    if (d / "e6b.csv").exists():
        x = pd.read_csv(d / "e6b.csv").iloc[0]
        a = pd.read_csv(d / "e6a.csv").set_index("what")
        rel = (f"LVET mạng vs ICG trên người giữ lại r {a.iloc[0].r:.2f} (DSP {a.iloc[1].r:.2f}); "
               f"trên radar của mình r với LVET DSP {x.lvet_net_vs_dsp_r:.2f}")
        for t, tail in (("dbp", ", DBP"), ("sbp", "; SBP = DBP này + PP trung vị")):
            one(area="học chuyển giao", what="CNN học LVET từ ICG của Erlangen (không HA), đo LVET trên radar của mình → Td → "
                                            "W-map-hr" + tail, **{t: x[t], f"{t}_ns": x[f"{t}_wo_samchen"]}, p=x[f"p_{t}"],
                src="bpdl run_e6.py", note=f"p hoán vị {x[f'p_{t}']:.3f}; {rel}; so với REF bộ nhịp 6.52, L34 6.32")
    if (d / "e7.csv").exists():
        x = pd.read_csv(d / "e7.csv").iloc[0]
        one(area="tổ hợp", what="DBP = trung bình W-map-hr L34 (Td DSP) và E6b (Td từ mạng học LVET ICG)", dbp=x.dbp,
            dbp_ns=x.dbp_wo_samchen, p=x.p_dbp, src="bpdl run_e7.py",
            note=f"p hoán vị {x.p_dbp:.3f}; L34 {x.dbp_l34:.2f}, E6b {x.dbp_e6b:.2f}; hơn L34 ở {int(x.wins_vs_l34)}/15 người, "
                 f"hai dự đoán tương quan {x.r_pred_l34_e6b:.2f}: coi như ngang L34")
    if (d / "e5.csv").exists():
        x = pd.read_csv(d / "e5.csv").iloc[0]
        one(area="tổ hợp", what="SBP = trung bình E2 ((L29 + L37) / 2) và CNN tiền huấn luyện Erlangen (E4b-T1)", sbp=x.sbp,
            sbp_ns=x.sbp_wo_samchen, p=x.p_sbp, src="bpdl run_e5.py",
            note=f"p hoán vị {x.p_sbp:.2f} ({int(x.n_perm)} lần, nhãn xáo trộn cả CNN); E2 {x.sbp_e2:.2f}, T1 {x.sbp_t1:.2f}; "
                 f"tốt hơn E2 ở {int(x.wins_vs_e2)} người")
    if (d / "e6c.csv").exists():                                           # round 3 (ERLANGEN_PLAN 2f, 10/11)
        x = pd.read_csv(d / "e6c.csv").iloc[0]
        for t, tail in (("dbp", ", DBP"), ("sbp", "; SBP = DBP này + PP trung vị")):
            one(area="học chuyển giao", what="E6 + AdaBN (BatchNorm của mạng LVET tính lại trên radar của mình, không HA)" + tail,
                **{t: x[t], f"{t}_ns": x[f"{t}_wo_samchen"]}, p=x[f"p_{t}"], added="11-10", src="bpdl run_e8.py E6c",
                note=f"p hoán vị {x[f'p_{t}']:.3f}; LVET dời {x.shift_ms:.1f} ms, r {x.r_lvet_vs_e6b:.2f} với E6b: như E6b")
    if (d / "e8b.csv").exists():
        x = pd.read_csv(d / "e8b.csv").iloc[0]
        a = pd.read_csv(d / "e8a.csv").iloc[0]
        one(area="học chuyển giao", what="CNN học thể tích nhát bóp (SV ICG Erlangen, không HA); PP = k·SV_net, SBP = DBP L34 + PP",
            sbp=x.sbp, sbp_ns=x.sbp_wo_samchen, p=x.p_sbp, added="11-10", src="bpdl run_e8.py E8b",
            note=f"p hoán vị {x.p_sbp:.3f}; SV mạng vs ICG trên người giữ lại r {a.r:.2f} (giữa người {a.r_between:.2f}); "
                 f"r(SV_net, PP) trên 15 người {x.r_svnet_pp:.2f}; so với L37 7.05, E5 6.77")
    if (d / "e4.csv").exists():
        for x in pd.read_csv(d / "e4.csv").itertuples():
            if x.arm.startswith("E4a"):
                ext(area="deep learning", what="CNN D0 (nhịp trung bình + RR) LOSO trên Erlangen, nhãn HA từng cửa sổ, mọi kịch bản",
                    base_sbp=x.base_sbp, base_dbp=x.base_dbp, sbp=x.sbp, dbp=x.dbp, src="bpdl run_erlangen_dl.py E4a",
                    note=f"thắng trung vị {x.wins_sbp}/{x.wins_dbp} người; 5 seed")
    return rows


def verdict(r: pd.Series, t: str) -> str:
    v, b = r.get(t), r.get(f"base_{t}")
    if pd.isna(v) or pd.isna(b) or r.selection == "mốc":
        return ""
    if v >= b - 0.05:
        return "không giảm"
    if r.get("edited") is True:                                            # labels edited: never an official gain
        return "nhãn sửa, không tính"
    sure = r.selection in HONEST and (r.protocol.startswith("mù") or (pd.notna(r.get("p")) and r.p < 0.05) or
                                       r.area in ("hiệu chuẩn", "xử lý tín hiệu"))
    return "giảm MAE" if sure else "giảm, chưa chắc"


def main():
    base, rows = loso14()
    for r in rows:
        r.setdefault("base_sbp", base["sbp"]), r.setdefault("base_dbp", base["dbp"])
        r.setdefault("base_sbp_ns", base["sbp_ns"]), r.setdefault("base_dbp_ns", base["dbp_ns"])
    b13 = loso13()
    for r in b13:
        for k in ("sbp", "dbp", "sbp_ns", "dbp_ns"):
            r.setdefault(f"base_{k}", b13[0][k])
    tail = sorted(blind(new=True) + bpdl(base) + erlangen(base), key=lambda r: r["added"])     # from 06/11 on: in the order they were
    T = pd.DataFrame(rows + b13 + blind() + history() + calibration(base) + signal() + label_noise() + tail)  # added
    T.insert(0, "id", [f"L{i + 1:02d}" for i in range(len(T))])
    for t in ("sbp", "dbp", "hr"):
        T[f"d_{t}"] = T[t] - T[f"base_{t}"]
    T["verdict_sbp"] = [verdict(r, "sbp") for _, r in T.iterrows()]
    T["verdict_dbp"] = [verdict(r, "dbp") for _, r in T.iterrows()]
    T["verdict_hr"] = [verdict(r, "hr") for _, r in T.iterrows()]
    cols = ["id", "area", "what", "protocol", "selection", "base_sbp", "sbp", "d_sbp", "verdict_sbp", "base_dbp", "dbp",
            "d_dbp", "verdict_dbp", "base_sbp_ns", "sbp_ns", "base_dbp_ns", "dbp_ns", "base_hr", "hr", "d_hr", "verdict_hr",
            "p", "unit", "note", "src"]
    T = T[[c for c in cols if c in T]]
    T.round(2).to_csv(R / "IMPROVEMENT_LOG.csv", index=False)
    md = ["# Nhật ký cải thiện MAE", "",
          f"**Mốc chính:** trung vị BP của những người huấn luyện, bỏ một người (LOSO) trên mọi người có Omron thật "
          f"(hiện {N_SUBJ}). Mỗi người tính MAE trên các lần đo của họ, các người có trọng số bằng nhau: **SBP {base['sbp']:.2f} / "
          f"DBP {base['dbp']:.2f}** (bỏ SamChen {base['sbp_ns']:.2f} / {base['dbp_ns']:.2f}).", "",
          "Mỗi dòng được so với mốc của **cùng giao thức** (cùng người, cùng cách chia). Đánh giá:",
          "- **giảm MAE**: thấp hơn mốc, cách chọn trung thực (viết trước khi chấm / chốt trước mù / lồng nhau), "
          "và mù hoặc p hoán vị < 0,05 (lồng nhau mà không có p thì chưa đủ);",
          "- **giảm, chưa chắc**: thấp hơn mốc nhưng chọn sau khi chấm hoặc chưa có ý nghĩa;",
          "- **không giảm**: không thấp hơn mốc.",
          "- Dòng **nhãn (độ nhạy)** sửa nhãn của SamChen: số trong bảng vẫn chấm trên nhãn Omron gốc, và không bao giờ "
          "được tính là giảm MAE. Dòng **nhãn (QC)** so với cùng mô hình trên nhãn gốc (xem LABEL_NOISE.md).", "",
          "Tạo lại bằng `python results/bpfeat/run_improvement_log.py` sau mỗi thí nghiệm (thêm dòng mới trong script).", "",
          "| id | nhóm | thử gì | giao thức | cách chọn | SBP (mốc → mới) | DBP (mốc → mới) | đánh giá SBP / DBP | ghi chú | nguồn |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda a, b: "–" if pd.isna(b) else f"{a:.2f} → {b:.2f}" if pd.notna(a) else f"{b:.2f}"
    for _, r in T.iterrows():
        if r.area == "xử lý tín hiệu":
            u = r.get("unit") if isinstance(r.get("unit"), str) else "bpm"
            s, d, v = f"{r.base_hr:.2f} → {r.hr:.2f} {u}", "", r.verdict_hr
        else:
            s, d, v = f(r.base_sbp, r.sbp), f(r.base_dbp, r.dbp), f"{r.verdict_sbp or '–'} / {r.verdict_dbp or '–'}"
        note = "" if pd.isna(r.get("note")) else str(r.note)
        md.append(f"| {r.id} | {r.area} | {r.what} | {r.protocol} | {r.selection} | {s} | {d} | {v} | {note} | {r.src} |")
    (R / "IMPROVEMENT_LOG.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(T[["id", "area", "what", "protocol", "selection", "base_sbp", "sbp", "verdict_sbp", "base_dbp", "dbp",
             "verdict_dbp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
