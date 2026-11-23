"""Tables A1-A6 of results/frame_rate/all.json (made by scripts/frame_rate_analysis.py) -> results/frame_rate/FR_phan_tich.md

Numbers only: every cell is the median (min-max) over the recordings of one configuration, n beside it. Short remarks at the end.
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics as st

OUT = Path(__file__).resolve().parents[1] / "results" / "frame_rate"
data = json.loads((OUT / "all.json").read_text(encoding="utf-8"))
A1, recs = data["A1"], data["recordings"]
P = data["params"]
BANDS = P["bands_hz"]
BAND_NAMES = [f"{lo:g}–{hi:g}".replace(".", ",") for lo, hi in BANDS]
USER_JUMPS = ("20261009_161133", "20261009_161357", "20261009_161934", "20261010_161318", "20261010_164125")


def f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}".replace(".", ",") if False else ("–" if x is None else f"{x:.{d}f}")


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def cell(xs, d=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return f"{f(st.median(xs), d)} ({f(min(xs), d)}–{f(max(xs), d)})"


def cell_p90(xs, d=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    xs = sorted(xs)
    p90 = xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]
    return f"{f(st.median(xs), d)} (p90 {f(p90, d)})"


def groups():
    order = []
    for r in recs:
        for v in r["variants"]:
            key = (r["group"], v)
            if key not in order:
                order.append(key)
    grid = sorted([k for k in order if not k[0].startswith("HPF")], key=lambda k: (int(k[0].split("TX")[0]), int(k[0].split("×")[1]), k[1] != "all"))
    hpf = sorted([k for k in order if k[0].startswith("HPF")], key=lambda k: (k[0], k[1] != "all"))
    return grid + hpf


G = groups()
label = lambda g: g[0] + (" (TX1 riêng)" if g[1] == "tx1" else "")


def rows_of(g):
    return [r["variants"][g[1]] for r in recs if r["group"] == g[0] and g[1] in r["variants"]]


def n_of(g):
    return len(rows_of(g))


L = ["# 200 khung/s có đủ không: số liệu trên dữ liệu đã có (phần A)", "",
     "Ngày 2026-10-12. Chỉ số liệu, không kết luận. Ba con số tách bạch: **200 fps** = tốc độ slow-time của mỗi TX; **125 Hz** = tốc độ đầu vào của mô hình WaveBP; "
     "**62,5 Hz** = tần số Nyquist của 125 Hz.", "",
     f"Dữ liệu: {len(recs)} bản thu trong `recordings/datarec`, 200 fps, 60 s (lưới TX × loop và HPF A/B/C; HPF-A cùng profile với `base_line`). "
     "Script: `scripts/frame_rate_analysis.py` (số từng bản trong `results/frame_rate/all.json`), `scripts/frame_rate_report.py` (bảng). "
     "Mỗi ô là trung vị (nhỏ nhất–lớn nhất) của các bản cùng cấu hình; n ở cột đầu. Hàng \"TX1 riêng\" dùng 4 kênh của TX1 với một bộ trọng số cố định cho cả bản; "
     "hàng còn lại dùng mọi kênh với một bộ trọng số cố định cho cả bản (như `tx_grid_analysis`).", "",
     f"Đoạn sạch: bỏ khung mất gói và ±{P['lost_pad_s']:g} s quanh chúng; bỏ ±{P['jump_pad_s']:g} s quanh mỗi bước nhảy, "
     f"bước nhảy = chênh dịch chuyển giữa hai khung liền nhau lớn hơn {P['jump_um']:g} µm (cỡ 20 lần mức chuyển động thở lớn nhất mỗi khung).", ""]

# ---------------------------------------------------------------- 0 dropped seconds
L += ["## 0. Giây bị bỏ và bước nhảy pha", "",
      "| Cấu hình | n | Bản có bước nhảy | Số bước nhảy mỗi bản (nhỏ nhất–lớn nhất) | Giây mất gói (kể cả viền) | Giây chỉ vì bước nhảy | Tổng giây bỏ | Giây sạch còn lại |",
      "|---|---|---|---|---|---|---|---|"]
for g in G:
    rs = rows_of(g)
    L.append(f"| {label(g)} | {len(rs)} | {sum(1 for r in rs if r['jumps'])}/{len(rs)} | {min(r['jumps'] for r in rs)}–{max(r['jumps'] for r in rs)} | "
             f"{cell([r['dropped_s']['lost'] for r in rs])} | {cell([r['dropped_s']['jump_only'] for r in rs])} | {cell([r['dropped_s']['total'] for r in rs])} | {cell([r['dropped_s']['clean'] for r in rs])} |")
flagged = sorted({r["folder"] for r in recs for v in r["variants"].values() if v["jumps"]})
L += ["", f"Bản có bước nhảy (ít nhất một bước, ở bất kỳ cách gộp nào): {len(flagged)}/{len(recs)}. "
      f"Trong danh sách 5 bản đã biết ({', '.join(USER_JUMPS)}): " +
      ", ".join(f"{u} {'có' if any(fo.startswith(u) for fo in flagged) else 'không'}" for u in USER_JUMPS) + ". "
      "Bản có bước nhảy ngoài danh sách đó: " + (", ".join(fo[:15] + fo[15:].replace('_TX_test', '') for fo in flagged if not any(fo.startswith(u) for u in USER_JUMPS)) or "không có") + ".", "",
      "Giờ từng bước nhảy (giây tính từ đầu tệp, và độ lớn bước µm) của từng bản và từng cách gộp: `all.json`, khoá `jump_list` của mỗi cách gộp. Giây bỏ từng bản: phụ lục cuối tệp.", ""]

# ---------------------------------------------------------------- A1
L += ["## A1. Lấy mẫu trong một khung, đọc từ cfg", "",
      "| | `base_line` (3TX × 4 loop) | `TX_test_1TX_4loops` |", "|---|---|---|"]
b, t = A1["base_line"], A1["1TX_4loops"]
row = lambda name, a, c: L.append(f"| {name} | {a} | {c} |")
row("Khung/s", f(b["fps"], 0), f(t["fps"], 0))
row("Chu kỳ khung (ms)", f(b["frame_period_ms"], 1), f(t["frame_period_ms"], 1))
row("Tốc độ mẫu slow-time mỗi TX (mẫu/s)", f(b["samples_per_s_per_tx"], 0), f(t["samples_per_s_per_tx"], 0))
row("Chirp mỗi khung", b["chirps_per_frame"], t["chirps_per_frame"])
row("Chu kỳ một chirp (µs)", f(b["chirp_period_us"], 0), f(t["chirp_period_us"], 0))
row("Khoảng cách hai chirp liền nhau của cùng một TX (µs)", f(b["same_tx_spacing_us"], 0), f(t["same_tx_spacing_us"], 0))
row("Thời gian chirp hoạt động trong khung (ms)", f(b["frame_active_ms"], 2), f(t["frame_active_ms"], 2))
for tx in b["tx_order"]:
    row(f"Thời điểm bắt đầu 4 loop của TX{tx} trong khung (µs từ đầu khung)", " / ".join(f(x, 0) for x in b["chirp_start_us"][str(tx)]),
        " / ".join(f(x, 0) for x in t["chirp_start_us"][str(tx)]) if str(tx) in t["chirp_start_us"] else "–")
for tx in b["tx_order"]:
    row(f"Thời điểm trung bình của 4 loop của TX{tx} (µs)", f(b["tx_mean_time_us"][str(tx)], 0), f(t["tx_mean_time_us"].get(str(tx)), 0) if str(tx) in t["tx_mean_time_us"] else "–")
row("Đáp ứng của trung bình 4 loop tại 62,5 Hz (dB)", f(b["loop_mean_response_db"]["62.5"], 3), f(t["loop_mean_response_db"]["62.5"], 3))
row("Đáp ứng của trung bình 4 loop tại 100 Hz (dB)", f(b["loop_mean_response_db"]["100"], 3), f(t["loop_mean_response_db"]["100"], 3))
L += [""]

# ---------------------------------------------------------------- A2 / A6
L += ["## A2. Công suất dịch chuyển ngực theo dải (µm²), Welch 8 s", "",
      "Công suất trung vị trong dải (tích phân phổ công suất). Cột cuối cùng của bảng sau là A6.", "",
      "| Cấu hình | n | " + " | ".join(BAND_NAMES) + " (Hz) |", "|---|---|" + "---|" * len(BANDS)]
for g in G:
    rs = [r for r in rows_of(g) if "band_power_um2" in r]
    L.append(f"| {label(g)} | {len(rs)} | " + " | ".join(f(med([r["band_power_um2"][i] for r in rs]), 2 if BANDS[i][0] >= 20 else 0) for i in range(len(BANDS))) + " |")
L += ["", "Công suất nhiễu máy thu kỳ vọng trong dải (µm²), σ² · bề rộng dải / (fs/2) với σ suy ra từ SNR:", "",
      "| Cấu hình | n | " + " | ".join(BAND_NAMES) + " (Hz) |", "|---|---|" + "---|" * len(BANDS)]
for g in G:
    rs = [r for r in rows_of(g) if "noise_um2" in r]
    L.append(f"| {label(g)} | {len(rs)} | " + " | ".join(f(med([r["noise_um2"][i] for r in rs]), 3) for i in range(len(BANDS))) + " |")
L += ["", "Công suất đo / công suất nhiễu kỳ vọng (dB), trung vị (nhỏ nhất–lớn nhất). Dải 80–100 Hz là A6:", "",
      "| Cấu hình | n | " + " | ".join(BAND_NAMES) + " (Hz) |", "|---|---|" + "---|" * len(BANDS)]
for g in G:
    rs = [r for r in rows_of(g) if "band_over_noise_db" in r]
    L.append(f"| {label(g)} | {len(rs)} | " + " | ".join(cell([r["band_over_noise_db"][i] for r in rs]) for i in range(len(BANDS))) + " |")
L += [""]

# ---------------------------------------------------------------- A3
L += ["## A3. Phần lặp lại theo nhịp tim (mốc chọn lại)", "",
      "Chuỗi dịch chuyển lọc thông cao 0,8 Hz không lệch pha (cả bản), nhịp cắt từ −0,15 s đến +0,45 s (120 mẫu, bước tần 1,667 Hz) quanh mốc thô là đỉnh dải 0,8–3 Hz. "
      "Mỗi mốc được tinh chỉnh bằng tương quan chéo trên dải 5–25 Hz với mẫu trung bình bỏ một (không có nhịp đang xét), trong ±40 ms, nội suy dưới mẫu, 3 vòng. "
      "\"Jitter\" là rms (ms) của độ lệch mà phép tương quan còn tìm thấy: trước khi chỉnh, rồi sau mỗi vòng. "
      "SNR lặp lại = tổng phổ chéo giữa trung bình nhịp chẵn và trung bình nhịp lẻ trong dải / tổng phương sai X_k(f) giữa các nhịp trong dải. "
      "Dải cao nhất đạt ngưỡng ghi bằng tần số cận trên của dải (Hz); – là không dải nào đạt.", "",
      "| Cấu hình | n | Số nhịp K | Jitter trước (ms) | sau vòng 1 | sau vòng 2 | sau vòng 3 | Dải cao nhất SNR lặp ≥ 0 dB (Hz) | Dải cao nhất SNR lặp ≥ 10 dB (Hz) | Biên độ nhịp trung bình, rms (µm) |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for g in G:
    rs = [r["A3"] for r in rows_of(g) if "A3" in r]
    L.append(f"| {label(g)} | {len(rs)} | {cell([r['K'] for r in rs], 0)} | " + " | ".join(cell([r["jitter_rms_ms"][i] for r in rs]) for i in range(4)) +
             f" | {cell([r['top_band_ge_0db_hz'] for r in rs], 1)} | {cell([r['top_band_ge_10db_hz'] for r in rs], 1)} | {cell([r['mean_beat_rms_um'] for r in rs], 0)} |")
a3_all = [r["A3"] for rr in recs for r in [rr["variants"]["all"]] if "A3" in r]
if a3_all:
    L += ["", "Số bin của phép phân tích tần số trong mỗi dải (1,667 Hz mỗi bin): " + ", ".join(f"{BAND_NAMES[i]} Hz: {a3_all[0]['bins_per_band'][i]}" for i in range(len(BANDS))) + ".", ""]
L += ["SNR lặp lại theo dải (dB), trung vị trên các bản có giá trị (tử số dương); [số bản có giá trị / số bản]:", "",
      "| Cấu hình | " + " | ".join(BAND_NAMES) + " (Hz) |", "|---|" + "---|" * len(BANDS)]
for g in G:
    rs = [r["A3"] for r in rows_of(g) if "A3" in r]
    cells = []
    for i in range(len(BANDS)):
        xs = [r["snr_repeatable_db"][i] for r in rs if r["snr_repeatable_db"][i] is not None]
        cells.append(f"{f(med(xs))} [{len(xs)}/{len(rs)}]" if xs else f"– [0/{len(rs)}]")
    L.append(f"| {label(g)} | " + " | ".join(cells) + " |")
L += ["", "Suy giảm kỳ vọng của trung bình nhịp do jitter còn lại sau vòng 3, exp(−(2π f σ)²) tính ở tâm mỗi dải, σ = jitter sau vòng 3 của từng bản (dB, trung vị):", "",
      "| Cấu hình | " + " | ".join(BAND_NAMES) + " (Hz) |", "|---|" + "---|" * len(BANDS)]
for g in G:
    rs = [r["A3"] for r in rows_of(g) if "A3" in r]
    L.append(f"| {label(g)} | " + " | ".join(f(med([r["jitter_attenuation_db"][i] for r in rs]), 1) for i in range(len(BANDS))) + " |")
L += ["", "Kiểm tra chéo ở dải 0,8–3 Hz (cách gộp mọi kênh): SNR lặp lại cạnh r/(1−r), r là tương quan từng nhịp trung vị của cùng bản trong `results/tx_grid/all.json` (có cho 53 bản của lưới; HPF A/B/C không có trong tx_grid):", "",
      "| Cấu hình | n | SNR lặp lại 0,8–3 Hz (dB) | r trung vị tx_grid | r/(1−r) (dB) |", "|---|---|---|---|---|"]
for g in [g for g in G if g[1] == "all"]:
    cs = [r["A3"]["cross_check"] for r in rows_of(g) if "A3" in r and "cross_check" in r["A3"]]
    if cs:
        L.append(f"| {label(g)} | {len(cs)} | {cell([c['snr_repeatable_0.8_3_db'] for c in cs])} | {cell([c['r_median_tx_grid'] for c in cs], 3)} | {cell([c['r_over_1_minus_r_db'] for c in cs])} |")
allc = [r["A3"]["cross_check"] for rr in recs for r in [rr["variants"]["all"]] if "A3" in r and "cross_check" in r["A3"]]
if allc:
    L.append(f"| tất cả | {len(allc)} | {cell([c['snr_repeatable_0.8_3_db'] for c in allc])} | {cell([c['r_median_tx_grid'] for c in allc], 3)} | {cell([c['r_over_1_minus_r_db'] for c in allc])} |")
L += [""]

# ---------------------------------------------------------------- A4
L += ["## A4. Đổi 200 Hz → 125 Hz (`to_125hz`: polyphase 5/8, padtype mean)", "",
      "Tỉ lệ công suất trên 62,5 Hz bị bỏ đi, so với công suất 0,1–100 Hz (%), trung vị. Ở hai bảng so mẫu nhịp, giờ của cực trị trên mẫu nhịp 125 Hz tìm trong ±50 ms quanh giờ trên mẫu nhịp 200 Hz; báo trung vị và p90:", "",
      "| Cấu hình | n | Dịch chuyển (%) | Vận tốc (%) | Đạo hàm bậc 2 (%) | I/Q sau khi trừ trung bình (%) |", "|---|---|---|---|---|---|"]
for g in G:
    rs = [r for r in rows_of(g) if "power_above_62_5_share" in r]
    s = lambda k: f(100 * med([r["power_above_62_5_share"][k] for r in rs]), 4)
    L.append(f"| {label(g)} | {len(rs)} | {s('disp')} | {s('vel')} | {s('acc')} | {s('iq')} |")
FEAT = ("peak", "upslope", "acc_max", "acc_min")
FEAT_NAMES = ("đỉnh", "dốc lên lớn nhất", "cực đại đạo hàm bậc 2", "cực tiểu đạo hàm bậc 2")


def compare_table(path_name, key_getter, title):
    L.extend([title, "",
              "| Cấu hình | n | Mẫu nhịp 200 Hz, rms dịch chuyển (µm) | Lệch rms dịch chuyển (µm) | Mẫu nhịp 200 Hz, rms đạo hàm bậc 2 (µm/s²) | Lệch rms đạo hàm bậc 2 (µm/s²) | " +
              " | ".join(f"Lệch giờ {n}, độ lớn dt trung vị (p90) (ms)" for n in FEAT_NAMES) + " |", "|---|---|---|---|---|---|" + "---|" * 4])
    for g in G:
        rs = [key_getter(r) for r in rows_of(g)]
        rs = [c for c in rs if c]
        L.append(f"| {label(g)} | {len(rs)} | {cell([c['ref_rms_disp_um'] for c in rs], 0)} | {cell([c['rms_disp_um'] for c in rs], 3)} | "
                 f"{cell([c['ref_rms_acc_um_s2'] for c in rs], 0)} | {cell([c['rms_acc_um_s2'] for c in rs], 0)} | " +
                 " | ".join(cell_p90([abs(c["dt_ms"][k]) for c in rs], 2) for k in FEAT) + " |")
    L.append("")


L += [""]
compare_table("disp", lambda r: r.get("A4", {}).get("disp_path"), "Mẫu nhịp từ chuỗi dịch chuyển đổi sang 125 Hz, so với mẫu nhịp 200 Hz (cùng thời điểm các nhịp):")
compare_table("iq", lambda r: r.get("A4", {}).get("iq_path"), "Mẫu nhịp từ chuỗi phức I/Q ở bin ngực đổi sang 125 Hz (rồi pha → dịch chuyển ở 125 Hz), so với mẫu nhịp 200 Hz:")

# ---------------------------------------------------------------- A4 at 150 Hz
L += ["## A4 (150 Hz). Đổi 200 Hz → 150 Hz (`resample_poly(x, 3, 4)`, padtype mean)", "",
      "Tỉ lệ công suất trên 75 Hz bị bỏ đi, so với công suất 0,1–100 Hz (%), trung vị:", "",
      "| Cấu hình | n | Dịch chuyển (%) | Vận tốc (%) | Đạo hàm bậc 2 (%) | I/Q sau khi trừ trung bình (%) |", "|---|---|---|---|---|---|"]
for g in G:
    rs = [r for r in rows_of(g) if "power_above_75_share" in r]
    s75 = lambda k: f(100 * med([r["power_above_75_share"][k] for r in rs]), 4)
    L.append(f"| {label(g)} | {len(rs)} | {s75('disp')} | {s75('vel')} | {s75('acc')} | {s75('iq')} |")
L += [""]
compare_table("disp150", lambda r: r.get("A4_150", {}).get("disp_path"), "Mẫu nhịp từ chuỗi dịch chuyển đổi sang 150 Hz, so với mẫu nhịp 200 Hz (giờ cực trị tìm trong ±50 ms; trung vị và p90):")
compare_table("iq150", lambda r: r.get("A4_150", {}).get("iq_path"), "Mẫu nhịp từ chuỗi phức I/Q ở bin ngực đổi sang 150 Hz (rồi pha → dịch chuyển ở 150 Hz), so với mẫu nhịp 200 Hz:")

# ---------------------------------------------------------------- A5
L += ["## A5. Lọc thông thấp không lệch pha trên chuỗi 200 Hz (Butterworth bậc 4, lọc xuôi ngược)", "",
      "Giờ của cực trị tìm trong ±50 ms quanh giờ của mẫu nhịp 200 Hz không lọc; báo trung vị và p90, không báo giá trị lớn nhất. So với mẫu nhịp không lọc. Mỗi dòng gộp mọi bản (cách gộp mọi kênh), cùng dạng bảng với A4; theo từng nhóm cấu hình xem `all.json`.", "",
      "| Cắt (Hz) | n | Lệch rms dịch chuyển (µm) | Lệch rms đạo hàm bậc 2 (µm/s²) | " + " | ".join(f"độ lớn dt {n}, trung vị (p90) (ms)" for n in FEAT_NAMES) + " |", "|---|---|---|---|" + "---|" * 4]
for fc in P["cutoffs_hz"]:
    cs = [r["A5"][f"{fc:g}"] if f"{fc:g}" in r["A5"] else r["A5"][str(fc)] for rr in recs for r in [rr["variants"]["all"]] if "A5" in r]
    L.append(f"| {fc:g} | {len(cs)} | {cell([c['rms_disp_um'] for c in cs], 3)} | {cell([c['rms_acc_um_s2'] for c in cs], 0)} | " +
             " | ".join(cell_p90([abs(c["dt_ms"][k]) for c in cs], 2) for k in FEAT) + " |")
cs0 = [rr["variants"]["all"]["A4"]["disp_path"] for rr in recs if "A4" in rr["variants"]["all"]]
L += ["", f"Để so: rms của mẫu nhịp 200 Hz không lọc là {cell([c['ref_rms_disp_um'] for c in cs0], 0)} µm (dịch chuyển) và {cell([c['ref_rms_acc_um_s2'] for c in cs0], 0)} µm/s² (đạo hàm bậc 2).", ""]

# ---------------------------------------------------------------- notes
L += ["## Nhận xét ngắn (số, không kết luận)", ""]
hi_all = [r["band_over_noise_db"][-1] for rr in recs for r in [rr["variants"]["all"]] if "band_over_noise_db" in r]
top0 = [r["A3"]["top_band_ge_0db_hz"] for rr in recs for r in [rr["variants"]["all"]] if "A3" in r]
top10 = [r["A3"]["top_band_ge_10db_hz"] for rr in recs for r in [rr["variants"]["all"]] if "A3" in r]
above = [100 * r["power_above_62_5_share"]["disp"] for rr in recs for r in [rr["variants"]["all"]] if "power_above_62_5_share" in r]
above_a = [100 * r["power_above_62_5_share"]["acc"] for rr in recs for r in [rr["variants"]["all"]] if "power_above_62_5_share" in r]
L += [f"- Công suất 80–100 Hz so với nhiễu máy thu kỳ vọng: {cell(hi_all)} dB trên {len(hi_all)} bản (cách gộp mọi kênh).",
      f"- Dải cao nhất có SNR lặp lại ≥ 0 dB: {cell(top0, 1)} Hz; ≥ 10 dB: {cell(top10, 1)} Hz (trên {len(top0)} bản có đủ {8} nhịp).",
      f"- Công suất dịch chuyển trên 62,5 Hz: {cell(above, 4)} % tổng 0,1–100 Hz; của đạo hàm bậc 2: {cell(above_a, 2)} %.",
      f"- Bản có bước nhảy pha: {len(flagged)}/{len(recs)}; bản đã biết trước nhưng không bị bắt: " +
      (", ".join(u for u in USER_JUMPS if not any(fo.startswith(u) for fo in flagged)) or "không có") + ".",
      "- Mẫu nhịp trung bình của bản 125 Hz và bản 200 Hz: xem hai bảng A4; mẫu nhịp sau lọc thông thấp: bảng A5.",
      "- Không có tham chiếu ECG, PPG; mọi con số mô tả tín hiệu radar, không nói dạng sóng nào đúng.", ""]

# ---------------------------------------------------------------- appendix
L += ["## Phụ lục: từng bản", "",
      "| Bản | Cấu hình | Bước nhảy (mọi kênh) | Giây bỏ: mất gói / chỉ vì bước nhảy / sạch | A6: 80–100 Hz (µm²) | nhiễu kỳ vọng (µm²) | tỉ lệ (dB) |", "|---|---|---|---|---|---|---|"]
for rr in recs:
    v = rr["variants"]["all"]
    if "band_power_um2" not in v:
        L.append(f"| {rr['folder']} | {rr['group']} | {v['jumps']} | {f(v['dropped_s']['lost'])} / {f(v['dropped_s']['jump_only'])} / {f(v['dropped_s']['clean'])} | – | – | – |")
        continue
    L.append(f"| {rr['folder']} | {rr['group']} | {v['jumps']} | {f(v['dropped_s']['lost'])} / {f(v['dropped_s']['jump_only'])} / {f(v['dropped_s']['clean'])} | "
             f"{f(v['band_power_um2'][-1], 3)} | {f(v['noise_um2'][-1], 3)} | {f(v['band_over_noise_db'][-1])} |")
(OUT / "FR_phan_tich.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
