"""Tables of results/tx_tdm_weights/all.json (made by scripts/tx_tdm_weights.py) -> results/tx_tdm_weights/TDM_va_trong_so.md"""
from __future__ import annotations

import json
from pathlib import Path
import statistics as st

OUT = Path(__file__).resolve().parents[1] / "results" / "tx_tdm_weights"
rows = json.loads((OUT / "all.json").read_text(encoding="utf-8"))
keys = sorted({(r["tx"], r["loops"]) for r in rows})


def med(x):
    x = [v for v in x if v is not None]
    return st.median(x) if x else None


def f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def mm(x, d=2):
    x = [v for v in x if v is not None]
    return f"{f(med(x), d)} ({f(min(x), d)}–{f(max(x), d)})" if x else "–"


L = ["# TDM và trọng số kênh cố định: phân tích thêm trên dữ liệu đã có", "",
     "Ngày 2026-10-11. Dữ liệu: các bản thu của lưới TX × loop (`results/tx_grid`), không thu thêm. Script: `scripts/tx_tdm_weights.py`, "
     "bảng: `scripts/tx_tdm_weights_report.py`, số từng bản: `results/tx_tdm_weights/all.json`. "
     "Mỗi ô là trung vị của các bản cùng cấu hình, trong ngoặc là nhỏ nhất–lớn nhất. Không có tham chiếu ECG/PPG/Omron.", ""]

tdm = [r for r in rows if r["tdm"]]
L += ["## 1. Lệch thời gian TDM", "",
      "Mỗi kênh của slot s (TX3 là slot 1, TX2 là slot 2) được dịch lùi s × 70 µs (độ trễ phân số bằng dốc pha trong miền tần số, giữ nguyên giá trị trung bình), "
      "rồi gộp kênh như thường lệ. So với dịch chuyển ngực không dịch, trong cùng bản thu: rms hiệu (dải 0,8–3 Hz, 0,8–10 Hz, 0,1–0,5 Hz), "
      "và thời điểm từng đỉnh băng tim (nội suy parabol, ms). Ngưỡng của yêu cầu: dạng sóng lệch dưới 1 µm và đỉnh nhịp lệch dưới 1 ms.", "",
      "| Cấu hình | n | Trễ trung bình theo trọng số gộp (µs) | Lệch dạng sóng 0,8–3 Hz (µm) | Lệch 0,8–10 Hz (µm) | Lệch 0,1–0,5 Hz (µm) | Biên độ băng tim (µm) | Tương quan | Đỉnh lệch, trung vị (ms) | Đỉnh lệch, lớn nhất (ms) |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for k in keys:
    rs = [r["tdm"] for r in rows if (r["tx"], r["loops"]) == k and r["tdm"]]
    if not rs:
        continue
    L.append(f"| {k[0]}TX × {k[1]} | {len(rs)} | {mm([r['weighted_delay_us'] for r in rs], 1)} | {mm([r['diff_hb_um'] for r in rs], 3)} | "
             f"{mm([r['diff_wide_um'] for r in rs], 3)} | {mm([r['diff_breath_um'] for r in rs], 3)} | {mm([r['heart_um'] for r in rs], 0)} | "
             f"{mm([r['corr_hb'] for r in rs], 6)} | {mm([r['peak_shift_ms_median'] for r in rs], 3)} | {mm([r['peak_shift_ms_abs_max'] for r in rs], 3)} |")
ok_w = sum(1 for r in tdm if r["tdm"]["diff_hb_um"] < 1 and r["tdm"]["diff_wide_um"] < 1)
ok_p = sum(1 for r in tdm if r["tdm"]["peak_shift_ms_abs_max"] < 1)
L += ["", f"Dạng sóng lệch dưới 1 µm (cả 0,8–3 Hz và 0,8–10 Hz): {ok_w}/{len(tdm)} bản. Mọi đỉnh lệch dưới 1 ms: {ok_p}/{len(tdm)} bản. "
      f"Lớn nhất trong {len(tdm)} bản: dạng sóng {max(r['tdm']['diff_wide_um'] for r in tdm):.3f} µm (0,8–10 Hz), đỉnh {max(r['tdm']['peak_shift_ms_abs_max'] for r in tdm):.3f} ms.", ""]

L += ["## 2. Một bộ trọng số cho cả bản ghi và bộ trọng số chọn lại theo cửa sổ", "",
      "Cửa sổ 8 s, bước 4 s. Trọng số của bản ghi: vectơ riêng chính của phần chuyển động trên cả bản (cách `tx_grid_analysis` đang dùng). "
      "Trọng số của cửa sổ: vectơ riêng chính trong riêng cửa sổ đó.", "",
      "### 2.1 Bộ trọng số của cửa sổ khác bộ trọng số cả bản bao nhiêu", "",
      "| Cấu hình | n | Số cửa sổ | Độ giống cosin, trung vị | Độ giống cosin, nhỏ nhất | Lệch dạng sóng 0,8–3 Hz, trung vị cửa sổ (µm) | p90 (µm) | Lớn nhất (µm) | Biên độ băng tim (µm) | Lệch / biên độ, trung vị | Lệch / biên độ, lớn nhất | Lệch kiểu MAD (không tính vài gai pha), trung vị cửa sổ (µm) | MAD lớn nhất (µm) | Tỉ lệ khung tín hiệu gần tâm đường tròn |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k in keys:
    rs = [r["weights"] for r in rows if (r["tx"], r["loops"]) == k]
    L.append(f"| {k[0]}TX × {k[1]} | {len(rs)} | {mm([r['windows'] for r in rs], 0)} | {mm([r['cos_median'] for r in rs], 3)} | {mm([r['cos_min'] for r in rs], 3)} | "
             f"{mm([r['diff_hb_um_median'] for r in rs], 1)} | {mm([r['diff_hb_um_p90'] for r in rs], 1)} | {mm([r['diff_hb_um_max'] for r in rs], 1)} | "
             f"{mm([r['heart_um'] for r in rs], 0)} | {mm([r['diff_hb_rel_median'] for r in rs], 2)} | {mm([r['diff_hb_rel_max'] for r in rs], 2)} | {mm([r['diff_mad_um_median'] for r in rs], 1)} | {mm([r['diff_mad_um_max'] for r in rs], 1)} | {mm([r['amp_floor_ratio'] for r in rs], 3)} |")
allmax = [r["weights"]["diff_hb_um_max"] for r in rows]
allmed = [r["weights"]["diff_hb_um_median"] for r in rows]
L += ["", f"Trong cả {len(rows)} bản: lệch trung vị của cửa sổ từ {min(allmed):.1f} đến {max(allmed):.1f} µm, lệch lớn nhất của một cửa sổ từ {min(allmax):.1f} đến {max(allmax):.1f} µm.", ""]

spiky = [r for r in rows if r["weights"]["diff_hb_um_median"] > 30 and r["weights"]["diff_mad_um_median"] < 3]
L += ["", f"**Cột rms bị gai pha chi phối ở {len(spiky)}/{len(rows)} bản** (rms trung vị cửa sổ trên 30 µm nhưng MAD dưới 3 µm: " +
      ", ".join(f"{r['tx']}TX×{r['loops']}" for r in spiky) + "). Kiểm tra riêng một cửa sổ (giây 16–24) ở mỗi bản trong 5 bản đó: ở 3 bản 3TX×4, 8–10 % số mẫu mang ≥ 99 % năng lượng của hiệu, "
      "lớn nhất 840–850 µm, phần còn lại có rms 2–6 µm; ở 1TX×4 và 2TX×4 cửa sổ đó không có gai (rms 1,3 và 3,0 µm). Dạng của 3 bản đầu là của một đoạn lệch pha lớn (giải pha) trong chuỗi dịch chuyển, không phải "
      "khác biệt dạng sóng giữa hai bộ trọng số; chưa truy ra nó nằm ở chuỗi của bản ghi hay của cửa sổ. Cột MAD cho kích thước thường gặp của khác biệt.", "",
      "### 2.2 Chuỗi ghép từ 4 s giữa của từng cửa sổ (trọng số riêng) so với cùng đoạn cắt từ trọng số cố định", "",
      "Cùng dải 0,8–8 Hz, cùng thời điểm, cùng đoạn bản ghi. \"Bước tại chỗ nối\" là chênh giữa hai mẫu liền nhau tại chỗ nối hai đoạn, "
      "chia cho trung vị bước ở các chỗ khác (1 = không khác chỗ khác).", "",
      "| Cấu hình | n | Tương quan từng nhịp trung vị: riêng / cố định | Tỉ lệ nhịp r > 0,7: riêng / cố định | CV khoảng nhịp: riêng / cố định | Đỉnh tự tương quan: riêng / cố định | Bước tại chỗ nối: riêng / cố định |",
      "|---|---|---|---|---|---|---|"]
for k in keys:
    rs = [r["weights"] for r in rows if (r["tx"], r["loops"]) == k and "own_windows" in r["weights"]]
    if not rs:
        continue
    pair = lambda key, d=3: f"{f(med([r['own_windows'][key] for r in rs]), d)} / {f(med([r['fixed'][key] for r in rs]), d)}"
    L.append(f"| {k[0]}TX × {k[1]} | {len(rs)} | {pair('r_median')} | {pair('share_r_gt_0.7', 2)} | {pair('ibi_cv', 2)} | {pair('acf_peak', 2)} | {pair('join_over_other', 2)} |")
better = {key: sum(1 for r in rows if "own_windows" in r["weights"] and r["weights"]["fixed"][key] > r["weights"]["own_windows"][key]) for key in ("r_median", "acf_peak")}
cv_better = sum(1 for r in rows if "own_windows" in r["weights"] and r["weights"]["fixed"]["ibi_cv"] < r["weights"]["own_windows"]["ibi_cv"])
join_better = sum(1 for r in rows if "own_windows" in r["weights"] and r["weights"]["fixed"]["join_over_other"] < r["weights"]["own_windows"]["join_over_other"])
n2 = sum(1 for r in rows if "own_windows" in r["weights"])
L += ["", f"Số bản (trên {n2}) mà trọng số cố định cho giá trị tốt hơn: tương quan từng nhịp {better['r_median']}, đỉnh tự tương quan {better['acf_peak']}, CV khoảng nhịp thấp hơn {cv_better}, bước tại chỗ nối nhỏ hơn {join_better}.", ""]

L += ["### 2.3 Trọng số lấy từ 20 s đầu rồi áp cho phần còn lại", "",
      "So với dịch chuyển làm từ trọng số cả bản, trên đoạn từ giây 20 trở đi (dải 0,8–3 Hz).", "",
      "| Cấu hình | n | Độ giống cosin với trọng số cả bản | Lệch dạng sóng (µm) | Tương quan |", "|---|---|---|---|---|"]
for k in keys:
    rs = [r["weights"]["first20"] for r in rows if (r["tx"], r["loops"]) == k and "first20" in r["weights"]]
    L.append(f"| {k[0]}TX × {k[1]} | {len(rs)} | {mm([r['cos'] for r in rs], 3)} | {mm([r['diff_hb_um'] for r in rs], 1)} | {mm([r['corr_hb'] for r in rs], 4)} |")
L += ["", "## 3. Giới hạn", "",
      "1. Chuỗi 2.2 ghép từ các đoạn tính bằng trọng số khác nhau; nếu trọng số đổi từ cửa sổ này sang cửa sổ sau thì dạng sóng có bước tại chỗ nối. Đó là tác động của việc chọn lại trọng số, không phải của chuyển động thật.",
      "2. Vectơ riêng chính của phần chuyển động bị nhịp thở (vài mm) chi phối, nên bộ trọng số mô tả hình học của vật phản xạ đang thở; nó không được chọn theo tín hiệu tim.",
      "3. Độ trễ phân số làm trên chuỗi phức đã nối vá các khung mất gói; biên 2 s đầu và cuối bị bỏ khỏi mọi phép so.",
      "4. Không có tham chiếu ECG/PPG/Omron: các chỉ số nhịp chỉ nói về độ nhất quán nội tại, không nói dạng sóng nào đúng."]
(OUT / "TDM_va_trong_so.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
