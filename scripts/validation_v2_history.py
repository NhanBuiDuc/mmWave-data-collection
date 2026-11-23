"""Phase 1 (raw-ADC validation of cfg v2), checklist 1: the history of lost packets, from every meta.json under recordings/.

    python scripts/validation_v2_history.py [--out results/validation_v2]

One row per day, kind of recording and cfg: data rate, recordings, recordings that lost something, the largest loss in per
cent of the bytes, and all bytes missing. What "lost" is taken from, by the kind of meta.json:
  Data Recorder (datarec/store.py)      bytes_missing of bytes_expected (frames damaged or never come)
  scripts/hw_test_lit.py captures       bytes_missing of bytes_expected; packets_lost by the DCA1000 sequence number
  Recorder sessions (recorder/store.py) frames damaged + skipped of the frames asked for (it stores no byte count of the loss)
Numbers only. Writes lich_su_mat_goi.md and .json."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe.config import RadarConfig  # noqa: E402
from radarpipe.io.recording import ADC_FILE, CFG_FILE, META_FILE  # noqa: E402


def one(folder: Path) -> dict | None:
    try:
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        cfg = RadarConfig.from_file(folder / CFG_FILE)
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    kind = folder.relative_to(ROOT / "recordings").parts[0]
    size = (folder / ADC_FILE).stat().st_size if (folder / ADC_FILE).exists() else 0
    day = str(meta.get("time") or meta.get("started") or "")[:10] or "?"
    name = Path(str(meta.get("cfg_file") or "")).stem
    if not name:                                         # hw_test_lit and the Recorder store no file name: the folder tells
        name = folder.parent.name if kind == "cfg_lit" else "(Recorder session)"
        if kind == "cfg_lit" and "rxgain" in folder.name:
            name += " (other rxGain)"
    expected = meta.get("bytes_expected")
    if expected:                                         # Data Recorder, hw_test_lit
        lost_percent = 100.0 * (meta.get("bytes_missing") or 0) / expected
        missing = meta.get("bytes_missing") or 0
    else:                                                # Recorder session: frames only
        got, skipped, damaged = meta.get("frames_received") or 0, meta.get("frames_skipped") or 0, meta.get("lossy_frames") or 0
        asked = max(meta.get("frames_expected") or 0, got + skipped)
        lost_percent = 100.0 * (damaged + skipped) / asked if asked else 0.0
        missing = None
    return {"folder": str(folder.relative_to(ROOT)).replace("\\", "/"), "kind": kind, "day": day, "cfg": name,
            "config_sha256": str(meta.get("config_sha256") or "")[:12], "summary": cfg.summary(),
            "mb_s": cfg.bytes_per_frame * cfg.frame_rate_hz / 1e6, "seconds": size / cfg.bytes_per_frame / cfg.frame_rate_hz,
            "gb": size / 2 ** 30, "lost_percent": lost_percent, "bytes_missing": missing, "packets_lost": meta.get("packets_lost")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "validation_v2"))
    a = ap.parse_args()
    rows = [r for r in (one(p.parent) for p in sorted((ROOT / "recordings").rglob(META_FILE))) if r]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["day"], r["kind"], r["cfg"], r["config_sha256"])].append(r)
    L = ["# Lịch sử mất gói (mọi meta.json trong recordings/)", "",
         f"Số bản: {len(rows)}. Mỗi hàng: một ngày, một loại bản thu, một cfg. \"% mất\" = byte thiếu / byte mong đợi của một bản "
         "(phiên Recorder: khung hỏng + khung không đến / khung yêu cầu). Chỉ số liệu.", "",
         "| Ngày | Loại | cfg | config_sha256 | MB/s | Số bản | Tổng phút | Số bản có mất | % mất lớn nhất | Tổng byte thiếu | Gói mất theo số thứ tự DCA1000 (tổng) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for (day, kind, cfg, sha), g in sorted(groups.items()):
        lossy = [r for r in g if r["lost_percent"] > 0]
        missing = [r["bytes_missing"] for r in g if r["bytes_missing"] is not None]
        packets = [r["packets_lost"] for r in g if r["packets_lost"] is not None]
        row = {"day": day, "kind": kind, "cfg": cfg, "config_sha256": sha, "mb_s": g[0]["mb_s"], "recordings": len(g),
               "minutes": sum(r["seconds"] for r in g) / 60, "with_loss": len(lossy), "max_lost_percent": max(r["lost_percent"] for r in g),
               "bytes_missing": sum(missing) if missing else None, "packets_lost": sum(packets) if packets else None}
        table.append(row)
        L.append(f"| {day} | {kind} | {cfg} | {sha} | {row['mb_s']:.2f} | {len(g)} | {row['minutes']:.1f} | {len(lossy)} | {row['max_lost_percent']:.3f} | "
                 f"{'không ghi' if row['bytes_missing'] is None else row['bytes_missing']} | {'không ghi' if row['packets_lost'] is None else row['packets_lost']} |")
    by_rate = defaultdict(list)
    for r in rows:
        by_rate[round(r["mb_s"], 2)].append(r)
    L += ["", "## Theo tốc độ dữ liệu", "", "| MB/s | Số bản | Tổng phút | Số bản có mất | % bản có mất | % mất lớn nhất |", "|---|---|---|---|---|---|"]
    for rate, g in sorted(by_rate.items()):
        lossy = [r for r in g if r["lost_percent"] > 0]
        L.append(f"| {rate:.2f} | {len(g)} | {sum(r['seconds'] for r in g) / 60:.1f} | {len(lossy)} | {100 * len(lossy) / len(g):.0f} | {max(r['lost_percent'] for r in g):.3f} |")
    L += ["", "## Các bản có mất", "", "| Bản | MB/s | Giây | % mất | Byte thiếu | Gói mất (số thứ tự) |", "|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r["lost_percent"] > 0), key=lambda r: -r["lost_percent"]):
        L.append(f"| {r['folder']} | {r['mb_s']:.2f} | {r['seconds']:.0f} | {r['lost_percent']:.4f} | {'không ghi' if r['bytes_missing'] is None else r['bytes_missing']} | "
                 f"{'không ghi' if r['packets_lost'] is None else r['packets_lost']} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(L) + "\n"
    (out / "lich_su_mat_goi.md").write_text(text, encoding="utf-8")
    (out / "lich_su_mat_goi.json").write_text(json.dumps({"groups": table, "recordings": rows}, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
