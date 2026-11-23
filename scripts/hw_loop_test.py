"""Does the radar demo run a cfg, or does it hang after sensorStart? One cfg, on the device.

    python scripts/hw_loop_test.py configs/tx_test/TX_test_1TX_12loops.cfg [--seconds 20] [--out recordings/datarec]

Starts the radar exactly as the Data Recorder does (radarpipe.live.stream.RadarSource, endless frames), stores the raw ADC
in an ordinary recording folder for `--seconds`, stops, and then asks the radar CLI whether it still answers. Printed and
returned as one JSON line:
  started        every command of the cfg was accepted and sensorStart answered "Done"
  frames         frames received, against seconds x frame rate; the first frame's delay; the longest pause between frames
  bytes_missing  from the DCA1000 byte counter
  cli_after      the radar CLI check (radarpipe check) after the stop
  verdict        RUNS (>= 97 % of the frames, no pause over 0.5 s) / HANGS (sensorStart never answered "Done", or it
                 did and no or too few frames came) / REFUSED (the CLI rejected a command of the cfg)
After a start that failed the radar is reset through the DCA1000 before the CLI is asked, so `cli_after` says whether it
recovered, not whether it was still answering while it hung.
It does not reset anything when the cfg hangs: run `radarpipe reset --check` for that.
"""
import argparse
import json
from pathlib import Path
import queue
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe.config import RadarConfig  # noqa: E402
from radarpipe.datarec.store import DataStore  # noqa: E402
from radarpipe.io.diagnostics import check_radar_cli, check_usb  # noqa: E402
from radarpipe.live.stream import LiveOptions, RadarSource  # noqa: E402
from radarpipe.recorder.engine import quiet_radar  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cfg", type=Path)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=ROOT / "recordings" / "datarec")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--note", default="looptest")
    a = ap.parse_args()
    cfg = RadarConfig.from_file(a.cfg)
    want = int(a.seconds * cfg.frame_rate_hz)
    lines = []
    log = lambda s: (lines.append(s), print("  radar:", s, flush=True))
    res = {"cfg": a.cfg.name, "summary": cfg.summary(), "loops": cfg.num_loops, "tx": len(cfg.tx_order),
           "chirps_per_frame": cfg.chirps_per_frame, "seconds": a.seconds, "frames_expected": want}
    a.out.mkdir(parents=True, exist_ok=True)
    store = DataStore(a.out, a.cfg, cfg, a.note, want)
    source = RadarSource(cfg, LiveOptions(cli_port=a.port, packet_delay_us=25), log=log)
    frames, first, last, longest = 0, None, None, 0.0
    t0 = time.perf_counter()
    try:
        source.start()
        res["started"] = True
        store.firmware = getattr(source, "firmware", "")
        began = time.perf_counter()
        deadline = began + a.seconds + 4.0
        while time.perf_counter() < deadline and frames < want:
            try:
                frame = source.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            now = time.perf_counter()
            first = first if first is not None else now - began
            if last is not None:
                longest = max(longest, now - last)
            last = now
            store.write_frame(frame, time.time())
            frames += 1
        if last is not None:
            longest = max(longest, min(time.perf_counter(), deadline) - last) if frames < want else longest
    except Exception as exc:
        res["started"] = False
        res["error"] = f"{type(exc).__name__}: {exc}"
    try:
        source.stop()
    except Exception as exc:
        res["stop_error"] = str(exc)
    if not res["started"]:
        quiet_radar()
    if frames:
        store.close()
        res["folder"] = store.path.name
    else:
        store.discard()
    time.sleep(1.0)
    _, cli_port = check_usb()
    cli = check_radar_cli(cli_port)
    res.update({"frames": frames, "first_frame_after_s": None if first is None else round(first, 3),
                "longest_pause_s": round(longest, 3), "bytes_missing": store.lost_bytes if frames else None,
                "cli_after": f"{cli.status}: {cli.detail}", "took_s": round(time.perf_counter() - t0, 1)})
    if not res["started"]:
        res["verdict"] = "HANGS" if "sensorStart did not complete" in res.get("error", "") else "REFUSED"
    elif frames >= 0.97 * want and longest <= 0.5:
        res["verdict"] = "RUNS"
    else:
        res["verdict"] = "HANGS"
    print(json.dumps(res))
    return 0 if res["verdict"] == "RUNS" else 3


if __name__ == "__main__":
    sys.exit(main())
