"""DEMO of the Radar BP Recorder WITHOUT any hardware: radar, DCA1000 and Polar H10 are all simulated, so the whole
program can be shown or filmed: device check (all PASS), H10 belt connected, the 5-minute plan, the Omron readings
typed at the end, the review. Nothing here is a measurement.

    python -X utf8 apps/bp_5min/demo_recorder.py                      # 5-min plan, English (--lang vi: Vietnamese)
    python -X utf8 apps/bp_5min/demo_recorder.py --builtin b1         # the 9-points plan
    python -X utf8 apps/bp_5min/demo_recorder.py --replay-file <recording folder>

What is simulated:
  * radar + DCA1000  DemoSource plays the raw ADC of --replay-file (default: the Data Recorder recording of 2026-10-15,
                     person seated at 0.47 m, cfg v2) at the radar frame rate, looped, each frame stamped with the PC
                     clock on arrival as the radar source does
  * device check     'Check devices' / 'Reset devices' / 'Set network Private' / 'Disable UDP coalescing' /
                     'Boost 100%' answer PASS after a short pause, with the texts of the real checks; nothing is sent
                     to the PC's network settings or to any device
  * Polar H10        DemoH10 replays the heart-rate packets the real belt sent during that same recording (its
                     h10/hr.csv), in step with the radar frames; at the end of a session it writes h10/hr.csv and
                     h10/sync.json so RadarBPReview shows the H10 curve
Sessions go to recordings/demo; meta.json 'source' and the window title say DEMO. The remembered window settings
(operator, folder, belt on/off) are kept apart from the real Recorder's. Every option of `radarpipe recorder` works
(e.g. --subject, --operator, --no-position)."""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
import time
from pathlib import Path

DEFAULT_FILE = Path(r"D:\MMWAVE\hand-over\datasets-and-reference-measurements\datarec\BP_RawADC_v2_candidate"
                    r"\nhan_20261015_151016_IWR6843AOP_BP_RawADC_v2_candidate")
PLAYER: dict = {}                    # the DemoSource that runs, so the simulated belt follows the same replay


class DemoSource:
    """A recording played as a live radar: frames at the radar's frame rate, looped, arrival = PC clock."""

    def __init__(self, config, folder: Path):
        from radarpipe.io.recording import Recording
        self.recording = Recording.load(folder)
        if self.recording.config.bytes_per_frame != config.bytes_per_frame or \
                self.recording.config.frame_rate_hz != config.frame_rate_hz:
            raise ValueError(f"{folder.name}: its radar configuration ({self.recording.config.summary()}) differs from "
                             f"the --cfg of the demo ({config.summary()})")
        self.config = config
        self.queue: queue.Queue = queue.Queue(maxsize=4096)
        self.label = f"DEMO: replay of {folder.name} as a simulated radar (not a measurement)"
        self.firmware = "DEMO (no radar)"
        self.index = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def replay_t(self) -> float:
        """seconds into the replayed recording of the newest frame."""
        return (self.index % self.recording.num_frames) / self.config.frame_rate_hz

    def start(self) -> None:
        PLAYER["source"] = self
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if PLAYER.get("source") is self:
            PLAYER.pop("source")
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def _run(self) -> None:
        from radarpipe.io.recording import ADC_FILE
        from radarpipe.live.stream import Frame
        from radarpipe.timebase import now
        bpf, fps, total = self.config.bytes_per_frame, self.config.frame_rate_hz, self.recording.num_frames
        due = time.perf_counter()
        with (self.recording.path / ADC_FILE).open("rb") as f:
            while not self._stop.is_set():
                while due <= time.perf_counter() and not self._stop.is_set():
                    f.seek((self.index % total) * bpf)
                    frame = Frame(self.index, f.read(bpf), 0, now())
                    while not self._stop.is_set():
                        try:
                            self.queue.put(frame, timeout=0.2)
                            break
                        except queue.Full:
                            pass
                    self.index += 1
                    due += 1 / fps
                if time.perf_counter() - due > 1.0:              # far behind (PC busy): do not burst, resync
                    due = time.perf_counter()
                time.sleep(0.002)


def _read_h10(folder: Path) -> tuple[list[tuple[float, int, str, str]], float]:
    """(packets (t in the recording, HR, contact, RR text) inside the recording, recording length in s)."""
    from radarpipe.io.recording import Recording
    rec = Recording.load(folder)
    length = rec.num_frames / rec.config.frame_rate_hz
    rows = []
    path = folder / "h10" / "hr.csv"
    if path.exists():
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                try:
                    t, hr = float(r["radar_t_s"]), int(float(r["h10_hr_bpm"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if 0 <= t < length and hr > 0:
                    rows.append((t, hr, r.get("h10_contact") or "n/a", r.get("h10_rr_ms") or ""))
    if not rows:                                                  # no belt data in that recording: a steady 72 /min
        rows = [(float(k), 72, "n/a", "833.0") for k in range(int(length))]
    return sorted(rows), length


class DemoH10:
    """The Polar H10 service of the Recorder, simulated from the belt packets of the replayed recording."""

    DEVICE = {"name": "Polar H10 1CC77038", "address": "24:AC:AC:1C:C7:70", "serial": "1CC77038", "firmware": "5.0.0",
              "battery_pct": 100}

    def __init__(self, log, folder: Path):
        self.log, self.packets, self.length = log, *_read_h10(folder)
        self.running, self.t0 = False, 0.0
        self.attached: dict[Path, dict] = {}

    # the replay clock: the radar replay while it runs, else the belt's own
    def _t(self) -> float:
        src = PLAYER.get("source")
        return src.replay_t if src is not None else (time.perf_counter() - self.t0) % self.length

    def _recent(self, seconds: float) -> list:
        t = self._t()
        out = [p for p in self.packets if t - seconds <= p[0] <= t]
        if t < seconds:                                           # the loop point: the end of the recording before
            out = [p for p in self.packets if p[0] >= self.length - (seconds - t)] + out
        return out

    def start(self) -> None:
        self.running, self.t0 = True, time.perf_counter()
        threading.Timer(0.6, lambda: self.log(f"H10 belt: found {self.DEVICE['name']} ({self.DEVICE['address']})")).start()
        threading.Timer(1.4, lambda: self.log("H10 belt: connected, Heart Rate notifications on (link: streaming)")).start()

    def stop(self, wait_s: float = 20.0) -> None:
        self.running = False

    def ready(self) -> tuple[bool, str]:
        if not self.running:
            return False, "the H10 link is not running"
        if time.perf_counter() - self.t0 < 2.0:
            return False, "no Heart Rate packet yet (link: connecting)"
        return True, ""

    def text(self) -> str:
        ok, why = self.ready()
        if not ok:
            return f"H10 belt 1CC77038: {why}"
        recent = self._recent(3.0) or self._recent(10.0)
        hr = recent[-1][1] if recent else 72
        age = max(0.1, self._t() - recent[-1][0]) % 1.2 if recent else 0.4
        return f"H10 belt 1CC77038: H10 heart rate {hr} /min, contact yes, battery 100 %, packet {age:.1f} s ago"

    def check(self, seconds: float = 10.0, frame_clock=None) -> dict:
        recent = self._recent(seconds)
        gaps = sorted(b[0] - a[0] for a, b in zip(recent[:-1], recent[1:]))
        hrs = [p[1] for p in recent] or [72]
        age = max(0.05, self._t() - recent[-1][0]) if recent else 0.3
        out = {"seconds": seconds, "state": "streaming", "device": self.DEVICE, "packets": len(recent),
               "interval_s": {"median": gaps[len(gaps) // 2], "min": gaps[0], "max": gaps[-1]} if gaps else None,
               "pauses_longer_than_gap": sum(1 for g in gaps if g > 1.5), "h10_hr_bpm": {"min": min(hrs), "max": max(hrs)},
               "contact": ["yes"], "rr_intervals": sum(len(p[3].split()) for p in recent),
               "newest_packet_age_s": age, "anchor": {"epoch_source": "GetSystemTimePreciseAsFileTime", "bracket_s": 2e-5}}
        src = PLAYER.get("source")
        if frame_clock is not None and src is not None:
            fps = src.config.frame_rate_hz
            out["radar"] = {"frame_of_newest_packet": src.index - age * fps, "t_s_of_newest_packet": src.index / fps - age,
                            "frames_stamped": min(src.index, int(30 * fps)), "delay_above_smallest_us": {"median": 210.0}}
        return out

    def attach(self, folder: Path) -> dict:
        from radarpipe.timebase import iso, now
        folder = Path(folder)
        src = PLAYER.get("source")
        self.attached[folder] = {"first_index": 0 if src is None else 0}
        epoch = time.time()
        return {"attached": True, "what": "Polar H10 belt, Heart Rate packets (not measured by the radar)",
                "folder": "h10", "raw": "h10/raw.csv", "table": "h10/hr.csv", "sync": "h10/sync.json",
                "at": {"pc_perf_s": now(), "epoch_s": epoch, "time": iso(epoch)}, "link_when_attached": "streaming",
                "device": dict(self.DEVICE), "simulated": "DEMO: packets replayed from the recording, not a belt"}

    def detach(self, folder: Path, done=None, post_s: float = 5.0) -> None:
        timer = threading.Timer(min(post_s, 2.0), self._finish, args=(Path(folder), done))
        timer.daemon = True
        timer.start()

    def _finish(self, folder: Path, done) -> None:
        """h10/hr.csv over the whole session (the recording's packets, looped like the radar) and h10/sync.json."""
        from radarpipe.config import RadarConfig
        try:
            cfg = RadarConfig.from_file(folder / "config_used.cfg")
            frames = (folder / "adc_data.bin").stat().st_size // cfg.bytes_per_frame
            span, fps = frames / cfg.frame_rate_hz, cfg.frame_rate_hz
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            start_epoch = time.time() - span
            rows, k = [], 0
            while k * self.length < span:
                for t, hr, contact, rr in self.packets:
                    ts = t + k * self.length
                    if ts < span:
                        rows.append((ts, hr, contact, rr))
                k += 1
            rows.sort()
            h10 = folder / "h10"
            h10.mkdir(exist_ok=True)
            with open(h10 / "hr.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["packet", "pc_perf_s", "epoch_s", "time", "radar_frame", "radar_t_s", "in_recording",
                            "h10_hr_bpm", "h10_contact", "h10_rr_ms", "missing_before_s"])
                from radarpipe.timebase import iso
                for i, (ts, hr, contact, rr) in enumerate(rows):
                    w.writerow([i, f"{ts:.6f}", f"{start_epoch + ts:.6f}", iso(start_epoch + ts), f"{ts * fps:.2f}",
                                f"{ts:.4f}", 1, hr, contact, rr, ""])
            hrs = [r[1] for r in rows] or [0]
            seconds_with = len({int(r[0]) for r in rows})
            sync = {"simulated": "DEMO: packets replayed from the recording, not a belt",
                    "recording_span": {"seconds": span, "h10_packets": len(rows),
                                       "seconds_with_packets_percent": min(100.0, 100.0 * seconds_with / max(1.0, span)),
                                       "h10_hr_bpm": {"min": min(hrs), "max": max(hrs), "mean": sum(hrs) / len(hrs)},
                                       "missing_stretches": [], "link_drops": []},
                    "h10_hr": {"windows_with_a_value": int(span // 5), "windows_total": int(span // 5), "window_s": 5.0},
                    "radar": {"frames": frames, "frame_rate_hz": fps}, "session": meta.get("subject_id")}
            (h10 / "sync.json").write_text(json.dumps(sync, indent=2), encoding="utf-8")
            result = sync
        except Exception as exc:                                  # never break the window for the demo belt
            result = {"error": f"demo belt: {exc}"}
        if done is not None:
            done(result)


def _demo_window_class():
    from radarpipe.io.diagnostics import PASS, CheckResult
    from radarpipe.recorder.app import STREAM_CHECK, RecorderWindow

    def checks(stream: bool) -> list:
        time.sleep(1.2)                                          # a real check takes a few seconds
        out = [CheckResult("USB DCA1000", PASS, "FTDI channels A-D OK"),
               CheckResult("USB radar", PASS, "CLI COM4, data COM5"),
               CheckResult("Radar CLI", PASS, "COM4: xWR68xx MMW Demo 03.06.00.00, SDK 03.06.00.00, IWR6843AOP ES 2.0"),
               CheckResult("Ethernet", PASS, "192.168.33.30/24, link 1 Gbps, profile Private"),
               CheckResult("DCA1000", PASS, "alive, FPGA 2.9"),
               CheckResult("UDP receive offload", PASS, "disabled"),
               CheckResult("Network Boost", PASS, "FBNetFilter disabled")]
        if stream:
            time.sleep(1.8)
            out.append(CheckResult(STREAM_CHECK, PASS, "600 frames in 3.0 s, 0 bytes missing, 9.83 MB/s"))
        return out

    class DemoWindow(RecorderWindow):
        def _run_check(self, stream: bool = False) -> list:
            return checks(stream)

        def _reset_devices(self) -> list:
            time.sleep(1.0)
            return [CheckResult("Ports", PASS, "no other program holds COM4 / UDP 4096, 4098"),
                    CheckResult("DCA1000 FPGA", PASS, "reset, raw mode, 2 LVDS lanes"),
                    CheckResult("Radar reset", PASS, "boot banner: xWR68xx MMW Demo 03.06.00.00")] + checks(True)

        def on_private(self) -> None:
            self._device_job(self.t["private_asking"], lambda: [CheckResult("Ethernet", PASS, "profile Private")])

        def on_uro(self) -> None:
            self._device_job(self.t["uro_asking"], lambda: [CheckResult("UDP receive offload", PASS, "disabled")])

        def _boost(self) -> list:
            return [CheckResult("Network Boost", PASS, "FBNetFilter disabled and stopped")] + [
                r for r in checks(True) if r.name != "Network Boost"]

    return DemoWindow


def main(argv=None) -> int:
    from radarpipe import cli
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli._recorder_args(p)
    p.add_argument("--replay-file", type=Path, default=DEFAULT_FILE, help="recording folder played as the radar")
    p.set_defaults(builtin="5min", lang="en", out=Path("recordings/demo"), h10="on")      # --lang vi: Vietnamese
    args = p.parse_args(argv)
    if not (args.replay_file / "adc_data.bin").exists():
        print(f"no adc_data.bin in {args.replay_file}")
        return 2
    import pyqtgraph as pg
    from PyQt5 import QtCore, QtWidgets
    settings_class = QtCore.QSettings                            # the demo remembers its own window settings
    QtCore.QSettings = lambda *a, **k: settings_class("radarpipe", "recorder_demo")
    from radarpipe.recorder.app import INK_2
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    pg.setConfigOptions(antialias=False, foreground=INK_2)
    window = _demo_window_class()(args, source=lambda config: DemoSource(config, args.replay_file),
                                  h10=lambda log: DemoH10(log, args.replay_file))
    window.setWindowTitle(f"{window.windowTitle()} - DEMO (simulated radar, DCA1000 and Polar H10)")
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
