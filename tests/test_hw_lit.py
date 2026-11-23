"""scripts/hw_test_lit.py without the radar: its analysis on synthetic recordings with known answers
(tests/synthetic.py), its capture loop on prepared datagrams, and the report table.

Nothing here opens a COM port or a UDP port, and everything is written to temporary folders."""
from __future__ import annotations

from collections import deque
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.io import diagnostics
from radarpipe.io.dca1000 import DCA_IP
from radarpipe.io.radar_cli import RadarCLIError
from radarpipe.io.recording import ADC_FILE, CFG_FILE, META_FILE, Recording
from radarpipe.recorder.store import SessionStore
from tests import synthetic

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("hw_test_lit", ROOT / "scripts" / "hw_test_lit.py")
hw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hw)

LIT, OLD = hw.CFG_LIT.name, "old"            # the cfg file; the old chirp as tests.synthetic builds it
PACKET = 1456                    # payload bytes of a DCA1000 data packet


def setUpModule():
    """Whatever a test does, it cannot reach the device: the three ways to it raise."""
    for target in ("radarpipe.io.dca1000.open_data_socket", "radarpipe.io.dca1000.DCA1000", "radarpipe.io.radar_cli.RadarCLI"):
        patcher = mock.patch(target, side_effect=AssertionError("a test must not open the device"))
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


def chest(t):
    """Breathing 15 /min with +-4 mm, heart 72 /min with +-0.25 mm."""
    return 4.0 * np.sin(2 * np.pi * 0.25 * t) + 0.25 * np.sin(2 * np.pi * 1.2 * t)


def scene(cfg, frames: int, reflectors):
    """The LVDS bytes of a scene of point reflectors, 200 frames at a time: (range m, amplitude in ADC counts,
    displacement mm as a function of the time or None for one that stands still) each; noise of 20 counts
    per component."""
    for first in range(0, frames, 200):
        count, start = min(200, frames - first), first / cfg.frame_rate_hz
        cube = sum(synthetic.adc_cube(cfg, count, range_m=r, amplitude=a, noise=0.0 if k else 20.0, seed=first + k,
                                      displacement_mm=move and (lambda t, move=move: move(t + start)))
                   for k, (r, a, move) in enumerate(reflectors))
        yield synthetic.encode_2lane(cube, cfg.sample_swap == 1)


def recording(root: Path, name: str, cfg_file: str, seconds: float, reflectors, commands=None) -> Recording:
    """A recording of `scene`, as a capture would leave it (without meta.json)."""
    cfg = synthetic.config(cfg_file, 1)
    path = Path(root) / name
    path.mkdir()
    with (path / ADC_FILE).open("wb") as f:
        for block in scene(cfg, int(seconds * cfg.frame_rate_hz), reflectors):
            f.write(block)
    (path / CFG_FILE).write_text("\n".join(commands or cfg.commands) + "\n", encoding="utf-8")
    return Recording.load(path)


def datagrams(stream: bytes) -> list[bytes]:
    """The byte stream as the DCA1000 sends it: sequence number from 1, byte offset, payload."""
    return [(k + 1).to_bytes(4, "little") + offset.to_bytes(6, "little") + stream[offset:offset + PACKET]
            for k, offset in enumerate(range(0, len(stream), PACKET))]


class Datagrams:
    """A data socket that hands out prepared datagrams and is silent afterwards."""

    def __init__(self, packets=()):
        self.packets = deque((p, (DCA_IP, 1024)) if isinstance(p, bytes) else p for p in packets)
        self.closed = False

    def settimeout(self, seconds):
        pass

    def recvfrom(self, size):
        if not self.packets:
            raise socket.timeout
        return self.packets.popleft()

    def close(self):
        self.closed = True


class Device:
    """Radar and DCA1000 for the tests: what capture() opens is replaced, and a start loads the data
    socket with the frames of `reflectors` for exactly the commands it was sent - or fails, for the
    starts numbered in `fail`. Enter is pressed for every prompt (`answers` are typed first).

    A stream that is not whole: every packet that touches a frame f with lost(f) is dropped, and
    only the first `packets` datagrams of a start arrive (the demo stopped). receive() then waits
    0.3 s for a first packet and 0.05 s after the last one instead of 5 s and 2 s."""

    def __init__(self, reflectors, fail=(), answers=(), lost=None, packets=None):
        self.reflectors, self.fail, self.answers = reflectors, fail, list(answers)
        self.lost, self.packets = lost, packets
        self.sockets, self.sent, self.prompts = [], [], []
        self.cli, self.dca = mock.MagicMock(), mock.MagicMock()
        self.cli.__enter__.return_value, self.dca.__enter__.return_value = self.cli, self.dca

    def open_socket(self):
        self.sockets.append(Datagrams())
        return self.sockets[-1]

    def start_stream(self, dca, cli, sock, commands, options, log):
        self.sent.append((list(commands), options.cli_port, options.packet_delay_us))
        if len(self.sent) in self.fail:
            raise RadarCLIError("sensorStart did not complete:\nsensorStart")
        cfg = RadarConfig.from_commands(commands)
        sent, bpf = datagrams(b"".join(scene(cfg, cfg.num_frames, self.reflectors))), cfg.bytes_per_frame
        if self.lost:
            sent = [p for k, p in enumerate(sent) if not any(map(self.lost, {k * PACKET // bpf, ((k + 1) * PACKET - 1) // bpf}))]
        sock.packets.extend((p, (DCA_IP, 1024)) for p in sent[:self.packets])
        log("Radar firmware: simulated")
        return "simulated"

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else ""

    def __enter__(self):
        self.stack = contextlib.ExitStack()
        for target, new in (("radarpipe.io.dca1000.open_data_socket", self.open_socket),
                            ("radarpipe.io.capture.start_stream", self.start_stream), ("builtins.input", self.ask),
                            ("radarpipe.io.dca1000.DCA1000", lambda: self.dca),
                            ("radarpipe.io.radar_cli.RadarCLI", lambda port: self.cli)):
            self.stack.enter_context(mock.patch(target, new))
        self.stack.enter_context(mock.patch.object(hw, "recorder_processes", return_value=[]))
        if self.lost or self.packets is not None:
            self.stack.enter_context(mock.patch.object(hw.receive, "__defaults__", (0.3, 0.05, 1.0)))
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def profiles(self) -> list[str]:
        """The profileCfg line of every start."""
        return [next(c for c in commands if c.startswith("profileCfg")) for commands, _, _ in self.sent]


class Folders(unittest.TestCase):
    """A temporary folder per test, no board calibration in force, and `run` = the script's command line."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        calibration.use(None)
        self.addCleanup(calibration.use, None)

    def run_script(self, *arguments) -> tuple[int, str, dict | None]:
        """(exit code, what was printed, the result file written by this call)."""
        results, before = self.tmp / "results", set((self.tmp / "results").glob("*.json"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = hw.main([str(a) for a in arguments] + ["--results", str(results), "--recordings", str(self.tmp / "captures"),
                                                          "--calibration", str(self.tmp / "calibration.json")])
        new = sorted(set(results.glob("*.json")) - before)
        return code, out.getvalue(), json.loads(new[-1].read_text(encoding="utf-8")) if new else None


class GuardTest(Folders):
    def test_cfg_files_are_the_frozen_ones_and_a_changed_copy_is_refused(self):
        hw.guard(hw.CFG_LIT, rows=[])                                # the file in configs/ as it is now
        changed = self.tmp / LIT
        changed.write_text(hw.CFG_LIT.read_text(encoding="utf-8").replace(" 158\n", " 168\n"), encoding="utf-8")
        with self.assertRaises(hw.Refused) as ctx:
            hw.guard(changed, rows=[])
        self.assertIn("was changed", str(ctx.exception))

    def test_a_running_recorder_is_refused(self):
        python = r'"D:\miniconda\envs\ncs2\python.exe" -X utf8 -m radarpipe '
        others = [{"ProcessId": 11, "CommandLine": python + "process recordings\\x --pipeline vitals"},
                  {"ProcessId": 12, "CommandLine": r"C:\Windows\system32\cmd.exe /c RadarBPRecorder.bat"},
                  {"ProcessId": 13, "CommandLine": None}]
        hw.guard(hw.CFG_LIT, rows=others)
        for line in (python + "recorder", python + "recorder --replay recordings\\sessions\\x", "radarpipe.exe recorder --lang vi"):
            with self.assertRaises(hw.Refused) as ctx:
                hw.guard(hw.CFG_LIT, rows=others + [{"ProcessId": 14, "CommandLine": line}])
            self.assertIn("pid 14", str(ctx.exception))
        self.assertEqual(hw.recorder_processes([{"ProcessId": os.getpid(), "CommandLine": python + "recorder"}]), [])

    def test_process_list_with_non_ascii_names_is_read_and_one_that_cannot_be_read_is_refused(self):
        """PowerShell's answer as bytes through io.diagnostics._powershell_json; PowerShell itself is not started."""
        rows = [{"ProcessId": 21, "CommandLine": 'WINWORD.EXE "D:\\Báo cáo huyết áp.docx"'},
                {"ProcessId": 22, "CommandLine": "python.exe -X utf8 -m radarpipe recorder"}]
        text = json.dumps(rows, ensure_ascii=False)
        answers = {"UTF-8": text.encode("utf-8"), "UTF-8 after a BOM": b"\xef\xbb\xbf" + text.encode("utf-8"),
                   "code page 437": text.encode("cp437", errors="replace")}         # á is the byte 0xA0 there: not UTF-8
        self.assertIn(b"\xa0", answers["code page 437"])
        for name, stdout in answers.items():
            with mock.patch.object(diagnostics.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout, b"")) as run:
                self.assertEqual(hw.recorder_processes(), ["pid 22: python.exe -X utf8 -m radarpipe recorder"], name)
                read = diagnostics._powershell_json("Get-Something")
            self.assertEqual(read[0]["CommandLine"] == rows[0]["CommandLine"], name != "code page 437", name)
            self.assertNotIn("text", run.call_args.kwargs)                         # bytes are taken, decoded by the function
            self.assertIn("Get-Something | ConvertTo-Json", run.call_args.args[0][-1])
        one = subprocess.CompletedProcess([], 0, json.dumps(rows[0]).encode("utf-8"), b"")
        with mock.patch.object(diagnostics.subprocess, "run", return_value=one):
            self.assertEqual(diagnostics._powershell_json("x"), [rows[0]])         # a single object -> a list of one
        failures = {"no output at all": {"return_value": subprocess.CompletedProcess([], 1, None, None)},
                    "blank output": {"return_value": subprocess.CompletedProcess([], 0, b" \r\n", b"")},
                    "not JSON": {"return_value": subprocess.CompletedProcess([], 0, b"Get-CimInstance : Access denied", b"")},
                    "timed out": {"side_effect": subprocess.TimeoutExpired("powershell", 30)},
                    "no PowerShell": {"side_effect": FileNotFoundError(2, "The system cannot find the file specified")}}
        for name, how in failures.items():
            with mock.patch.object(diagnostics.subprocess, "run", **how):
                if "return_value" in how and "JSON" not in name:
                    self.assertEqual(diagnostics._powershell_json("x"), [], name)   # as before for "printed nothing"
                with self.assertRaises(hw.Refused):
                    hw.recorder_processes()
                code, text, result = self.run_script("h2")
            self.assertEqual((code, result), (2, None), name)
            self.assertIn("REFUSED: the list of running programs could not be read", text, name)
            self.assertFalse((self.tmp / "captures").exists(), name)

    def test_command_hash_is_the_one_sessions_store_and_rx_gain_stays_in_memory(self):
        before = sorted(p.name for p in hw.CFG_LIT.parent.iterdir())
        lit, old = (synthetic.config(name, 0) for name in (LIT, OLD))
        self.assertEqual(hw.config_sha256(old), "715ea60b4bc14772f4cc1f1b42f332d7317d0c3c3b5c25c7d31beff89faad2f8")  # meta.json
        self.assertEqual([hw.cfg_name(c) for c in (lit, old)], ["new", "old"])                     # of the 2026-10-05 sessions
        louder = hw.with_rx_gain(lit, 168)
        self.assertEqual((hw.rx_gain(lit), hw.rx_gain(louder), hw.rx_gain(louder) & 63), (158, 168, 40))
        self.assertEqual(hw.cfg_name(louder), "other")
        self.assertEqual((louder.bytes_per_frame, louder.range_resolution_m), (lit.bytes_per_frame, lit.range_resolution_m))
        self.assertIn("profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 168", louder.capture_commands(10))
        self.assertEqual(sorted(p.name for p in hw.CFG_LIT.parent.iterdir()), before)
        hw.guard(hw.CFG_LIT, rows=[])


class CaptureTest(Folders):
    """The capture loop and H1 / H2 on datagrams instead of a DCA1000."""

    def setUp(self):
        super().setUp()
        self.cfg = synthetic.config(LIT, 20)
        self.bpf = self.cfg.bytes_per_frame
        self.stream = np.random.default_rng(0).integers(1, 255, 20 * self.bpf, dtype=np.uint8).tobytes()   # no zero byte

    def test_lost_repeated_and_reordered_packets_are_counted(self):
        packets = datagrams(self.stream)
        self.assertEqual(len(packets), 676)
        packets[200], packets[201] = packets[201], packets[200]                # out of order
        kept = [p for k, p in enumerate(packets) if k != 100 and not 340 <= k <= 410]     # 72 packets lost
        kept.insert(50, kept[50])                                               # one packet twice
        kept.insert(10, (b"\0" * 110, ("192.168.33.99", 1024)))                 # a datagram that is not from the DCA1000
        (self.tmp / "rec").mkdir()
        stats = hw.receive(Datagrams(kept), self.cfg, 20, self.tmp / "rec" / ADC_FILE, idle_s=0.05)
        rec = hw.finish(self.tmp / "rec", self.cfg, list(self.cfg.commands), stats)
        expected = bytearray(self.stream)                                       # what never came is zeros in the file
        expected[100 * PACKET:101 * PACKET] = bytes(PACKET)                     # inside frame 2
        expected[340 * PACKET:411 * PACKET] = bytes(71 * PACKET)                # frames 10, 11 and 12
        self.assertEqual((rec.path / ADC_FILE).read_bytes(), bytes(expected))
        for key, value in {"frames_requested": 20, "frames_complete": 20, "frames_ok": 16, "frames_lossy": 4,
                           "frames_skipped": 0, "bytes_expected": 20 * self.bpf, "bytes_missing": 72 * PACKET,
                           "packets": 605, "first_sequence": 1, "last_sequence": 676, "packets_lost": 72,
                           "packets_repeated": 1, "packets_out_of_order": 1, "rejected_packets": 1}.items():
            self.assertEqual(rec.meta[key], value, key)
        self.assertAlmostEqual(rec.meta["needed_mb_s"], 9.83, places=2)
        self.assertGreater(rec.meta["disk_mb_s"], 0)
        lost = hw.loss_numbers(rec)
        self.assertEqual((lost["frames_ok"], lost["frames_lost"], lost["packets_lost"], lost["bytes_missing"]),
                         (16, 4, 72, 72 * PACKET))
        self.assertAlmostEqual(lost["loss_percent"], 20.0)
        self.assertTrue(lost["counted_per_frame"])

    def test_a_stream_that_ends_early_or_never_starts(self):
        (self.tmp / "short").mkdir()
        short = hw.receive(Datagrams(datagrams(self.stream)[:-3]), self.cfg, 20, self.tmp / "short" / ADC_FILE, idle_s=0.05)
        self.assertEqual((short["frames_ok"], short["frames_complete"], short["packets_lost"]), (19, 19, 0))
        self.assertEqual(short["bytes_missing"], self.bpf)                      # the last frame never became whole
        (self.tmp / "none").mkdir()
        none = hw.receive(Datagrams([]), self.cfg, 20, self.tmp / "none" / ADC_FILE, wait_s=0.05)
        self.assertEqual((none["frames_ok"], none["packets"], none["first_packet_s"], none["disk_mb_s"]), (0, 0, None, None))
        rec = hw.finish(self.tmp / "none", self.cfg, list(self.cfg.commands), none)
        self.assertFalse(hw.start_numbers(rec)["delivered"])
        self.assertEqual(hw.loss_numbers(rec)["loss_percent"], 100.0)

    def counted(self, name: str, ok: int, packets_lost: int, requested: int = 12_000, cfg_file: str = LIT) -> Path:
        """A capture folder of 12 000 requested frames that holds only the counts (no 590 MB of samples)."""
        path = self.tmp / name
        path.mkdir()
        (path / ADC_FILE).write_bytes(b"")
        cfg = synthetic.config(cfg_file, requested)
        hw.finish(path, cfg, list(cfg.commands), {"frames_requested": requested, "frames_ok": ok, "packets": 405_099 - packets_lost,
                                                 "packets_lost": packets_lost, "bytes_missing": packets_lost * PACKET,
                                                 "file_mb_s": 9.81, "disk_mb_s": 240.0, "longest_write_ms": 31.0})
        return path

    def session(self, name: str, cfg_file: str, frames: int = 12_018, damaged=(), skipped=()) -> Path:
        """A Recorder session as recorder.store writes it, without the samples: `damaged` frames lost
        a packet, `skipped` ones never came. The first 18 frames come in one burst, as in the sessions
        of 2026-10-05, so that frames_expected (by the PC clock) is 18 below the frames received."""
        cfg = synthetic.config(cfg_file, 0)
        store = SessionStore(self.tmp, name, cfg, {"subject": "test"}, [])
        for k in sorted(set(range(frames)) - set(skipped)):
            store.write_frame(hw.Frame(k, b"", PACKET if k in damaged else 0), 1000.0 + max(k - 18, 0) / cfg.frame_rate_hz)
        store.close()
        return store.path

    def test_h2_passes_at_one_frame_in_a_thousand_and_says_so_when_it_fails(self):
        good = [self.counted(f"good{k}", ok, lost) for k, (ok, lost) in enumerate(((12_000, 0), (11_995, 5), (11_988, 14)))]
        code, text, result = self.run_script("h2", "--replay", *good)
        self.assertEqual((code, result["passed"], result["mode"]), (0, True, "replay"))
        self.assertEqual([r["frames_lost"] for r in result["runs"]], [0, 5, 12])
        self.assertAlmostEqual(result["runs"][2]["loss_percent"], 0.1)
        self.assertIn("lost by DCA1000 sequence number 14", text)
        self.assertIn("needed 9.83 MB/s", text)
        self.assertNotIn("do NOT record people", text)
        self.assertEqual(result["cfg_sha256"], hw.CFG_SHA256[LIT])
        code, text, result = self.run_script("h2", "--replay", *good[:2], self.counted("bad", 11_987, 15))
        self.assertEqual((code, result["passed"]), (1, False))
        self.assertIn("do NOT record people", text)
        code, text, result = self.run_script("h2", "--replay", *good[:2])       # two runs are not the three of the spec
        self.assertEqual((code, result["passed"]), (1, False))

    def test_h2_replay_of_recorder_sessions_counts_damaged_and_skipped_frames(self):
        clean = [self.session(f"clean{k}", LIT) for k in range(2)]
        early = self.session("early", LIT, damaged=range(10))                   # the first frames of the session
        meta = Recording.load(early).meta
        self.assertEqual((meta["frames_received"], meta["frames_expected"], meta["lossy_frames"]), (12_018, 12_000, 10))
        code, text, result = self.run_script("h2", "--replay", *clean, early)
        self.assertEqual((code, result["passed"]), (0, True))
        self.assertEqual([(r["frames_ok"], r["frames_requested"], r["frames_lost"]) for r in result["runs"]],
                         [(12_018, 12_018, 0)] * 2 + [(12_008, 12_018, 10)])     # against the PC clock: 12008 of 12000, 0 lost
        self.assertIn("lost 10 = 0.083 % (damaged 10, skipped 0)", text)
        holes = self.session("holes", LIT, damaged=range(5), skipped=range(6_000, 6_008))     # 13 of 12 018 = 0.108 %
        code, text, result = self.run_script("h2", "--replay", *clean, holes)
        self.assertEqual((code, result["passed"]), (1, False))
        r = result["runs"][2]
        self.assertEqual((r["frames_ok"], r["frames_lost"], r["frames_damaged"], r["frames_skipped"], r["gaps"]), (12_005, 13, 5, 8, 1))
        self.assertEqual(r["bytes_missing"], 5 * PACKET + 8 * synthetic.config(LIT, 0).bytes_per_frame)
        self.assertIn("lost 13 = 0.108 % (damaged 5, skipped 8)", text)
        self.assertIn("do NOT record people", text)

    def test_a_replay_names_the_cfg_of_its_recordings_and_another_cfg_gives_no_verdict(self):
        old = [self.session(f"old{k}", OLD) for k in range(3)]                  # clean, long enough: a PASS before
        code, text, result = self.run_script("h2", "--replay", *old)
        self.assertEqual((code, result["passed"], result["mode"]), (0, None, "replay"))
        self.assertEqual((result["cfg"], result["cfg_sha256"], result["config_sha256"]),
                         (hw.OLD_CHIRP, None, "715ea60b4bc14772f4cc1f1b42f332d7317d0c3c3b5c25c7d31beff89faad2f8"))
        self.assertTrue(result["summary"].startswith("128 samples"))
        self.assertEqual([(m["recording"], m["cfg"]) for m in result["recorded_with"]], [(str(p), hw.OLD_CHIRP) for p in old])
        self.assertTrue(result["row"].startswith(f"NOT {LIT} (recorded with {hw.OLD_CHIRP}), numbers only: 12018/12018 (0.000 %"))
        self.assertIn(f"old0: recorded with {hw.OLD_CHIRP} (commands sha256 715ea60b4bc1; 128 samples", text)
        self.assertIn("neither PASS nor FAIL of the new cfg", text)
        self.assertIn("H2: numbers only", text)
        code, table, _ = self.run_script("report")
        self.assertTrue(table.splitlines()[5].startswith(f"| H2 | replay | NOT {LIT}"))
        self.assertTrue(table.splitlines()[5].endswith("| numbers only |"))
        code, text, result = self.run_script("h2", "--replay", self.session("lit", LIT), *old[:2])
        self.assertEqual((result["passed"], result["cfg"], result["config_sha256"]), (None, "several: see recorded_with", None))
        self.assertEqual([m["cfg"] for m in result["recorded_with"]], [f"configs/{LIT}"] + [hw.OLD_CHIRP] * 2)
        starts = [self.counted(f"start{k}", 400, 0, requested=400, cfg_file=OLD) for k in range(5)]
        code, text, result = self.run_script("h1", "--replay", *starts)
        self.assertEqual((code, result["passed"], result["starts_with_frames"], result["cfg"]), (0, None, 5, hw.OLD_CHIRP))

    def test_h1_needs_nearly_all_frames_of_every_start(self):
        """A demo that stops soon after sensorStart still delivers whole frames: that is not a good start."""
        with Device([(0.45, 2000.0, None)], packets=100) as device:             # 100 of 338 packets: 2 whole frames of 10
            code, text, result = self.run_script("h1", "--seconds", 0.05)
        self.assertEqual((code, result["passed"], result["starts_with_frames"]), (1, False, 0))
        self.assertEqual([(r["frames_ok"], r["frames_requested"], r["delivered"]) for r in result["runs"]], [(2, 10, False)] * 5)
        self.assertIn("start 5: TOO FEW FRAMES 2/10", text)
        self.assertTrue(result["row"].startswith("0/5 starts delivered >= 95 % of their frames (whole frames 2/10, 2/10, 2/10, "))
        self.assertEqual(device.dca.stop_record.call_count, 5)
        whole = [self.counted(f"start{k}", 400, 0, requested=400) for k in range(4)]
        code, text, result = self.run_script("h1", "--replay", *whole, self.counted("at", 380, 20, requested=400))
        self.assertEqual((code, result["passed"], result["starts_with_frames"]), (0, True, 5))        # 95 % of 400 frames
        code, text, result = self.run_script("h1", "--replay", *whole, self.counted("below", 379, 21, requested=400))
        self.assertEqual((code, result["passed"], result["starts_with_frames"]), (1, False, 4))
        self.assertIn("start 5: TOO FEW FRAMES 379/400", text)

    def test_a_capture_without_a_whole_frame_ends_h3_to_h6_with_no_result(self):
        tests = {"h3": [], "h4": [], "h5": ["--pr", 70], "h6": ["--distance", 1.0]}
        with Device([(0.45, 2000.0, chest)], lost=lambda frame: True) as device:      # the radar starts, no packet comes
            for test, more in tests.items():
                code, text, result = self.run_script(test, "--seconds", 0.25, *more)
                self.assertEqual((code, result), (2, None), test)
                self.assertIn("NO RESULT: NoFrames", text, test)
                self.assertIn("no whole frame to analyse (frames 0/50 whole", text, test)
                self.assertIn("radarpipe check", text, test)
        self.assertEqual(len(device.sent), 4)                                   # H4 and H5 end after their first capture
        self.assertEqual(device.dca.stop_record.call_count, 4)
        with Device([(0.40, 2000.0, chest)], lost=lambda frame: frame % 2 == 0):      # every frame lost a packet or more
            code, text, result = self.run_script("h4", "--seconds", 0.25)
        self.assertEqual((code, result), (2, None))
        self.assertIn("frames 0/50 whole", text)
        empty, zeros = (recording(self.tmp, name, LIT, 0, []) for name in ("empty", "zeros"))
        (zeros.path / ADC_FILE).write_bytes(bytes(10 * zeros.config.bytes_per_frame))       # ten frames of which no byte came
        for test, more in tests.items():
            for rec in (empty, zeros):
                code, text, result = self.run_script(test, "--replay", rec.path, *more)
                self.assertEqual((code, result), (2, None), (test, rec.path.name))
                self.assertIn("NO RESULT: NoFrames", text)
                self.assertNotIn("radarpipe check", text)
        self.assertIn("every 16-bit word of the 10 frames is zero", text)
        short = recording(self.tmp, "short", LIT, 1.01, [(0.45, 2000.0, chest), (1.00, 2000.0, chest)])     # a stream that
        for test in ("h5", "h6"):                                               # ended in the second that is left out
            code, text, result = self.run_script(test, "--replay", short.path, *tests[test])
            self.assertEqual((code, result), (2, None), test)
            self.assertIn("NO RESULT: NoFrames", text, test)
            self.assertIn("202 frames, too few after the first 1 s", text, test)
        self.assertFalse((self.tmp / "calibration.json").exists())

    def test_a_lossy_capture_carries_its_loss_and_gives_no_pass(self):
        """H3 to H6 on a device that loses frames 50-54 of every hundred and the packets these share with their neighbours."""
        gone = lambda frame: frame % 100 in range(50, 55)
        with Device([(0.45, 2000.0, None)], lost=gone):
            code, text, h3 = self.run_script("h3", "--seconds", 1)
        own, meta = h3["capture"], Recording.load(h3["recordings"][0]).meta
        self.assertEqual((code, h3["passed"], h3["bin_ok"], h3["range_ok"]), (0, None, True, True))     # the numbers hold, no PASS
        self.assertEqual((own["frames_requested"], own["frames_ok"], own["frames_lost"], own["lossy"]), (200, 186, 14, True))
        self.assertEqual((own["bytes_missing"], own["packets_lost"]), (meta["bytes_missing"], meta["packets_lost"]))
        self.assertGreater(own["packets_lost"], 300)
        self.assertIn(f"frames 186/200 whole, lost 14 = 7.000 %; packets lost by DCA1000 sequence number {own['packets_lost']}; "
                      f"bytes missing {own['bytes_missing']}", text)
        self.assertIn("LOSSY CAPTURE: more than 0.1 % of its frames lost", text)
        self.assertIn("H3: numbers only", text)
        self.assertTrue(h3["row"].startswith("LOSSY CAPTURE (capture 1 lost 7.000 % of its frames; limit 0.1 %): peak bin 10 "))
        with Device([(0.40, 2000.0, chest)], lost=gone):
            code, text, h4 = self.run_script("h4", "--seconds", 0.5)
        self.assertEqual((code, h4["passed"]), (0, None))
        self.assertEqual([(r["capture"]["frames_ok"], r["capture"]["lossy"], r["clipped"]) for r in h4["runs"]], [(93, True, 0)] * 2)
        self.assertTrue(h4["row"].startswith("LOSSY CAPTURE (capture 1 lost 7.000 % of its frames; capture 2 lost 7.000 % "))
        with Device([(0.45, 2000.0, chest)], lost=gone):
            code, text, h5 = self.run_script("h5", "--seconds", 2, "--pr", 72)
        self.assertEqual((code, h5["passed"]), (0, None))
        self.assertEqual([(r["capture"]["frames_ok"], r["capture"]["frames_requested"]) for r in h5["runs"]], [(372, 400)] * 4)
        self.assertEqual(text.count("LOSSY CAPTURE: more than 0.1 % of its frames lost"), 4)
        self.assertTrue(h5["row"].startswith("LOSSY CAPTURE (capture 1 lost 7.000 % of its frames; capture 2 "))
        with Device([(1.00, 2000.0, chest)], lost=gone):
            code, text, h6 = self.run_script("h6", "--seconds", 3, "--distance", 1.0)
        self.assertEqual((code, h6["passed"], h6["target_ok"], h6["calibration_file"]), (1, False, True, None))
        self.assertEqual((h6["capture"]["frames_ok"], h6["capture"]["lossy"]), (559, True))      # frame 455 begins with a packet
        self.assertIn("NOT saved: the capture lost more than 0.1 % of its frames", text)
        self.assertFalse((self.tmp / "calibration.json").exists())
        code, table, _ = self.run_script("report")
        rows = [line.split("|") for line in table.splitlines()[6:10]]           # H3 to H6
        self.assertEqual([row[4].strip() for row in rows], ["numbers only"] * 3 + ["FAIL"])
        self.assertTrue(all(row[3].strip().startswith("LOSSY CAPTURE (") for row in rows))

    def test_h1_on_a_simulated_device_counts_the_starts_and_keeps_the_error(self):
        """The wiring of capture(): bring-up, receive, sensorStop and STOP_RECORD also after a failed start."""
        plate = [(0.45, 2000.0, None)]
        with Device(plate, fail=(3,)) as device:
            code, text, result = self.run_script("h1", "--seconds", "0.05", "--port", "COM7")
        self.assertEqual((code, result["passed"], result["mode"]), (1, False, "live"))
        self.assertEqual((result["starts"], result["starts_with_frames"]), (5, 4))
        self.assertEqual([r["frames_ok"] for r in result["runs"]], [10, 10, 0, 10, 10])
        self.assertIn("RadarCLIError: sensorStart did not complete", result["runs"][2]["error"])
        self.assertIn("start 3: NO FRAMES", text)
        for commands, port, delay in device.sent:
            self.assertIn("frameCfg 0 2 4 10 5 1 0", commands)
            self.assertEqual((commands[-1], port, delay), ("sensorStart", "COM7", 25))
        self.assertEqual(device.cli.send.call_args_list, [mock.call("sensorStop", 0.5)] * 5)
        self.assertEqual(device.dca.stop_record.call_count, 5)
        self.assertTrue(len(device.sockets) == 5 and all(s.closed for s in device.sockets))
        folders = sorted((self.tmp / "captures").iterdir())
        self.assertEqual(len(folders), 4)                                       # the failed start left no folder
        self.assertEqual(result["recordings"], [str(p) for p in folders])
        rec = Recording.load(folders[0])
        self.assertEqual((rec.num_frames, rec.meta["frames_ok"], rec.meta["firmware"]), (10, 10, "simulated"))
        self.assertEqual((rec.meta["packets"], rec.meta["packets_lost"], rec.meta["bytes_missing"]), (338, 0, 0))
        self.assertEqual((rec.path / ADC_FILE).read_bytes(), b"".join(scene(rec.config, 10, plate)))
        code, text, again = self.run_script("h1", "--replay", *folders, folders[0])      # the same numbers from the folders
        self.assertEqual((code, again["passed"], again["starts_with_frames"], again["mode"]), (0, True, 5, "replay"))

    def test_h2_to_h6_capture_what_they_analyse_on_a_simulated_device(self):
        """Every test once as the operator runs it (short captures): prompts, the cfg that is sent, the folders."""
        with Device([(0.45, 2000.0, None)]) as device:
            code, text, h2 = self.run_script("h2", "--seconds", 0.05)
            self.assertEqual((code, h2["passed"], [r["frames_ok"] for r in h2["runs"]]), (1, False, [10, 10, 10]))
            self.assertIn("not the 3 runs of 12000 frames", text)               # the numbers are there, a PASS is not
            code, text, h3 = self.run_script("h3", "--seconds", 0.5)
            self.assertEqual((code, h3["passed"], h3["peak_bin"], h3["frames"]), (0, True, 10, 100))
            self.assertIn("0.450 m", device.prompts[-1])
            own = h3["capture"]                                                 # what the capture of the test itself lost
            self.assertEqual((own["frames_ok"], own["frames_requested"], own["frames_lost"], own["bytes_missing"],
                              own["packets_lost"], own["lossy"]), (100, 100, 0, 0, 0, False))
            self.assertIn("frames 100/100 whole, lost 0 = 0.000 %; packets lost by DCA1000 sequence number 0; bytes missing 0", text)
            self.assertEqual([m["cfg"] for m in h3["recorded_with"]], [f"configs/{LIT}"])
        with Device([(0.40, 2000.0, chest)]) as device:
            code, text, h4 = self.run_script("h4", "--seconds", 0.1)
            self.assertEqual((code, h4["passed"], [r["rx_gain_db"] for r in h4["runs"]]), (0, True, [30, 40]))
            self.assertEqual([p.split()[-1] for p in device.profiles()], ["158", "168"])
            self.assertEqual([(r["cfg"], r["capture"]["frames_ok"], r["capture"]["lossy"]) for r in h4["runs"]],
                             [("new", 20, False), ("other", 20, False)])
            self.assertEqual(hw.sha256_file(hw.CFG_LIT), hw.CFG_SHA256[LIT])     # 40 dB went out from memory only
            self.assertEqual(Recording.load(h4["recordings"][1]).config.commands[7][-3:], "168")
        with Device([(0.45, 2000.0, chest)], answers=["70", "", "x", "68"]) as device:
            code, text, h5 = self.run_script("h5", "--seconds", 2)
            self.assertEqual((code, h5["passed"]), (0, None))
            self.assertEqual([(r["cfg"], r["bin"], r["pr_bpm"], r["frames"]) for r in h5["runs"]],
                             [("old", 10, 70, 400), ("new", 10, 70, 400), ("old", 10, 68, 400), ("new", 10, 68, 400)])
            self.assertEqual([p.split()[10] for p in device.profiles()], ["128", "256", "128", "256"])
            self.assertEqual(len(device.prompts), 5)                            # "x" is not a pulse rate: asked again
            self.assertAlmostEqual(h5["mean"]["new_minus_old"]["snr_whole_db"], 3.2, delta=0.7)
            self.assertEqual([r["hr_bpm"] for r in h5["runs"]], [None] * 4)     # 2 s are too short for a heart rate
            self.assertEqual([(r["capture"]["frames_ok"], r["capture"]["lossy"]) for r in h5["runs"]], [(400, False)] * 4)
            self.assertEqual([m["cfg"] for m in h5["recorded_with"]], [hw.OLD_CHIRP, f"configs/{LIT}"] * 2)
            self.assertEqual(h5["cfg"], f"configs/{LIT}")                       # a live result is one of the new cfg
        with Device([(1.00, 2000.0, chest)]) as device:
            code, text, h6 = self.run_script("h6", "--seconds", 3, "--distance", 1.0)
            self.assertEqual((code, h6["passed"], h6["target_bin"]), (0, True, 22))
            self.assertEqual((h6["capture"]["frames_ok"], h6["capture"]["frames_requested"], h6["capture"]["lossy"]), (600, 600, False))
            self.assertTrue((self.tmp / "calibration.json").exists())
        self.assertEqual(len(list((self.tmp / "captures").iterdir())), 3 + 1 + 2 + 4 + 1)
        code, text, _ = self.run_script("report")
        self.assertEqual([line.split("|")[2].strip() for line in text.splitlines()[4:]], ["not run"] + ["live"] * 5 + ["not run"] * 2)

    def test_a_running_recorder_stops_a_test_before_anything_is_opened(self):
        line = "python.exe -m radarpipe recorder"
        with mock.patch.object(hw, "recorder_processes", return_value=[f"pid 9: {line}"]):
            code, text, result = self.run_script("h2")
        self.assertEqual((code, result), (2, None))
        self.assertIn("REFUSED", text)
        self.assertFalse((self.tmp / "captures").exists())


class AnalysisTest(Folders):
    def test_h3_reflector_at_45_cm_and_the_range_bias_of_the_calibration(self):
        # the TX leakage as on the board: far stronger than the plate, its skirt on bin 3 still is
        plate = recording(self.tmp, "plate", LIT, 0.5, [(0.45, 2000.0, None), (0.08, 20000.0, None), (1.80, 900.0, None)])
        r = hw.static_reflection(plate, 0.45)
        self.assertEqual(r["next_peaks"][0]["bin"], 40)                        # the wall behind, 6.9 dB weaker
        self.assertAlmostEqual(r["next_peaks"][0]["db_below_peak"], 20 * np.log10(2000 / 900), delta=0.5)
        self.assertEqual((r["peak_bin"], r["expected_bin"], r["ignored_bins"]), (10, 10, [0, 2]))
        self.assertAlmostEqual(r["fine_range_m"], 0.45, delta=0.002)
        self.assertAlmostEqual(r["peak_dbfs"], 20 * np.log10(2000 / 32768), delta=0.5)
        code, text, result = self.run_script("h3", "--replay", plate.path, "--distance", 0.45)
        self.assertEqual((code, result["passed"], result["calibration"]["file"]), (0, True, None))
        self.assertIn("bins 0-2 ignored", text)
        far = recording(self.tmp, "far", LIT, 0.5, [(0.48, 2000.0, None)])     # a board that reads 3 cm too far
        code, text, result = self.run_script("h3", "--replay", far.path, "--distance", 0.45)
        self.assertEqual((code, result["passed"], result["bin_ok"], result["range_ok"]), (1, False, True, False))
        self.assertAlmostEqual(result["fine_minus_laser_m"], 0.03, delta=0.002)
        calibration.Calibration(range_bias_m=0.03, note="test").save(self.tmp / "calibration.json")
        code, text, result = self.run_script("h3", "--replay", far.path, "--distance", 0.45)
        self.assertEqual((code, result["passed"], result["range_bias_m"]), (0, True, 0.03))
        self.assertAlmostEqual(result["fine_range_m"], 0.45, delta=0.002)
        self.assertFalse(result["calibration"]["from_h6_of_new_cfg"])           # no H6 result names this file
        self.assertIn("NOT the file that the newest H6 result with a saved calibration wrote", text)

    def test_h3_and_h4_replay_of_an_old_cfg_recording_give_numbers_and_no_verdict(self):
        plate = recording(self.tmp, "old_plate", OLD, 0.5, [(0.45, 2000.0, None)])
        code, text, result = self.run_script("h3", "--replay", plate.path, "--distance", 0.45)
        self.assertEqual((code, result["passed"], result["bin_ok"], result["range_ok"]), (0, None, True, True))    # a PASS before
        self.assertEqual((result["cfg"], result["cfg_sha256"], result["config_sha256"]),
                         (hw.OLD_CHIRP, None, hw.config_sha256(plate.config)))
        self.assertTrue(result["summary"].startswith("128 samples"))
        self.assertTrue(result["row"].startswith(f"NOT {LIT} (recorded with {hw.OLD_CHIRP}), numbers only: peak bin 10 "))
        self.assertIn(f"recorded with {hw.OLD_CHIRP} (commands sha256 715ea60b4bc1", text)
        self.assertIn("H3: numbers only", text)
        person = recording(self.tmp, "old_person", OLD, 0.1, [(0.40, 2000.0, chest)])
        code, text, result = self.run_script("h4", "--replay", person.path)
        self.assertEqual((code, result["passed"]), (0, None))
        self.assertEqual([(r["cfg"], r["rx_gain_db"], r["clipped"]) for r in result["runs"]], [("old", 30, 0)])
        self.assertTrue(result["row"].startswith(f"NOT {LIT} (recorded with {hw.OLD_CHIRP}), numbers only: 30 dB: peak "))
        raw = np.fromfile(person.path / ADC_FILE, dtype="<i2")
        raw[1000] = 32767                                                       # a clipped word in it: still no FAIL of the new cfg
        raw.tofile(person.path / ADC_FILE)
        code, text, result = self.run_script("h4", "--replay", person.path)
        self.assertEqual((code, result["passed"], result["runs"][0]["clipped"]), (0, None, 1))
        code, table, _ = self.run_script("report")
        self.assertEqual([line.split("|")[4].strip() for line in table.splitlines()[6:8]], ["numbers only"] * 2)

    def test_what_a_test_may_claim_and_where_a_capture_counts_as_lossy(self):
        lossy, clean = {"lossy": True, "loss_percent": 0.108}, {"lossy": False, "loss_percent": 0.1}
        marked = "LOSSY CAPTURE (capture 2 lost 0.108 % of its frames; limit 0.1 %): row"
        self.assertEqual(hw._verdict(True, "row", ["new"], [clean]), (True, "row"))
        self.assertEqual(hw._verdict(True, "row", ["new"], [clean, lossy]), (None, marked))
        self.assertEqual(hw._verdict(False, "row", ["new"], [clean, lossy]), (False, marked))     # what failed stays failed
        self.assertEqual(hw._verdict(None, "row", [], [clean, lossy]), (None, marked))
        with contextlib.redirect_stdout(io.StringIO()):
            for passed in (True, False, None):                                  # another cfg: never a verdict
                self.assertEqual(hw._verdict(passed, "row", ["new", "old"]),
                                 (None, f"NOT {LIT} (recorded with {hw.OLD_CHIRP}), numbers only: row"))
            self.assertIn("other commands than the cfg file", hw._verdict(True, "row", ["other"])[1])
        plate = recording(self.tmp, "plate", LIT, 0.1, [(0.45, 2000.0, None)])
        for ok, lost, lossy in ((11_988, 12, False), (11_987, 13, True)):       # the H2 limit: 0.1 % of the frames
            hw.finish(plate.path, plate.config, list(plate.config.commands),
                      {"frames_requested": 12_000, "frames_ok": ok, "bytes_missing": lost * PACKET, "packets_lost": lost})
            own = hw.capture_numbers(Recording.load(plate.path))
            self.assertEqual((own["frames_lost"], own["packets_lost"], own["bytes_missing"], own["lossy"]), (lost, lost, lost * PACKET, lossy))
        hw.finish(plate.path, plate.config, list(plate.config.commands), {"frames_requested": 12_000, "frames_ok": 0})
        with self.assertRaises(hw.NoFrames):                                    # samples in the file, but no frame came whole
            hw.capture_numbers(Recording.load(plate.path))
        (plate.path / META_FILE).unlink()
        with self.assertRaises(hw.NoFrames):
            hw.capture_numbers(Recording.load(plate.path), 20, 20)              # an empty stretch
        self.assertFalse(hw.capture_numbers(Recording.load(plate.path))["lossy"])

    def test_h4_counts_the_words_at_the_limits_per_gain(self):
        cfg = synthetic.config(LIT, 1)
        clean = recording(self.tmp, "gain30", LIT, 0.1, [(0.40, 2000.0, chest)])
        loud = recording(self.tmp, "gain40", LIT, 0.1, [(0.40, 6000.0, chest)], commands=hw.with_rx_gain(cfg, 168).commands)
        raw = np.fromfile(loud.path / ADC_FILE, dtype="<i2")
        per_rx = 2 * cfg.num_samples                                          # int16 words of one RX in one chirp
        rx3 = ((5 * cfg.chirps_per_frame + 7) * cfg.num_rx + 2) * per_rx      # frame 5, chirp 7, RX3
        raw[rx3:rx3 + 3], raw[rx3 + 10:rx3 + 12], raw[rx3 + 20:rx3 + 24] = -32768, 32767, 32100
        raw.tofile(loud.path / ADC_FILE)
        r = hw.adc_levels(loud)
        self.assertEqual((r["rx_gain_code"], r["rx_gain_db"], r["clipped"], r["at_minus_32768"], r["at_plus_32767"]),
                         (168, 40, 9, 3, 2))
        self.assertEqual(r["words"], raw.size)
        self.assertEqual(r["peak_dbfs"][2], 0.0)
        for k in (0, 1, 3):
            self.assertAlmostEqual(r["peak_dbfs"][k], 20 * np.log10(6000 / 32768), delta=0.3)
        code, text, result = self.run_script("h4", "--replay", clean.path, loud.path)
        self.assertEqual((code, result["passed"]), (0, True))                  # 40 dB is reported, 30 dB is judged
        self.assertEqual([(x["rx_gain_db"], x["clipped"]) for x in result["runs"]], [(30, 0), (40, 9)])
        self.assertAlmostEqual(max(result["runs"][0]["peak_dbfs"]), 20 * np.log10(2000 / 32768), delta=0.6)
        self.assertIn("3 at -32768, 2 at 32767", text)
        (loud.path / CFG_FILE).write_text("\n".join(cfg.commands) + "\n", encoding="utf-8")    # the same words at 30 dB
        code, text, result = self.run_script("h4", "--replay", loud.path)
        self.assertEqual((code, result["passed"]), (1, False))

    def test_h5_chest_bin_snr_and_heart_rate_of_both_cfgs(self):
        """The same scene in both cfgs: a chest at 0.45 m (2000 counts) in front of a stronger shelf that
        does not move. Per bin the noise is 20^2 * 2 (I and Q) * 1.5 / N (Hann) / 4 (loops), so the SNR is
        65.3 dB with 256 samples and 62.1 dB with 128 (0.2 bin beside the bin centre there: -0.24 dB)."""
        scene = [(0.45, 2000.0, chest), (0.62, 5000.0, None)]
        old, new = (recording(self.tmp, name, cfg, 10.0, scene) for name, cfg in (("old", OLD), ("new", LIT)))
        code, text, result = self.run_script("h5", "--replay", old.path, new.path, "--pr", 72)
        self.assertEqual((code, result["passed"]), (0, None))
        a, b = result["runs"]
        self.assertEqual([(r["cfg"], r["bin"], r["in_seat"], r["bin_changes"]) for r in (a, b)],
                         [("old", 10, True, 0), ("new", 10, True, 0)])
        self.assertAlmostEqual(a["fine_range_m"], 0.45, delta=0.005)
        self.assertAlmostEqual(b["fine_range_m"], 0.45, delta=0.005)
        self.assertAlmostEqual(a["snr_whole_db"], 62.1, delta=1.0)
        self.assertAlmostEqual(b["snr_whole_db"], 65.3, delta=1.0)
        # 3.2 dB = 3.01 dB of the FFT length (the same noise per sample in both recordings here) + 0.24 dB: the
        # ADC window, not the receiver. The two levels and the expected window gain are there to read it apart.
        self.assertAlmostEqual(result["mean"]["new_minus_old"]["snr_whole_db"], 3.2, delta=0.5)
        means = result["mean"]
        self.assertAlmostEqual(means["old"]["chest_dbfs"], 20 * np.log10(2000 / 32768) - 0.24, delta=0.3)
        self.assertAlmostEqual(means["new"]["chest_dbfs"], 20 * np.log10(2000 / 32768), delta=0.3)
        self.assertAlmostEqual(means["old"]["noise_dbfs"], 10 * np.log10(20 ** 2 * 2 * 1.5 / 128 / 4 / 32768 ** 2), delta=0.3)
        self.assertAlmostEqual(means["new_minus_old"]["noise_dbfs"], -10 * np.log10(256 / 128), delta=0.3)
        self.assertAlmostEqual(means["new_minus_old"]["chest_dbfs"], 0.24, delta=0.3)
        self.assertEqual((a["chest_dbfs"], b["noise_dbfs"]), (means["old"]["chest_dbfs"], means["new"]["noise_dbfs"]))
        gain = result["window_gain"]
        self.assertAlmostEqual(gain["old_window_us"], 20.48)
        self.assertAlmostEqual(gain["new_window_us"], 51.2)
        self.assertAlmostEqual(gain["expected_db"], 10 * np.log10(51.2 / 20.48))                    # 3.98 dB
        self.assertAlmostEqual(gain["fft_length_db"], 3.01, places=2)
        self.assertAlmostEqual(gain["snr_whole_db_new_minus_old_without"], means["new_minus_old"]["snr_whole_db"] - 3.979, places=2)
        self.assertIn("expected window gain +3.98 dB = 10 log10(51.20 us / 20.48 us)", text)
        self.assertIn("new_minus_old: snr_whole_db +3.", text)
        self.assertRegex(text, r"new_minus_old: .* chest_dbfs [+-]0\.\d, noise_dbfs -[23]\.\d\n")
        self.assertRegex(result["row"], r"; chest level old -24\.\d, new -24\.\d dBFS \(new - old [+-]0\.\d dB\); noise floor old -86\.\d, "
                                        r"new -89\.\d dBFS \(new - old -[23]\.\d dB\); expected window gain \+3\.98 dB \(51\.20 us / 20\.48 us\); ")
        self.assertIn("integration gain of the ADC window", hw.SNR_DEFINITION)
        for r in (a, b):
            self.assertAlmostEqual(r["snr_moving_db"], r["snr_whole_db"], delta=1.0)       # the phase turns several times
            self.assertAlmostEqual(r["hr_bpm"], 72.0, delta=3.0)
            self.assertAlmostEqual(r["hr_minus_pr"], r["hr_bpm"] - 72.0)
            self.assertAlmostEqual(r["heart_peak_bpm"], 72.0, delta=2.0)
            self.assertGreater(r["heart_peak_db"], 20.0)
            self.assertEqual(r["heart_at_pr_db"], r["heart_peak_db"])
        self.assertIn("SNR definition", text)
        self.assertEqual(result["snr_definition"], hw.SNR_DEFINITION)
        self.assertTrue(result["row"].startswith("SNR whole/moving/heart band: old 6"), result["row"])

    def test_chest_bin_off_the_seat_and_an_empty_scene(self):
        away = recording(self.tmp, "away", LIT, 3.0, [(0.60, 2000.0, chest)])
        r = hw.follow_chest(away, 0, away.num_frames)
        self.assertEqual((r["bin"], r["in_seat"], r["seat_bins"]), (13, False, [9, 11]))
        r = hw.chest_numbers(away, start=0, stop=100)                           # half a second: no bin yet, no numbers
        self.assertIsNone(r["bin"])
        self.assertNotIn("snr_whole_db", r)

    def test_h6_saves_a_calibration_of_the_new_cfg_only(self):
        target, old = (recording(self.tmp, name, cfg, 3.0, [(1.00, 2000.0, chest)]) for name, cfg in (("target", LIT), ("old", OLD)))
        plate = recording(self.tmp, "plate", LIT, 0.5, [(0.45, 2000.0, None)])
        saved = self.tmp / "calibration.json"
        code, text, result = self.run_script("h6", "--replay", target.path, "--distance", 1.0)
        self.assertEqual((code, result["passed"], result["calibration_file"], result["kept_previous"]), (0, True, str(saved), None))
        self.assertEqual((result["calibration_cfg_sha256"], result["calibration_config_sha256"]),
                         (hw.CFG_SHA256[LIT], hw.config_sha256(target.config)))
        self.assertEqual(result["calibration_sha256"], hw.sha256_file(saved))
        cal = calibration.Calibration.load(saved)
        self.assertEqual((cal.range_bias_m, cal.phase_deg), (result["range_bias_m"], result["phase_deg"]))
        self.assertIn(LIT, cal.note)
        self.assertEqual(len(cal.phase_deg), 12)
        self.assertLess(max(abs(v) for v in cal.phase_deg.values()), 3.0)       # the simulated board has no phase errors
        self.assertAlmostEqual(cal.range_bias_m, 0.0, delta=0.01)
        self.assertIn("phase per channel", text)
        code, text, h3 = self.run_script("h3", "--replay", plate.path, "--distance", 0.45)
        self.assertTrue(h3["calibration"]["from_h6_of_new_cfg"])
        code, text, again = self.run_script("h6", "--replay", target.path, "--distance", 1.0)
        self.assertTrue(Path(again["kept_previous"]).exists())                 # the file that was there is kept
        before = saved.read_bytes()
        code, text, result = self.run_script("h6", "--replay", old.path, "--distance", 1.0)
        self.assertEqual((code, result["passed"], result["cfg"], result["calibration_file"]), (1, False, "old", None))
        self.assertEqual(saved.read_bytes(), before)
        self.assertIn("NOT saved", text)
        code, text, h3 = self.run_script("h3", "--replay", plate.path, "--distance", 0.45)      # after an H6 that saved nothing
        self.assertTrue(h3["calibration"]["from_h6_of_new_cfg"])               # the file is still the one the H6 before it wrote
        self.assertNotIn("NOT the file", text)
        calibration.Calibration(range_bias_m=0.001, note="typed by hand").save(saved)
        code, text, h3 = self.run_script("h3", "--replay", plate.path, "--distance", 0.45)
        self.assertFalse(h3["calibration"]["from_h6_of_new_cfg"])
        self.assertIn("NOT the file that the newest H6 result with a saved calibration wrote", text)

    def test_h7_prompts_say_where_the_reflector_goes_and_the_newest_phase_calibration_of_the_cfg_is_found(self):
        prompt = hw.reflector_prompt("az", 20.0, "left")
        self.assertIn("36.4 cm to the left of the boresight (positive azimuth)", prompt)
        self.assertIn("20 deg azimuth", prompt)
        self.assertIn("17.6 cm above the height of the antenna centre", hw.reflector_prompt("el", 10.0))
        sha, folder = hw.config_sha256(synthetic.config(LIT, 0)), self.tmp / "calibration"
        for k, (name, cfg) in enumerate((("calib_a", sha), ("calib_b", sha), ("calib_c", "0" * 64))):
            path = hw.PhaseCalibration(name, cfg, 1.0, 23, np.ones(12, complex), np.zeros(12)).save(folder / f"{name}.json")
            os.utime(path, (1000 + k, 1000 + k))
        (folder / "calibration.json").write_text('{"range_bias_m": 0.0}', encoding="utf-8")       # the board calibration
        os.utime(folder / "calibration.json", (2000, 2000))
        path, found = hw.phase_calibration_file(None, folder, sha)
        self.assertEqual((path.name, found.calib_id), ("calib_b.json", "calib_b"))              # newest of this cfg
        self.assertEqual(hw.phase_calibration_file(folder / "calib_c.json", folder, sha)[0].name, "calib_c.json")
        for named, wanted in ((None, "1" * 64), (folder / "calibration.json", sha)):
            with self.assertRaises(hw.Refused):
                hw.phase_calibration_file(named, folder, wanted)

    def test_h7_reads_the_geometry_check_and_writes_the_calibration_only_when_asked(self):
        az, el = (recording(self.tmp, name, LIT, 0.1, [(1.06, 2000.0, None)]) for name in ("az20", "el20"))
        calib_file = hw.PhaseCalibration("calib_t", hw.config_sha256(az.config), 1.0, 23, np.ones(12, complex),
                                         np.zeros(12)).save(self.tmp / "calib_t.json")
        tried = [{"slots": [0, 1, 2], "sign_x": 1, "sign_z": 1, "az_peak": 20, "el_peak": 20, "current": True, "fits": True}]
        found = {"az_found": 20, "el_found": 20, "passed": True, "which": "current", "chosen": None, "az_bin": 24,
                 "el_bin": 24, "tried": tried}
        arguments = ("h7", "--replay", az.path, el.path, "--phase-calib", calib_file, "--az-side", "left")
        with mock.patch.object(hw.phase_calibration, "geometry_check", return_value=found) as check:
            code, text, result = self.run_script(*arguments)
        self.assertEqual((code, result["passed"], result["mode"], result["az_positive_side"]), (0, True, "replay", "left"))
        self.assertEqual(check.call_args.args[1:], (az.path, el.path))
        self.assertEqual((check.call_args.kwargs, result["calibration_file"]), ({"az_direct": None, "el_direct": None}, None))
        self.assertIn("the calibration file is unchanged", text)
        self.assertEqual(json.loads(calib_file.read_text(encoding="utf-8"))["notes"], [])
        with mock.patch.object(hw.phase_calibration, "geometry_check", return_value=found):
            code, text, result = self.run_script(*arguments, "--write-geometry")
        self.assertEqual(result["calibration_file"], str(calib_file))
        self.assertIn("positive azimuth = reflector on the left side",
                      json.loads(calib_file.read_text(encoding="utf-8"))["notes"][-1])
        failed = {**found, "passed": False, "which": "none", "tried": [{**tried[0], "az_peak": -20, "fits": False}]}
        with mock.patch.object(hw.phase_calibration, "geometry_check", return_value=failed):
            code, text, result = self.run_script(*arguments)
        self.assertEqual((code, result["passed"]), (1, False))
        self.assertIn("no geometry fits both captures", result["row"])
        code, text, result = self.run_script("h7", "--replay", az.path, el.path, az.path, "--phase-calib", calib_file)
        self.assertEqual((code, result), (2, None))                                             # three folders: not a set
        self.assertIn("REFUSED", text)

    def test_h8_numbers_hold_only_when_the_whole_plan_holds(self):
        share = lambda ok, of: {"ok": ok, "of": of}
        counts = {"qc_pass": share(10, 10), "chest_bin": share(10, 10), "hr": share(4, 5), "direction": share(10, 10)}
        holds = lambda **change: hw.h8_numbers({"qc": {"h8": {**counts, **change}}})["holds"]
        self.assertEqual(set(holds().values()), {True})                                         # 4 of 5 pulses = 80 %
        self.assertFalse(holds(hr=share(3, 5))["hr"])
        self.assertFalse(holds(qc_pass=share(9, 10))["qc_pass"])
        self.assertIsNone(holds(chest_bin=share(0, 0))["chest_bin"])                            # no laser distance typed
        self.assertFalse(hw.h8_numbers(None)["holds"]["prepare"])

    def test_h8_runs_prepare_on_the_session_and_judges_its_numbers(self):
        session = recording(self.tmp, "session", LIT, 0.1, [(0.45, 2000.0, None)])
        calib_file = hw.PhaseCalibration("calib_t", hw.config_sha256(session.config), 1.0, 23, np.ones(12, complex),
                                         np.zeros(12)).save(self.tmp / "calib_t.json")
        share = lambda ok, of: {"ok": ok, "of": of}
        counts = {"qc_pass": share(10, 10), "chest_bin": share(10, 10), "hr": share(4, 5), "direction": share(10, 10)}
        summary = {"qc": {"h8": counts}, "laser_m": 0.45, "out_dir": str(self.tmp / "derived"), "segments": [{}] * 10}
        arguments = ("h8", "--session", session.path, "--phase-calib", calib_file)
        with mock.patch.object(hw.prepare, "prepare_session", return_value=summary) as prepared:
            code, text, result = self.run_script(*arguments)
        self.assertEqual((code, result["passed"], result["mode"]), (0, True, "replay"))
        self.assertEqual(prepared.call_args.args, (session.path, calib_file))
        self.assertIn("every piece qc_pass: 10 of 10: ok", text)
        self.assertEqual((result["prepare"]["pieces"], result["calibration"]["calib_id"]), (10, "calib_t"))
        worse = {**summary, "qc": {"h8": {**counts, "hr": share(3, 5)}}}
        with mock.patch.object(hw.prepare, "prepare_session", return_value=worse):
            code, text, result = self.run_script(*arguments)
        self.assertEqual((code, result["passed"]), (1, False))
        broken = hw.prepare.PrepareError("make_labels.py is expected in X")
        with mock.patch.object(hw.prepare, "prepare_session", side_effect=broken):
            code, text, result = self.run_script("h8", "--replay", session.path, "--phase-calib", calib_file)
        self.assertEqual((code, result["passed"], result["prepare"]["ran_to_end"]), (1, False, False))
        self.assertIn("PREPARE DID NOT RUN TO THE END (PrepareError: make_labels.py is expected in X)", result["row"])
        with mock.patch.object(hw.prepare, "prepare_session", return_value=summary):
            code, text, result = self.run_script("h8", "--session", session.path, "--no-calib")
        self.assertEqual((code, result["passed"]), (0, None))
        self.assertTrue(result["row"].startswith("NO PHASE CALIBRATION (--no-calib), numbers only: "))


class ReportTest(Folders):
    def test_table_of_the_newest_results_and_not_run(self):
        results = self.tmp / "results"
        empty = hw.report(results)
        self.assertEqual(empty.splitlines()[0], f"cfg: configs/{LIT}  sha256={hw.CFG_SHA256[LIT]}")
        self.assertIn("summary(): 256 samples x 4 RX x 12 chirps (TX 1/3/2 x 4 loops), 48 KB/frame, 200 fps, 4.5 cm/bin", empty)
        self.assertEqual(empty.splitlines()[-8:], [f"| H{k} | not run | | |" for k in range(1, 9)])
        base = {"criterion": "", "recordings": []}
        hw.save_result("h1", "live", {**base, "passed": True, "row": "5/5 starts delivered frames"}, results)
        hw.save_result("h1", "live", {**base, "passed": False, "row": "4/5 starts delivered frames"}, results)   # the newer one
        hw.save_result("h5", "replay", {**base, "passed": None, "row": "SNR numbers", "nan": float("nan"),
                                        "numpy": np.float32(1.5)}, results)
        table = hw.report(results).splitlines()
        self.assertEqual(table[2:4], ["| Test | Live/Replay | Kết quả (số) | Đạt? |", "|---|---|---|---|"])
        self.assertEqual(table[4:], ["| H1 | live | 4/5 starts delivered frames | FAIL |", "| H2 | not run | | |",
                                     "| H3 | not run | | |", "| H4 | not run | | |",
                                     "| H5 | replay | SNR numbers | numbers only |", "| H6 | not run | | |",
                                     "| H7 | not run | | |", "| H8 | not run | | |"])
        stored = hw.newest_result("h5", results)
        self.assertEqual((stored["nan"], stored["numpy"], stored["test"], stored["config_sha256"]),
                         (None, 1.5, "h5", hw.config_sha256(synthetic.config(LIT, 0))))
        code, text, result = self.run_script("report")
        self.assertEqual((code, result, text.splitlines()), (0, None, table))

    def test_the_wavebp_configuration_is_tested_with_its_own_file_and_folders(self):
        self.addCleanup(setattr, hw, "CFG_LIT", hw.CFGS["base_line"])
        self.assertEqual(sorted(hw.CFGS), ["base_line", "v2", "wave_bp"])      # v2 since 2026-10-14 (tests/test_cfg_lit.py RawAdcV2Test)
        code, text, _ = self.run_script("--cfg", "wave_bp", "report")
        self.assertEqual((code, hw.CFG_LIT), (0, hw.CFGS["wave_bp"]))
        self.assertEqual(text.splitlines()[0], f"cfg: configs/wave_bp.cfg  sha256={hw.CFG_SHA256['wave_bp.cfg']}")
        self.assertIn("200 fps, 4.4 cm/bin", text.splitlines()[1])
        hw.guard(hw.CFG_LIT, rows=[])                                # the file in configs/ is the decided one
        names = [hw.cfg_name(synthetic.config(name, 0)) for name in (synthetic.WAVEBP, synthetic.BASE, "old")]
        self.assertEqual(names, ["new", "other", "old"])             # the baseline is another cfg while this one is tested
        self.assertEqual(hw.old_config().commands, tuple(synthetic.commands("old")))     # H5's old chirp, from either file
        with mock.patch.object(hw, "report", return_value="") as table, contextlib.redirect_stdout(io.StringIO()):
            hw.main(["--cfg", "wave_bp", "report"])                  # without --results: a folder of its own
            hw.main(["report"])
        self.assertEqual([call.args[0] for call in table.call_args_list], [hw.RESULTS / "wave_bp", hw.RESULTS / "base_line"])
        self.assertEqual(hw.cfg_name(synthetic.config(synthetic.BASE, 0)), "new")        # ... and the baseline by default

    def test_a_result_file_that_cannot_be_read_is_passed_over_and_a_bar_stays_in_its_cell(self):
        results, base = self.tmp / "results", {"criterion": "", "recordings": []}
        good = hw.save_result("h2", "live", {**base, "passed": True, "row": "12000/12000 three times"}, results)
        hw.save_result("h1", "live", {**base, "passed": False, "row": "0/1 starts; RadarCLIError: 'a | b' failed:\nsensorStart"}, results)
        written = good.stat().st_mtime
        for k, content in enumerate(("", '{"test": "h2", "mode": "live", "row": "cut o', "[1, 2]", '{"test": "h2"}'), 1):
            broken = results / f"h2_29991231_00000{k}.json"                     # each newer than the good result
            broken.write_text(content, encoding="utf-8")                        # killed while writing; not a result
            os.utime(broken, (written + k, written + k))
        table = hw.report(results).splitlines()
        self.assertEqual(table[4], "| H1 | live | 0/1 starts; RadarCLIError: 'a / b' failed: / sensorStart | FAIL |")
        self.assertEqual(table[5], "| H2 | live | 12000/12000 three times | PASS |")
        self.assertEqual([line.count("|") for line in table[2:]], [5] * 10)      # four cells in every line
        self.assertEqual(hw.newest_result("h2", results), {"test": "h2"})       # the newest file that holds a JSON object
        (results / "h3_20261007_000000.json").write_text("", encoding="utf-8")
        code, text, result = self.run_script("report")
        self.assertEqual((code, text.splitlines()[6]), (0, "| H3 | not run | | |"))


if __name__ == "__main__":
    unittest.main()
