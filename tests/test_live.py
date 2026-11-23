"""Tests of the real-time path: UDP frame reassembly and the live engine on a synthetic person."""
from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from radarpipe.io.dca1000 import DCA_IP
from radarpipe.io.radar_cli import RadarCLIError
from radarpipe.io.recording import Recording
from radarpipe.live.engine import LiveEngine, LiveParams
from radarpipe.live.stream import FrameAssembler, ReplaySource
from tests import synthetic, synthetic_bp as sb


class AssemblerTest(unittest.TestCase):
    def test_reordered_and_lost_packets(self):
        bpf, frames = 1000, 6
        stream = np.random.default_rng(0).integers(0, 255, bpf * frames, dtype=np.uint8).tobytes()
        packets = [(o, stream[o:o + 300]) for o in range(0, len(stream), 300)]
        packets[3], packets[4] = packets[4], packets[3]              # reorder
        lost = packets.pop(10)                                        # lose one packet (bytes 3000-3299)
        asm = FrameAssembler(bpf, depth=8, lag=1)
        out = []
        for offset, payload in packets:
            asm.add(offset, payload)
            out += asm.pop_ready()
        out += asm.pop_ready(flush=True)
        self.assertEqual([f.index for f in out], list(range(frames)))
        for f in out:
            expected = bytearray(stream[f.index * bpf:(f.index + 1) * bpf])
            if f.index == 3:
                expected[0:300] = bytes(300)
            self.assertEqual(f.data, bytes(expected))
        self.assertEqual(out[3].missing, len(lost[1]))
        self.assertEqual(sum(f.missing for f in out), 300)


    def test_duplicates_gaps_and_straddling_packets(self):
        bpf = 100
        stream = bytes(range(1, 251)) * 4                        # 1000 bytes = 10 frames, no zeros
        asm = FrameAssembler(bpf, depth=4, lag=1)
        asm.add(0, stream[0:60])
        asm.add(0, stream[0:60])                                 # duplicate: must not count twice
        asm.add(60, stream[60:100])
        asm.add(100, stream[100:200])
        first = asm.pop_ready()
        self.assertEqual([(f.index, f.missing) for f in first], [(0, 0)])
        asm.add(150, stream[150:250])                            # straddles emitted... no: frame 1 pending
        asm.add(50, stream[50:150])                              # head is late (frame 0), tail belongs to frame 1
        self.assertEqual(asm.late_bytes, 50)
        asm.add(900, stream[900:1000])                           # jump beyond the ring: frames 1-5 given up
        asm.add(800, stream[800:900])
        out = asm.pop_ready(flush=True)
        self.assertEqual([f.index for f in out], [6, 7, 8, 9])
        self.assertEqual([f.missing for f in out], [100, 100, 0, 0])
        self.assertEqual(out[2].data, stream[800:900])           # no bytes of the old frame 0 / 4 in its slot
        self.assertEqual(out[0].data, bytes(100))
        self.assertTrue(all(f.missing >= 0 for f in first + out))
        self.assertEqual(asm.skipped_frames, 5)


class EngineTest(unittest.TestCase):
    def test_person_box_and_heart_rate_from_replay(self):
        fs, seconds = 200.0, 12.0
        frames = int(fs * seconds)
        cfg = sb.small_bp_config(frames, 1000 / fs)
        heart = lambda t: 4.0 * np.sin(2 * np.pi * 0.25 * t) + 0.3 * np.sin(2 * np.pi * 1.2 * t)
        adc = synthetic.adc_cube(cfg, frames, range_m=0.8, az_deg=25.0, displacement_mm=heart, amplitude=3000.0)
        data = synthetic.encode_2lane(adc, iq_swap=cfg.sample_swap == 1)
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recording.create(Path(tmp), cfg, list(cfg.commands), data, {}, name="rec")
            source = ReplaySource(rec, speed=20.0, loop=False)
            engine = LiveEngine(source, LiveParams(vitals_min_s=8.0), log=lambda _: None)
            source.start()
            engine.start()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not (source.finished and source.queue.empty()
                                                       and engine.snapshot().heart_bpm):
                time.sleep(0.1)
            time.sleep(0.3)
            engine.stop()
            snap = engine.snapshot()
        self.assertEqual(snap.frames, frames)
        self.assertIsNotNone(snap.person)
        self.assertAlmostEqual(snap.person.range_m, 0.8, delta=0.08)
        self.assertAlmostEqual(snap.person.azimuth_deg, 25.0, delta=4.0)
        self.assertAlmostEqual(snap.breath_bpm, 15.0, delta=2.0)
        self.assertAlmostEqual(snap.heart_bpm, 72.0, delta=3.0)

    def test_no_data_when_the_device_goes_silent(self):
        """Unplugged radar: after `no_data_s` without frames the snapshot says so and shows nobody."""
        import queue as q

        class Silent:
            config, queue, label = synthetic.config(synthetic.BASE, 1), q.Queue(), "radar (live)"

        engine = LiveEngine(Silent(), LiveParams(no_data_s=0.3), log=lambda _: None)
        engine.start()
        time.sleep(0.8)
        engine.stop()
        snap = engine.snapshot()
        self.assertIsNotNone(snap.no_data_s)
        self.assertGreater(snap.no_data_s, 0.3)
        self.assertIsNone(snap.person)
        self.assertEqual(snap.presence, "empty")


# ------------------------------------------------------------------ tracking scenarios
def scene(cfg, seconds: float, targets: list[dict], noise: float = 20.0, seed: int = 0) -> np.ndarray:
    """[frame, chirp, rx, sample] with targets whose range may change: each target is a dict with
    range_m(t), az_deg, amp and optional disp_mm(t) (breathing) / on(t) (appears / disappears)."""
    from radarpipe.config import LIGHT_SPEED
    rng = np.random.default_rng(seed)
    frames = int(seconds * cfg.frame_rate_hz)
    n = np.arange(cfg.num_samples)
    t = np.arange(frames)[:, None] / cfg.frame_rate_hz + np.arange(cfg.chirps_per_frame)[None] * cfg.chirp_period_s
    tx_index = np.array([cfg.tx_order.index(tx) for tx in cfg.tx_per_chirp * cfg.num_loops])
    cube = noise * (rng.standard_normal((frames, cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples))
                    + 1j * rng.standard_normal((frames, cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples)))
    for tg in targets:
        r = tg["range_m"](t) + (tg["disp_mm"](t) * 1e-3 if "disp_mm" in tg else 0.0)       # [frame, chirp]
        beat = 2 * tg["range_m"](t[:, :1]) * cfg.slope_hz_per_s / LIGHT_SPEED              # [frame, 1]
        fast = np.exp(2j * np.pi * beat[:, :, None] * n / cfg.sample_rate_hz)              # [frame, 1, sample]
        slow = np.exp(4j * np.pi * r / cfg.wavelength_m) * (tg["on"](t) if "on" in tg else 1.0)
        spatial = synthetic.element_phases(cfg, tg.get("az_deg", 0.0), 0.0)[tx_index]      # [chirp, rx]
        cube += tg.get("amp", 2000.0) * slow[:, :, None, None] * spatial[None, :, :, None] * fast[:, :, None, :]
    return cube.astype(np.complex64)


def run_live(cfg, cube: np.ndarray, every: int = 20):
    """Feed a cube through the real LiveEngine ingestion + tracking, one update per `every` frames."""
    import queue as q
    from radarpipe.live.engine import LiveEngine
    from radarpipe.live.stream import Frame

    class Source:
        config, queue, label = cfg, q.Queue(), "test"

    engine = LiveEngine(Source(), log=lambda _: None)
    raw = synthetic.encode_2lane(cube, iq_swap=cfg.sample_swap == 1)
    bpf = cfg.bytes_per_frame
    out = []
    for k in range(0, len(cube), every):
        engine._ingest([Frame(i, raw[i * bpf:(i + 1) * bpf], 0) for i in range(k, min(len(cube), k + every))])
        out.append((engine.count / cfg.frame_rate_hz, engine.track(engine.count / cfg.frame_rate_hz)))
    return out


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.cfg = synthetic.config(synthetic.BASE, 1)                 # the live config: 200 fps, 3 TX
        self.breath = lambda t: 1.0 * np.sin(2 * np.pi * 0.25 * t)
        self.wall = {"range_m": lambda t: 2.6 + 0 * t, "amp": 4000.0}

    def test_follows_a_walking_person_without_lag(self):
        walk = {"range_m": lambda t: 2.0 - 0.4 * np.clip(t, 0, 3), "az_deg": 15.0, "disp_mm": self.breath}
        out = run_live(self.cfg, scene(self.cfg, 4.0, [walk, self.wall]))
        for t, s in out:
            if t >= 1.7:                                                  # 1 s scene learning + 5 of 8 hits
                self.assertIsNotNone(s["person"], f"lost at t={t:.1f}")
                true_r = 2.0 - 0.4 * min(t, 3)
                self.assertLess(abs(s["person"].range_m - true_r), 0.25, f"t={t:.1f}")
        self.assertEqual(out[-1][1]["presence"] in ("moving", "static"), True)
        self.assertEqual(len(out[-1][1]["people"]), 1)

    def test_empty_room_stays_empty(self):
        out = run_live(self.cfg, scene(self.cfg, 5.0, [self.wall, {"range_m": lambda t: 1.4 + 0 * t, "amp": 3000.0}]))
        self.assertTrue(all(s["person"] is None for t, s in out if t > 1.0))

    def test_still_breathing_person_is_kept(self):
        person = {"range_m": lambda t: 1.2 + 0 * t, "disp_mm": lambda t: 0.8 * np.sin(2 * np.pi * 0.25 * t)}
        out = run_live(self.cfg, scene(self.cfg, 16.0, [person, self.wall]))
        late = [s for t, s in out if t > 3.0]
        self.assertTrue(all(s["person"] is not None for s in late))
        self.assertLess(abs(late[-1]["person"].range_m - 1.2), 0.15)

    def test_hand_on_the_radar_is_flagged(self):
        hand = {"range_m": lambda t: 0.04 + 0 * t, "amp": 20000.0, "on": lambda t: (t > 2.0).astype(float)}
        out = run_live(self.cfg, scene(self.cfg, 3.0, [self.wall, hand]))
        self.assertFalse(any(s["near_radar"] for t, s in out if t < 1.9))
        self.assertTrue(out[-1][1]["near_radar"])

    def test_person_who_leaves_disappears_quickly(self):
        walk = {"range_m": lambda t: 1.0 + 0.5 * np.clip(t - 2.0, 0, None), "az_deg": -20.0,
                "disp_mm": self.breath, "on": lambda t: (t < 3.5).astype(float)}          # walks out at 3.5 s
        out = run_live(self.cfg, scene(self.cfg, 6.0, [walk, self.wall]))
        self.assertTrue(all(s["person"] is not None for t, s in out if 1.5 <= t < 3.4))
        gone = [t for t, s in out if t > 3.5 and s["person"] is None]
        self.assertTrue(gone and gone[0] < 3.5 + 1.5, f"still shown until {gone[:1]}")
        self.assertTrue(all(s["person"] is None for t, s in out if t > 5.0))

    def test_person_who_enters_is_found_quickly(self):
        walk = {"range_m": lambda t: 3.0 - 0.5 * np.clip(t - 3.0, 0, None), "az_deg": 10.0,
                "disp_mm": self.breath, "on": lambda t: (t > 3.0).astype(float)}          # enters at 3 s
        out = run_live(self.cfg, scene(self.cfg, 5.0, [walk, self.wall]))
        self.assertTrue(all(s["person"] is None for t, s in out if t < 3.0))
        found = [t for t, s in out if s["person"] is not None]
        self.assertTrue(found and found[0] < 3.0 + 0.6, f"found at {found[:1]}")
        last = out[-1][1]["person"]
        self.assertLess(abs(last.range_m - 2.0), 0.2)
        self.assertLess(abs(last.azimuth_deg - 10.0), 8.0)

    def test_very_close_person_reads_the_right_distance(self):
        """10, 15 and 20 cm: a bin is 4.5 cm, the interpolated range must be within 2 cm, and the
        nearest surface of a body with a hand in front of the chest is the hand."""
        for true_m in (0.10, 0.15, 0.20):
            body = {"range_m": (lambda r: lambda t: r + 0 * t)(true_m), "disp_mm": lambda t: 2.0 * np.sin(2 * np.pi * 0.5 * t),
                    "amp": 6000.0}
            last = run_live(self.cfg, scene(self.cfg, 4.0, [body, self.wall]))[-1][1]["person"]
            self.assertIsNotNone(last, f"nobody at {true_m} m")
            self.assertAlmostEqual(last.nearest_m, true_m, delta=0.02)
        move = lambda t: 1.5 * np.sin(2 * np.pi * 0.5 * t)
        hand = {"range_m": lambda t: 0.17 + 0 * t, "disp_mm": move, "amp": 2500.0}
        chest = {"range_m": lambda t: 0.42 + 0 * t, "disp_mm": move, "amp": 4000.0}
        p = run_live(self.cfg, scene(self.cfg, 4.0, [hand, chest, self.wall]))[-1][1]["person"]
        self.assertAlmostEqual(p.nearest_m, 0.17, delta=0.03)
        self.assertGreater(p.range_m, p.nearest_m + 0.05)

    def test_movement_level_follows_how_much_the_body_moves(self):
        """Breathing only -> still; a few mm at 2 Hz -> slight / moderate; walking -> strong. The
        value is the body-surface speed, so the same motion reads the same at 0.6 m and 1.5 m."""
        from radarpipe.live import tracking as trk
        def last(disp_mm, range_m=lambda t: 0.6 + 0 * t, seconds=6.0):
            target = {"range_m": range_m, "disp_mm": disp_mm, "amp": 3000.0}
            return run_live(self.cfg, scene(self.cfg, seconds, [target, self.wall]))[-1][1]
        breathing = lambda t: 2.0 * np.sin(2 * np.pi * 0.25 * t)                 # 3.1 mm/s peak, 2.2 RMS
        still = last(breathing)
        self.assertEqual(still["person"].motion_level, trk.STILL)
        self.assertAlmostEqual(still["person"].motion_mm_s, 2.2, delta=1.0)
        fidget = last(lambda t: breathing(t) + 1.0 * np.sin(2 * np.pi * 2.0 * t))  # + 8.9 mm/s RMS
        self.assertEqual(fidget["person"].motion_level, trk.SLIGHT)
        busy = last(lambda t: breathing(t) + 4.0 * np.sin(2 * np.pi * 2.0 * t))    # + 35.5 mm/s RMS
        self.assertEqual(busy["person"].motion_level, trk.MODERATE)
        self.assertAlmostEqual(busy["person"].motion_mm_s, 35.6, delta=6.0)
        far = last(lambda t: breathing(t) + 4.0 * np.sin(2 * np.pi * 2.0 * t), lambda t: 1.5 + 0 * t)
        self.assertAlmostEqual(far["person"].motion_mm_s, busy["person"].motion_mm_s, delta=5.0)
        walking = last(breathing, lambda t: 2.5 - 0.5 * np.clip(t - 1.5, 0, None), seconds=4.5)
        self.assertEqual(walking["person"].motion_level, trk.STRONG)
        self.assertEqual(len(busy["motion_history"]), len(run_live(self.cfg, scene(self.cfg, 6.0, [self.wall]))))
        self.assertEqual([trk.motion_level(v) for v in (0.0, 5.9, 6.0, 19.9, 79.9, 80.0, 1e4)],
                         [trk.STILL, trk.STILL, trk.SLIGHT, trk.SLIGHT, trk.MODERATE, trk.STRONG, trk.STRONG])

    def test_bumped_radar_resets_instead_of_ghosts(self):
        jump = lambda t: np.where(t > 2.0, 1.3e-3, 0.0)                    # every reflector shifts at once
        walls = [{"range_m": (lambda r: lambda t: r + jump(t))(r), "amp": 4000.0} for r in (0.7, 1.3, 1.9, 2.5, 3.1)]
        out = run_live(self.cfg, scene(self.cfg, 4.0, walls))
        resets = [s["scene_reset_s"] for t, s in out if s["scene_reset_s"] is not None]
        self.assertTrue(resets and abs(resets[0] - 2.0) < 0.3)
        self.assertTrue(all(s["person"] is None for t, s in out if t > 3.0))


# ------------------------------------------------------------------ starts that fail
def device(module, **raising):
    """(patch, data socket, DCA1000, radar CLI): `module` (io.capture or live.stream, which bound the
    names when it was imported) with the three ways to the device and the bring-up replaced; the ones
    named in `raising` raise that instead. Inside the patch nothing opens a COM port or a UDP port."""
    sock, dca, cli = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
    dca.__enter__.return_value, cli.__enter__.return_value = dca, cli
    fakes = {"open_data_socket": sock, "DCA1000": dca, "RadarCLI": cli, "start_stream": "simulated"}
    patch = mock.patch.multiple(module, **{name: mock.Mock(side_effect=raising[name]) if name in raising
                                           else mock.Mock(return_value=fake) for name, fake in fakes.items()})
    return patch, sock, dca, cli


class FailedStartTest(unittest.TestCase):
    """What `radarpipe record` and the live source leave behind when the device cannot be opened or
    does not start: the next attempt of the same process must find UDP 4098 free and a quiet radar."""

    def setUp(self):
        self.cfg = synthetic.config(synthetic.BASE, 10)
        self.busy, self.refused = OSError("cannot listen on 192.168.33.30:4096"), RadarCLIError("sensorStart did not complete")

    def test_record_closes_the_data_socket_on_every_way_out(self):
        from radarpipe.io import capture
        for raising, stops in (({"DCA1000": self.busy}, 0), ({"RadarCLI": self.busy}, 0), ({"start_stream": self.refused}, 1)):
            patch, sock, dca, cli = device(capture, **raising)
            with patch, tempfile.TemporaryDirectory() as tmp, self.assertRaises(type(*raising.values())):
                capture.record(self.cfg, 10, Path(tmp), log=lambda _: None)
            self.assertEqual(sock.close.call_count, 1, raising)
            self.assertEqual(cli.send.call_args_list, [mock.call("sensorStop", 0.5)] * stops)
            self.assertEqual(dca.stop_record.call_count, stops)
        patch, sock, dca, cli = device(capture, start_stream=self.refused)
        cli.send.side_effect = OSError("the USB cable was pulled")              # sensorStop itself fails
        with patch, tempfile.TemporaryDirectory() as tmp, self.assertRaises(OSError):
            capture.record(self.cfg, 10, Path(tmp), log=lambda _: None)
        self.assertEqual(sock.close.call_count, 1)
        patch, sock, dca, cli = device(capture)                                  # and a capture that works
        stream = bytes(10 * self.cfg.bytes_per_frame)
        sock.recvfrom.side_effect = [((k + 1).to_bytes(4, "little") + offset.to_bytes(6, "little") + stream[offset:offset + 1456],
                                      (DCA_IP, 1024)) for k, offset in enumerate(range(0, len(stream), 1456))]
        with patch, tempfile.TemporaryDirectory() as tmp:
            rec = capture.record(self.cfg, 10, Path(tmp), log=lambda _: None)
            self.assertEqual((rec.num_frames, rec.meta["bytes_missing"], rec.meta["firmware"]), (10, 0, "simulated"))
        self.assertEqual((sock.close.call_count, dca.stop_record.call_count), (1, 1))
        self.assertEqual(cli.send.call_args_list, [mock.call("sensorStop", 0.5)])

    def test_live_source_stops_what_a_failed_start_left_streaming(self):
        """stop() after start() raised: sensorStop and STOP_RECORD when radar and DCA1000 had been opened
        (the receive thread never ran), nothing but closing when the COM port could not be opened."""
        from radarpipe.live import stream
        for raising, stops in (({"start_stream": self.refused}, 1), ({"RadarCLI": self.busy}, 0)):
            patch, sock, dca, cli = device(stream, **raising)
            with patch:
                source = stream.RadarSource(self.cfg, log=lambda _: None)
                with self.assertRaises(type(*raising.values())):
                    source.start()
                source.stop()
            self.assertEqual(cli.send.call_args_list, [mock.call("sensorStop", 0.5)] * stops, raising)
            self.assertEqual(dca.stop_record.call_count, stops)
            self.assertEqual((sock.close.call_count, dca.close.call_count, cli.__exit__.call_count), (1, 1, stops))


if __name__ == "__main__":
    unittest.main()


class PerformanceTest(unittest.TestCase):
    """The fast lane's shortcuts give the same numbers as the plain formulation."""

    def test_block_background_equals_one_ema_step_per_frame(self):
        from radarpipe.live.tracking import Background
        rng = np.random.default_rng(0)
        frames = (rng.normal(size=(57, 4, 16)) + 1j * rng.normal(size=(57, 4, 16))).astype(np.complex64)
        block = Background(200.0, 0.5, 30.0)
        for part in (frames[:1], frames[1:20], frames[20:]):
            block.update(part)
        fast, slow = frames[0].copy(), np.abs(frames[0]) ** 2
        for f in frames[1:]:
            fast = fast + block.a_fast * (f - fast)
            slow = slow + block.a_slow * (np.abs(f) ** 2 - slow)
        np.testing.assert_allclose(block.fast, fast, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(block.slow, slow, rtol=1e-4, atol=1e-5)

    def test_recent_is_in_time_order_across_the_ring_boundary(self):
        from radarpipe.live.offline import _NoSource
        cfg = synthetic.config(synthetic.BASE, 1)
        engine = LiveEngine(_NoSource(cfg, "test"), LiveParams(history_s=1.0), log=lambda _: None)
        total = engine.capacity + 7
        for k in range(total):
            engine.history[k % engine.capacity] = k
        engine.count = total
        got = engine.recent(10)
        self.assertEqual(got.shape, (10, engine.history.shape[1], engine.bins))
        np.testing.assert_array_equal(got[:, 0, 0].real, np.arange(total - 10, total))
        np.testing.assert_array_equal(engine.recent(10, 3).real, got[:, :, 3].real)
        np.testing.assert_array_equal(engine.recent(10, slice(2, 5)).real, got[:, :, 2:5].real)
        got[:] = -1                                         # a copy: the ring buffer is not touched
        self.assertEqual(engine.recent(1)[0, 0, 0].real, total - 1)

    def test_live_path_does_not_load_a_plotting_library(self):
        import subprocess
        import sys
        code = ("import sys; import radarpipe.live.engine, radarpipe.pipeline.bp; "
                "sys.exit(1 if any(m.startswith('matplotlib') for m in sys.modules) else 0)")
        src = str(Path(__file__).resolve().parents[1] / "src")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], env={**__import__("os").environ,
                                                                           "PYTHONPATH": src}).returncode, 0)
