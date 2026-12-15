"""radarpipe.cfgverify: TI frame-header parsing, frame rate on the chip clock, comparison with TI's sendCfg."""
from pathlib import Path
import struct
import unittest

from radarpipe.cfgverify import lvds, session, ti_reference, tiuart
from radarpipe.config import RadarConfig, read_commands

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "configs" / "IWR6843AOP_BP_RawADC_v2_candidate.cfg"


def _stream(n, period_s=0.005, start_frame=1, start_cycles=4_000_000_000, skip=(), stats=False):
    """Packets of n frames as the firmware writes them; frame numbers in `skip` have no packet."""
    out, times = [], []
    for i in range(n):
        frame = start_frame + i
        if frame in skip:
            continue
        cycles = int(start_cycles + i * period_s * tiuart.R4F_CLOCK_HZ)
        tlvs = {tiuart.TLV_STATS: struct.pack("<6I", 100, 200, 4000, 10, 5, 7)} if stats else None
        out.append(tiuart.build_packet(frame, cycles, tlvs))
        times.append(i * period_s)
    return out, times


class HeaderTest(unittest.TestCase):
    def test_header_is_tis_q8i_40_bytes(self):
        self.assertEqual(tiuart.HEADER_LEN, 40)
        pkt = tiuart.build_packet(7, 123456)
        self.assertEqual(len(pkt) % 32, 0)                    # MMWDEMO_OUTPUT_MSG_SEGMENT_LEN
        p = tiuart.parse_packet(pkt)
        self.assertEqual((p.frame_number, p.time_cpu_cycles, p.num_tlvs, p.platform_text), (7, 123456, 0, "a6843"))

    def test_stats_tlv(self):
        p = tiuart.parse_packet(_stream(1, stats=True)[0][0])
        self.assertEqual(p.stats["interFrameProcessingMargin_us"], 4000)
        self.assertEqual(p.stats["activeFrameCPULoad_pct"], 5)

    def test_stream_split_anywhere_and_garbage(self):
        packets, _ = _stream(50)
        data = b"\x00garbage\x02\x01" + b"".join(packets)
        parser = tiuart.StreamParser()
        got = []
        for i in range(0, len(data), 7):                      # 7-byte reads split headers and magic words
            got += parser.feed(data[i:i + 7])
        self.assertEqual([p.frame_number for p in got], list(range(1, 51)))


class RateTest(unittest.TestCase):
    def _report(self, **kw):
        packets, times = _stream(**kw)
        parsed = [tiuart.parse_packet(b, t) for b, t in zip(packets, times)]
        return tiuart.rate_report(parsed)

    def test_200_hz_across_the_32_bit_wrap(self):
        rep = self._report(n=4000)                            # starts 0.3 s before the counter wraps
        self.assertAlmostEqual(rep.chip_rate_hz, 200.0, places=2)
        self.assertAlmostEqual(rep.chip_period_ms, 5.0, places=4)
        self.assertEqual(rep.frames_missing_on_uart, 0)

    def test_missing_packets_do_not_change_the_rate(self):
        rep = self._report(n=1000, skip={10, 11, 500})
        self.assertEqual(rep.frames_counted, 1000)
        self.assertEqual(rep.frames_missing_on_uart, 3)
        self.assertAlmostEqual(rep.chip_rate_hz, 200.0, places=2)

    def test_stale_header_of_the_previous_run_is_ignored(self):
        """Seen on the radar 2026-12-14: frame 101 of the old run, 3.3 s later frames 1, 2, ... of the new one."""
        packets, times = _stream(n=1500, period_s=0.010)
        parsed = [tiuart.parse_packet(b, t + 3.3) for b, t in zip(packets, times)]
        stale = tiuart.parse_packet(tiuart.build_packet(101, 0), 0.0)
        rep = tiuart.rate_report([stale] + parsed)
        self.assertAlmostEqual(rep.chip_rate_hz, 100.0, places=2)
        self.assertEqual(rep.frames_missing_on_uart, 0)

    def test_wrong_rate_is_seen(self):
        rep = self._report(n=500, period_s=0.010)
        self.assertAlmostEqual(rep.chip_rate_hz, 100.0, places=2)


class ReplyTest(unittest.TestCase):
    """The board's replies, as captured on 2026-12-14 (IWR6843AOP, demo 03.06.00.00)."""

    def test_classify(self):
        from radarpipe.cfgverify import probe
        cases = [("frameCfg 0 2 4 0 5 1 0", "frameCfg 0 2 4 0 5 1 0\r\nDone\r\nmmwDemo:/>", probe.OK),
                 ("profileCfgX 0 60", "'profileCfgX' is not recognized as a CLI command\nmmwDemo:/>", probe.UNKNOWN),
                 ("frameCfg 0 2 4 0 5 1", "Error: Invalid usage of the CLI command\nError -1\nmmwDemo:/>", probe.ERROR),
                 ("sensorStart", "Debug: Init Calibration Status = 0x1ffe\nError -1\nmmwDemo:/>", probe.ERROR),
                 ("queryDemoStatus", "", probe.SILENT)]
        for command, raw, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(probe.classify(command, raw)[0], expected)

    def test_send_config_rows_are_what_goes_out(self):
        from radarpipe.cfgverify import probe
        from radarpipe.io.radar_cli import RadarCLI
        cli = RadarCLI.__new__(RadarCLI)
        cli.port = ti_reference._FakeRadarPort()
        rec = probe.Recorder(cli)
        commands = RadarConfig.from_commands(read_commands(V2)).capture_commands(0)
        cli.send_config(commands)
        rec.close()
        self.assertEqual([r.command for r in rec.rows], commands)
        self.assertEqual(b"".join(r.sent for r in rec.rows), bytes(cli.port.written))
        self.assertTrue(all(r.status == probe.OK for r in rec.rows))


class RawDataRateTest(unittest.TestCase):
    """The frame rate read from the DCA1000 stream: bursts of 34 packets every frame period, packets delivered late
    by the PC now and then (never early), one burst split in two."""

    def _stream(self, hz, seconds=4.0, seed=1):
        import numpy as np
        rng = np.random.default_rng(seed)
        times, sizes = [], []
        for k in range(int(seconds * hz)):
            start = k / hz
            for p in range(34):
                delay = rng.exponential(0.0003) if rng.random() < 0.05 else 0.0
                times.append(start + p * 25e-6 + delay + rng.normal(0, 5e-6))
                sizes.append(1456)
        times = np.sort(np.array(times))
        sizes = np.array(sizes)
        return times, np.concatenate([[0], np.cumsum(sizes)[:-1]]), sizes

    def test_200_and_100_hz(self):
        for hz in (200.0, 100.0, 50.0):
            with self.subTest(hz=hz):
                rep = lvds.analyse(*self._stream(hz))
                self.assertAlmostEqual(rep.frame_rate_hz, hz, delta=0.02 * hz / 100)
                self.assertEqual(rep.lost_packets, 0)
                self.assertAlmostEqual(rep.bytes_per_frame, 34 * 1456, delta=34 * 1456 * 0.01)

    def test_picture_counts_blocks_and_ignores_a_lone_late_packet(self):
        import numpy as np
        t = np.concatenate([k * 5.0 + np.arange(34) * 0.025 for k in range(20)] + [[52.5]])   # a stray packet between frames
        starts = lvds.block_starts(t)
        self.assertEqual(len(starts), 20)
        self.assertAlmostEqual((starts[-1] - starts[0]) / 19, 5.0, places=2)

    def test_nothing_received_shows_nothing(self):
        import numpy as np
        self.assertIsNone(lvds.scope(np.zeros(0)))
        self.assertEqual(len(lvds.block_starts(np.zeros(0))), 0)

    def test_too_short_is_none(self):
        import numpy as np
        self.assertIsNone(lvds.analyse(np.arange(5) * 1.0, np.arange(5) * 1456, np.full(5, 1456)))


class DescribeTest(unittest.TestCase):
    def test_v2_is_200_hz(self):
        text = "\n".join(session.describe(RadarConfig.from_commands(read_commands(V2))))
        self.assertIn("frame rate 200.000 Hz", text)
        self.assertIn("49152 bytes per frame", text)


@unittest.skipUnless(ti_reference.find_ti_parser(), "TI radar_toolbox not installed under C:/ti")
class TICodeTest(unittest.TestCase):
    def test_radarpipe_writes_what_ti_visualizer_writes(self):
        for cfg in (V2, ROOT / "configs" / "wave_bp.cfg", ROOT / "configs" / "base_line.cfg"):
            with self.subTest(cfg=cfg.name):
                self.assertTrue(ti_reference.compare(cfg).identical_bytes)

    def test_a_changed_command_is_reported(self):
        cmp = ti_reference.compare(V2)
        self.assertEqual(cmp.differences, [])
        fake = ti_reference.Comparison(cmp.ti_parser, cmp.ti_lines, cmp.rp_lines, False,
                                       [(12, "frameCfg 0 2 4 0 5 1 0", "frameCfg 0 2 4 0 10 1 0")])
        self.assertIn("1 line(s) differ", "\n".join(fake.lines()))


if __name__ == "__main__":
    unittest.main()
