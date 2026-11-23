"""Check the profile of a radar cfg against the limits of the IWR6843 chip and of the TI SDK 3.6.

    python scripts/cfg_limits.py configs/base_line.cfg configs/wave_bp.cfg
    python scripts/cfg_limits.py --profile "profileCfg 0 60 10 6 34.4 0 0 116 1 128 5000 0 0 158" --frame "frameCfg 0 2 4 0 5 1 0"

Five groups, the number printed is the cfg's, the limit and its source are printed beside it:
  ramp timing      idle / ADC start / ramp end inside the ranges of rlProfileCfg_t (DFP 2.4.18.01, rl_sensor.h);
                   ADC window inside the ramp; the chirps of a frame fit in the frame period
  ADC start time   the code the SDK CLI makes of it (cli_mmwave.c: truncated to 10 ns units)
  IF bandwidth     highest IF of the range axis and of the farthest target against the sampling rate and the
                   10 MHz IF bandwidth of the datasheet; samples against the 32 kB ADC memory
  frequency band   start frequency code and the end of the ramp, with the slope code the chip really gets
  SDK              every command of the cfg exists in the SDK 3.6 xWR68xx demo CLI, and the slope code is even
                   (the DFP header asks for even codes on 60 GHz devices; the SDK CLI does not enforce it);
                   the loops of frameCfg are a multiple of 4. That last rule is measured, not read from TI:
                   on 2026-10-10 (scripts/hw_loop_test.py, IWR6843AOP, demo 03.06.00.00) cfgs with 4, 8, 12, 24 and
                   36 loops streamed with 1, 2 and 3 TX, and cfgs with 1, 6 and 18 loops never answered "Done" to
                   sensorStart. It is the loops that count, not the chirps of a frame: 2 TX x 6 loops (12 chirps)
                   and 2 TX x 18 loops (36 chirps) hung. Other loop counts (2, 3, 5, 16, 20 ...) were not tried.
It does not know the device: a cfg that passes can still overrun the chip's processing (see H1 / H2).
"""
import argparse
import re
import sys
from pathlib import Path

C = 299_792_458.0
LSB_FREQ_HZ = 2.7e9 / 2 ** 26                     # start frequency, 60 GHz devices
# commands the cfg may use: the xWR68xx demo table (mmw_cli.c) plus the shared CLI library (cli_mmwave.c)
SDK_COMMANDS = {"sensorStart", "sensorStop", "guiMonitor", "cfarCfg", "multiObjBeamForming", "calibDcRangeSig",
                "clutterRemoval", "adcbufCfg", "compRangeBiasAndRxChanPhase", "measureRangeBiasAndRxChanPhase",
                "aoaFovCfg", "cfarFovCfg", "extendedMaxVelocity", "bpmCfg", "CQRxSatMonitor", "CQSigImgMonitor",
                "analogMonitor", "lvdsStreamCfg", "configDataPort", "queryDemoStatus", "calibData",
                "dfeDataOutputMode", "channelCfg", "adcCfg", "lowPower", "profileCfg", "chirpCfg", "frameCfg", "flushCfg"}


def rows_for(profile: str, frame: str, commands: list[str]) -> list[tuple[str, str, str, bool, str]]:
    p = profile.split()
    start_ghz, idle, adc_start, ramp, slope = (float(p[i]) for i in (2, 3, 4, 5, 8))
    n, fs_ksps = int(p[10]), float(p[11])
    fs = fs_ksps * 1e3
    idle_c, adc_c, ramp_c = int(idle * 100), int(adc_start * 100), int(ramp * 100)         # SDK CLI truncation
    slope_c = int(slope * 2 ** 26 / (2.7e3 * 900))
    start_c = int(start_ghz * 2 ** 26 / 2.7)
    slope_real = slope_c * 36.2101 / 1e3                     # MHz/us (36.21 kHz/us per code)
    window_us = n / fs * 1e6
    start_real = start_c * LSB_FREQ_HZ / 1e9
    sweep_end = start_real + slope_real * ramp_c / 100 / 1e3
    f = frame.split()
    loops, period_ms = int(f[3]), float(f[5])
    chirps = (int(f[2]) - int(f[1]) + 1) * loops
    out = []
    add = lambda group, item, value, ok, limit: out.append((group, item, value, ok, limit))
    add("ramp timing", "idle time", f"{idle:g} us (code {idle_c})", 250 <= idle_c <= 524287, "2.5 .. 5242 us; rl_sensor.h idleTimeConst")
    add("ramp timing", "ramp end time", f"{ramp:g} us (code {ramp_c})", 2 <= ramp_c <= 500000, "0.02 .. 5000 us; rl_sensor.h rampEndTime")
    add("ramp timing", "ADC window inside the ramp", f"{adc_start:g} + {window_us:.1f} = {adc_start + window_us:.1f} us of {ramp:g}",
        adc_start + window_us <= ramp, "ADC start + samples / rate <= ramp end")
    add("ramp timing", "chirps inside the frame", f"{chirps} x {idle + ramp:g} = {chirps * (idle + ramp) / 1e3:.2f} ms of {period_ms:g}",
        chirps * (idle + ramp) / 1e3 < period_ms, "chirps x (idle + ramp) < frame period")
    add("ADC start time", "ADC start time", f"{adc_start:g} us (code {adc_c})", 0 <= adc_c <= 4095, "0 .. 40.95 us; rl_sensor.h adcStartTimeConst")
    add("IF bandwidth", "sampling rate", f"{fs / 1e6:g} Msps complex 1x", 2e6 <= fs <= 12.5e6, "<= 12.5 Msps complex 1x; datasheet 7.9")
    f_if_axis = fs                                            # complex 1x: the range axis spans fs
    add("IF bandwidth", "highest IF of the range axis", f"{f_if_axis / 1e6:.2f} MHz", f_if_axis <= 10e6, "<= 10 MHz IF bandwidth; datasheet 7.9")
    f_far = 2 * slope_real * 1e12 * 4.5 / C
    add("IF bandwidth", "IF of a target at 4.5 m", f"{f_far / 1e6:.2f} MHz = {100 * f_far / fs:.0f} % of the sampling rate",
        f_far < 0.9 * fs, "< 0.9 x rate: the project's own rule (docs/SPEC_radar_cfg_lit.md T2), not a TI figure")
    add("IF bandwidth", "samples per chirp", f"{n} x 4 RX x 4 byte = {n * 16} byte", n * 16 <= 32768, "<= 32 kB ADC memory; rl_sensor.h numAdcSamples")
    add("frequency band", "start frequency", f"{start_real:.6f} GHz (code {start_c}, {'even' if start_c % 2 == 0 else 'ODD'})",
        60.0 - 1e-3 <= start_real <= 64.0, "60 .. 64 GHz (1 kHz tolerance for the code's truncation); datasheet 7.9")
    add("frequency band", "end of the ramp", f"{sweep_end:.4f} GHz (sweep {sweep_end - start_real:.3f} GHz)", sweep_end <= 64.0,
        "total sweep inside 60 .. 64 GHz; rl_sensor.h rampEndTime")
    add("frequency band", "slope", f"{slope:g} -> code {slope_c} = {slope_real:.3f} MHz/us", 0 < slope_c <= 6905, "<= 250 MHz/us; rl_sensor.h freqSlopeConst")
    add("SDK compatibility", "slope code is even", f"code {slope_c}", slope_c % 2 == 0, "DFP header: only even numbers on 60 GHz devices")
    add("SDK compatibility", "loops a multiple of 4", f"{loops} loops", loops >= 4 and loops % 4 == 0,
        "demo 03.06 hangs at sensorStart otherwise; device test 2026-10-10: 4/8/12/24/36 run, 1/6/18 hang")
    unknown = sorted({line.split()[0] for line in commands if line.strip() and not line.startswith("%")} - SDK_COMMANDS)
    add("SDK compatibility", "commands known to the SDK 3.6 demo", "all" if not unknown else ", ".join(unknown), not unknown,
        "mmw_cli.c table + cli_mmwave.c")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cfg", nargs="*")
    ap.add_argument("--profile", help="a profileCfg line to check instead of a file")
    ap.add_argument("--frame", default="frameCfg 0 2 4 0 5 1 0")
    a = ap.parse_args()
    jobs = []
    for path in a.cfg:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        jobs.append((path, next(l for l in lines if l.startswith("profileCfg")), next(l for l in lines if l.startswith("frameCfg")), lines))
    if a.profile:
        jobs.append(("(command line)", a.profile, a.frame, []))
    bad = 0
    for name, profile, frame, lines in jobs:
        print(f"\n{name}\n  {profile}")
        for group, item, value, ok, limit in rows_for(profile, frame, lines):
            bad += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {group:<18} {item:<32} {value:<58} [{limit}]")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
