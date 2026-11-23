"""How much SNR can the chest signal lose before the heartbeat measurement changes?

    python scripts/snr_margin.py recordings/sessions/<session> [--start <frame> | --scan 12] [--frames 4000]

--scan N cuts N evenly spaced windows and takes the one with the clearest heartbeat (highest
confidence of radarpipe.dsp.heart_rate among windows whose heart-band signal is 20-500 um rms:
smaller means nobody sits there, larger means the body moves), so that it is not picked by hand.

Takes the chest bins of a real recording, adds receiver noise worth `loss` dB of SNR to them (noise
power = (10^(loss/10) - 1) x the noise measured on that bin from consecutive loops of the same TX/RX,
divided by the number of loops that are averaged), and compares the result with the unchanged
recording: displacement in the heart band (0.8-3 Hz), its correlation and RMS difference, and the
heart rate from radarpipe.dsp.heart_rate. A loss that leaves both unchanged cannot be what limits
the measurement. This tests the consequence of an SNR loss (for example a high-pass filter that
takes dB from the chest); it does not measure the filter itself (scripts/hpf_check.py does).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402

LOSSES_DB = (0, 6, 10, 14, 20, 30, 40, 50)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--start", type=int)
    ap.add_argument("--scan", type=int, default=12, help="without --start: windows to compare")
    ap.add_argument("--frames", type=int, default=4000, help="4000 = 20 s at 200 fps")
    ap.add_argument("--gate", type=float, nargs=2, default=(0.30, 0.70))
    ap.add_argument("--seeds", type=int, default=5, help="noise realisations per loss")
    ap.add_argument("--out", default=str(ROOT / "results" / "snr_margin"))
    a = ap.parse_args()

    rec = Recording.load(Path(a.session))
    cfg = rec.config
    fs, lam, loops = cfg.frame_rate_hz, cfg.wavelength_m, cfg.num_loops
    lo, hi = cfg.bin_gate(*a.gate)

    def window(start):
        stop = min(start + a.frames, rec.num_frames)
        x = np.concatenate([range_fft(split_tx(rec.cube(slice(f, min(f + 250, stop))), cfg.chirps_per_loop),
                                      cfg.num_range_bins).astype(np.complex64) for f in range(start, stop, 250)])
        return x, x.mean(1).reshape(len(x), -1, x.shape[-1])      # [frame, loop, tx, rx, bin], [frame, tx*rx, bin]

    def chest(chan):
        move = (np.abs(chan - chan.mean(0)) ** 2).mean((0, 1))
        return lo + int(np.argmax(move[lo:hi + 1]))

    def measure(c, b):
        d = slowtime.site_signal(c[:, :, b], lam)[3]
        body = slice(max(1, b - 1), b + 2)
        return bandpass(d, fs, (0.8, 3.0)) * 1e3, heart_rate.estimate(c[:, :, body], fs, lam, band=heart_rate.RESTING_BAND_HZ)

    if a.start is None:                       # the clearest heartbeat among a few evenly spaced windows
        scored = []
        for s0 in np.linspace(0, max(rec.num_frames - a.frames, 0), a.scan).astype(int):
            c0 = window(s0)[1]
            d0, h0 = measure(c0, chest(c0))
            rms0 = float(np.sqrt(np.mean(d0 ** 2)))
            if h0 and 20 <= rms0 <= 500:
                scored.append((h0.confidence, int(s0)))
        if not scored:
            raise SystemExit("no window with a heart-band signal of 20-500 um rms: nobody sits still in this recording")
        a.start = max(scored)[1]
    x, chan = window(a.start)
    stop = a.start + len(x)
    b = chest(chan)
    noise = (np.abs(x[:, 1:] - x[:, :-1]) ** 2 / 2).mean((0, 1, 2, 3))      # per chirp, per bin

    ref_d, ref_hr = measure(chan, b)
    rng = np.random.default_rng(0)
    rows = []
    for loss in LOSSES_DB:
        corr, rms, hr = [], [], []
        for _ in range(a.seeds if loss else 1):
            c = chan.copy()
            sigma = np.sqrt((10 ** (loss / 10) - 1) * noise[None, None, :] / loops / 2)
            c = c + sigma * (rng.standard_normal(c.shape) + 1j * rng.standard_normal(c.shape))
            d, h = measure(c.astype(np.complex64), b)
            corr.append(float(np.corrcoef(d, ref_d)[0, 1]))
            rms.append(float(np.sqrt(np.mean((d - ref_d) ** 2))))
            hr.append(h.bpm - ref_hr.bpm if h and ref_hr else float("nan"))
        rows.append({"loss_dB": loss, "heart_band_correlation": float(np.mean(corr)),
                     "rms_difference_um": float(np.mean(rms)), "heart_rate_change_per_min": float(np.mean(np.abs(hr)))})
    res = {"session": Path(a.session).name, "frames": [a.start, stop], "chest_bin": b,
           "chest_range_cm": float(cfg.range_axis_m[b] * 100),
           "heart_band_rms_um": float(np.sqrt(np.mean(ref_d ** 2))), "heart_rate_per_min": ref_hr.bpm if ref_hr else None,
           "rows": rows}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{res['session']}_{a.start}.json").write_text(json.dumps(res, indent=2))
    print(f"{res['session']} frames {a.start}-{stop}: chest bin {b} at {res['chest_range_cm']:.0f} cm, heart-band signal "
          f"{res['heart_band_rms_um']:.0f} um rms, heart rate {res['heart_rate_per_min']:.1f}/min")
    print("SNR loss dB | heart-band correlation | RMS difference um | heart rate change /min")
    for r in rows:
        print(f"{r['loss_dB']:11d} | {r['heart_band_correlation']:22.4f} | {r['rms_difference_um']:17.2f} | "
              f"{r['heart_rate_change_per_min']:.2f}")


if __name__ == "__main__":
    main()
