"""Label-free physics check of the Model A chain on the team's existing 60 GHz recordings.
Read-only on the project; everything derived is printed."""
import sys, json
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, r"D:\MMWAVE\blood_pressure_source\trial_v1\src")
from radarpipe.io.recording import Recording
from radarpipe.dsp import spectral, slowtime as st, filters, heart_rate
from radarpipe.bp import beats as bt

ROOT = Path(r"D:\MMWAVE\blood_pressure_source\trial_v1\recordings")
np.set_printoptions(precision=3, suppress=True, linewidth=160)


def channels_of(rec, chunk=1000):
    cfg, n = rec.config, rec.num_frames
    out = []
    for s in range(0, n, chunk):
        rng = spectral.range_fft(rec.cube(slice(s, min(n, s + chunk))), cfg.num_range_bins)
        out.append(st.virtual_channels(rng, cfg.chirps_per_loop)[:, :, :40])   # first 40 bins = 1.76 m
    return np.concatenate(out)


def bp(x, fs, band, order=2):
    return filters.bandpass(x, fs, band, order=order)


def comb_fraction(x, fs, f0, band=(0.8, 10.0), half=0.12):
    """share of band power lying within +-half Hz of harmonics of f0."""
    f, p = signal.welch(x, fs, nperseg=min(len(x), int(20 * fs)), noverlap=None, nfft=1 << 16)
    inb = (f >= band[0]) & (f <= band[1])
    k = np.round(f / f0)
    near = inb & (k >= 1) & (np.abs(f - k * f0) <= half)
    return float(p[near].sum() / p[inb].sum()), f, p


def harmonic_snr(f, p, f0, kmax=6, half=0.1):
    out = []
    for k in range(1, kmax + 1):
        sig_ = p[(np.abs(f - k * f0) <= half)].max()
        # floor: median of the power between harmonics k-0.5 .. k+0.5 excluding +-0.2 Hz
        m = (f > (k - 0.5) * f0) & (f < (k + 0.5) * f0) & (np.abs(f - k * f0) > 0.2)
        out.append(10 * np.log10(sig_ / (np.median(p[m]) + 1e-30)))
    return np.array(out)


def beats_of(pulse, fs, f_hr, tol=0.3, cos_min=0.8):
    peaks = bt.ampd(pulse, max_scale=int(1.5 * fs))
    l_r = fs / f_hr
    if len(peaks) < 3:
        return peaks, np.zeros(len(peaks), bool), l_r
    ok = bt.interval_ok(peaks, l_r, tol) & (np.nan_to_num(bt.pca_similarity(pulse, peaks, int(l_r / 2))) >= cos_min)
    return peaks, ok, l_r


def template(pulse, peaks, l_r, n=100):
    h = int(l_r / 2)
    stack = []
    for p in peaks:
        if p - h < 0 or p + h >= len(pulse):
            continue
        w = pulse[p - h:p + h]
        w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(w)), w)
        w = w - w.mean()
        stack.append(w / (np.ptp(w) + 1e-12))
    stack = np.array(stack)
    return (np.median(stack, axis=0) if len(stack) else np.zeros(n)), stack


def features(t):
    """upstroke fraction + widths before/after peak at 25/50/75 % (fractions of beat length)."""
    n = len(t)
    pk = int(np.argmax(t))
    foot = int(np.argmin(t[:pk + 1])) if pk > 0 else 0
    out = [(pk - foot) / n]
    ncross = []
    for x in (0.25, 0.5, 0.75):
        h = t.min() + x * (t.max() - t.min())
        s = np.sign(t - h)
        cr = np.flatnonzero(np.diff(s) != 0)
        ncross.append(len(cr))
        before = cr[cr < pk]
        after = cr[cr >= pk]
        out.append((pk - before[-1]) / n if len(before) else np.nan)
        out.append((after[0] - pk) / n if len(after) else np.nan)
    return np.array(out), ncross


def analyse(name):
    rec = Recording.load(ROOT / name)
    cfg = rec.config
    fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
    ch = channels_of(rec)
    T = ch.shape[0] / fs
    r = cfg.range_axis_m[:ch.shape[2]]
    mp = st.moving_power(ch)
    gate = (r >= 0.06) & (r <= 1.7)
    b = int(np.argmax(np.where(gate, mp, 0)))
    static = np.abs(ch.mean(axis=0)).mean(axis=0)
    print(f"\n================ {name}: {ch.shape[0]} frames, {T:.1f} s, fs {fs:.0f} Hz, lambda {lam*1e3:.3f} mm")
    print(f"person bin {b} ({r[b]:.3f} m); moving power dB rel. max at bins b-2..b+2:",
          np.round(10 * np.log10(mp[b - 2:b + 3] / mp[b]), 1))
    z, centre, radius, disp, w = st.site_signal(ch[:, :, b], lam)
    resid = np.std(np.abs(z - centre)) / radius
    ph = np.unwrap(np.angle(z - centre))
    print(f"eigen-combined: radius {radius:.1f}, |centre|/radius {abs(centre)/radius:.2f}, radial spread/radius {resid:.3f}, "
          f"phase span {np.ptp(ph):.1f} rad = {np.ptp(ph)/(2*np.pi):.2f} turns, displacement p-p {np.ptp(disp):.2f} mm")
    # breathing
    f, p = signal.welch(disp, fs, nperseg=min(len(disp), int(30 * fs)), nfft=1 << 17)
    m = (f >= 0.08) & (f <= 0.7)
    f_br = f[m][np.argmax(p[m])]
    br_amp = np.ptp(filters.bandpass(disp, fs, (0.08, 0.7), order=2))
    print(f"breathing: {f_br*60:.1f} /min, p-p {br_amp:.2f} mm")
    # stationarity gate per 20 s segment (team's function, lags 2-10 and 2-8 s)
    seg = int(20 * fs)
    gates = []
    for s in range(0, len(disp) - seg + 1, seg):
        zs, cs, rs, ds, ws = st.site_signal(ch[s:s + seg, :, b], lam)
        gates.append((st.stationarity(ds, fs, (2, 10)), st.stationarity(ds, fs, (2, 8)), np.ptp(ds)))
    print("stationarity per 20 s segment (max ACF lag 2-10 s, 2-8 s, p-p mm):", np.round(gates, 2).tolist())
    # pulse band
    pulse = bp(disp, fs, (0.8, 10.0), 2)
    pulse_e = pulse[int(fs):-int(fs)]
    f_hr = st.dominant_rate_hz(pulse, fs, (0.8, 3.0))
    hr = heart_rate.estimate(ch[:, :, max(1, b - 1):b + 2], fs, lam)
    print(f"pulse band 0.8-10 Hz: rms {pulse_e.std()*1e3:.0f} um, p-p(5-95%) {np.subtract(*np.percentile(pulse_e,[97.5,2.5]))*1e3:.0f} um; "
          f"spectral-peak rate {f_hr*60:.1f} /min; tracker {hr.bpm if hr else float('nan'):.1f} /min (conf {hr.confidence if hr else float('nan'):.2f}); "
          f"f_hr/f_br = {f_hr/f_br:.2f}")
    frac, ff, pp = comb_fraction(pulse_e, fs, f_hr)
    frac_b, _, _ = comb_fraction(pulse_e, fs, f_br)
    print(f"share of 0.8-10 Hz power on the heart-rate comb (+-0.12 Hz): {frac:.2f}; on the breathing-rate comb: {frac_b:.2f}")
    print("heart harmonic SNR dB (k=1..6) over the inter-harmonic floor:", np.round(harmonic_snr(ff, pp, f_hr), 1))
    # power split by sub-band
    for lo, hi in ((0.8, 3), (3, 6), (6, 10), (10, 30)):
        x = filters.bandpass(disp, fs, (lo, hi), order=2)[int(fs):-int(fs)]
        print(f"   band {lo}-{hi} Hz rms {x.std()*1e3:.1f} um", end=";")
    print()
    # beats
    peaks, ok, l_r = beats_of(pulse, fs, f_hr)
    print(f"AMPD peaks {len(peaks)} ({len(peaks)/T*60:.0f}/min), kept by interval(0.3)+cosine(0.8): {ok.sum()} ({ok.mean()*100:.0f} %)")
    kept = peaks[ok]
    tpl, stack = template(pulse, kept, l_r)
    if len(stack) >= 8:
        cs = stack @ tpl / (np.linalg.norm(stack, axis=1) * np.linalg.norm(tpl) + 1e-12)
        h = len(stack) // 2
        t1, t2 = np.median(stack[:h], axis=0), np.median(stack[h:], axis=0)
        odd, even = np.median(stack[0::2], axis=0), np.median(stack[1::2], axis=0)
        f1, n1 = features(t1); f2, n2 = features(t2); fa, na = features(tpl)
        print(f"beats in template {len(stack)}; median cosine to template {np.median(cs):.2f}; corr(first half, second half) {np.corrcoef(t1,t2)[0,1]:.3f}; "
              f"corr(odd, even) {np.corrcoef(odd,even)[0,1]:.3f}")
        print("features [upstroke, w25-, w25+, w50-, w50+, w75-, w75+] full :", np.round(fa, 3), "level crossings at 25/50/75 %:", na)
        print("                                                   half 1 :", np.round(f1, 3))
        print("                                                   half 2 :", np.round(f2, 3))
    # ---- spatial-mixture test: same beats, templates per range bin and per virtual channel
    if len(kept) >= 8:
        def tpl_of(zc):
            c, rad = st.circle_fit(zc)
            d = signal.detrend(st.displacement_mm(zc, lam, c))
            q = bp(d, fs, (0.8, 10.0), 2)
            t, s_ = template(q, kept, l_r)
            return t, np.std(q[int(fs):-int(fs)]) * 1e3, np.std(np.abs(zc - c)) / rad
        ref = tpl
        print("spatial test (templates cut at the SAME accepted peaks):")
        for bb in range(b - 2, b + 3):
            wv = st.principal_vector(ch[:, :, bb])
            t, rms, sp = tpl_of(ch[:, :, bb] @ wv.conj())
            print(f"   bin {bb} ({r[bb]:.2f} m) eigen-combined: corr with chosen-bin template {np.corrcoef(t, ref)[0,1]:+.2f}, pulse rms {rms:.0f} um, radial spread {sp:.2f}, rel power {10*np.log10(mp[bb]/mp[b]):+.1f} dB")
        cc, rr = [], []
        tps = []
        for c in range(ch.shape[1]):
            t, rms, sp = tpl_of(ch[:, c, b])
            tps.append(t); cc.append(np.corrcoef(t, ref)[0, 1]); rr.append(rms)
        tps = np.array(tps)
        pair = np.corrcoef(tps)[np.triu_indices(len(tps), 1)]
        print("   12 single virtual channels at the chosen bin: corr with combined template:", np.round(cc, 2))
        print(f"   pairwise template corr between channels: median {np.median(pair):.2f}, min {pair.min():.2f}; pulse rms per channel um: {np.round(rr,0)}")
        # two sub-apertures: per-TX groups (4 RX each) eigen-combined separately
        for g in range(3):
            sub = ch[:, 4 * g:4 * g + 4, b]
            wv = st.principal_vector(sub)
            t, rms, sp = tpl_of(sub @ wv.conj())
            f_, _ = features(t)
            print(f"   TX group {g}: corr {np.corrcoef(t, ref)[0,1]:+.2f}, features {np.round(f_,3)}")
    # ---- weight vector stability between 20 s segments
    ws = []
    for s in range(0, len(disp) - seg + 1, seg):
        ws.append(st.principal_vector(ch[s:s + seg, :, b]))
    if len(ws) >= 2:
        coh = [abs(np.vdot(ws[i], ws[i + 1])) for i in range(len(ws) - 1)]
        print("eigen-weight coherence |w_i^H w_i+1| between consecutive 20 s segments:", np.round(coh, 3))
        # template per segment with own weight
        tseg = []
        for i, s in enumerate(range(0, len(disp) - seg + 1, seg)):
            zs, cs, rs, ds, w_ = st.site_signal(ch[s:s + seg, :, b], lam)
            q = bp(ds, fs, (0.8, 10.0), 2)
            fh = st.dominant_rate_hz(q, fs, (0.8, 3.0))
            pk, okk, lr = beats_of(q, fs, fh)
            t, sk = template(q, pk[okk], lr)
            tseg.append(t)
            ft, nc = features(t)
            print(f"   segment {i}: rate {fh*60:.1f}/min, beats kept {okk.sum()}/{len(pk)}, features {np.round(ft,3)}")
        tseg = np.array(tseg)
        if len(tseg) >= 2:
            print("   template corr between segments:", np.round(np.corrcoef(tseg)[np.triu_indices(len(tseg), 1)], 2))
    return dict(name=name, b=b, fs=fs)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if (p / "adc_data.bin").exists())
    for n in names:
        try:
            analyse(n)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED", n, e)
