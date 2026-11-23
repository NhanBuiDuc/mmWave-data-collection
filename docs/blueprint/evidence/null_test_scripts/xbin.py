import sys, numpy as np
from scipy import signal
sys.path.insert(0, r"C:\Users\nhanb\AppData\Local\Temp\claude\D--MMWAVE\d318dd2c-a9d2-4380-82c9-4f36c6c27097\scratchpad\refute")
import phys_check as pc
from phys_check import st, filters, Recording, ROOT
np.set_printoptions(precision=2, suppress=True, linewidth=170)
rec = Recording.load(ROOT / "20260928_184032"); cfg = rec.config; fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
ch = pc.channels_of(rec); b = 12
D, P = [], []
for bb in range(b-3, b+4):
    z, c, r, d, w = st.site_signal(ch[:, :, bb], lam)
    D.append(d); P.append(pc.bp(d, fs, (0.8, 10.0), 2))
D, P = np.array(D), np.array(P)
e = slice(int(fs), -int(fs))
print("bins", list(range(b-3, b+4)), "ranges m", np.round(cfg.range_axis_m[b-3:b+4], 2))
print("time-series corr of pulse-band (0.8-10 Hz) displacement between range bins:\n", np.corrcoef(P[:, e]))
print("time-series corr of raw (breathing-dominated) displacement between range bins:\n", np.corrcoef(D))
for lo, hi in ((0.8, 3), (3, 10), (10, 30)):
    Q = np.array([filters.bandpass(d, fs, (lo, hi), order=2)[e] for d in D])
    c = np.corrcoef(Q)
    print(f"band {lo}-{hi} Hz: corr of chosen bin with bins b-3..b+3:", c[3])
# per-channel time series at chosen bin
Pc = []
for k in range(12):
    zc = ch[:, k, b]; c, r = st.circle_fit(zc)
    Pc.append(pc.bp(signal.detrend(st.displacement_mm(zc, lam, c)), fs, (0.8, 10.0), 2)[e])
cc = np.corrcoef(np.array(Pc))
print("pulse-band time-series corr between the 12 single channels: median %.2f min %.2f" % (np.median(cc[np.triu_indices(12,1)]), cc[np.triu_indices(12,1)].min()))
# segment split: first 20 s (with large excursion) vs last 20 s
for s in (slice(0, 4000), slice(4000, 8000)):
    z, c, r, d, w = st.site_signal(ch[s, :, b], lam)
    q = pc.bp(d, fs, (0.8, 10.0), 2)[e]
    f_hr = 63.5/60
    fr, f, p = pc.comb_fraction(q, fs, f_hr)
    print(f"segment {s.start//200}-{s.stop//200} s: disp p-p {np.ptp(d):.2f} mm, pulse-band rms {q.std()*1e3:.0f} um, share on HR comb {fr:.2f}, radial spread/radius {np.std(np.abs(z-c))/r:.2f}, harmonic SNR dB {np.round(pc.harmonic_snr(f,p,f_hr),1)}")
    for lo, hi in ((0.8, 3), (3, 6), (6, 10), (10, 30)):
        x = filters.bandpass(d, fs, (lo, hi), order=2)[e]
        print(f"     {lo}-{hi} Hz rms {x.std()*1e3:.1f} um", end="")
    print()
