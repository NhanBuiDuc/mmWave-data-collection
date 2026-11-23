"""Null tests of the Model A chain (AMPD -> interval rule -> PCA cosine -> median template -> features).
1. Is the template just the autocorrelation function of the band-passed signal?
2. Phase-randomised surrogates of the team's clean recording (same power spectrum, no beat shape):
   how many beats survive, how repeatable is the split-half template, where do the features fall?
3. Pure non-cardiac inputs (band-passed 1/f^2 sway noise; breathing-only with DC-offset error).
"""
import sys
import numpy as np
from scipy import signal
sys.path.insert(0, r"C:\Users\nhanb\AppData\Local\Temp\claude\D--MMWAVE\d318dd2c-a9d2-4380-82c9-4f36c6c27097\scratchpad\refute")
import phys_check as pc
from phys_check import st, filters, bt, Recording, ROOT

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True, linewidth=170)


def chain(pulse, fs, f_hr=None, n_min=0):
    if f_hr is None:
        f_hr = st.dominant_rate_hz(pulse, fs, (0.8, 3.0))
    peaks, ok, l_r = pc.beats_of(pulse, fs, f_hr)
    tpl, stack = pc.template(pulse, peaks[ok], l_r)
    if len(stack) < 6:
        return dict(n=len(stack), n_peaks=len(peaks), f_hr=f_hr)
    h = len(stack) // 2
    t1, t2 = np.median(stack[:h], 0), np.median(stack[h:], 0)
    f, nc = pc.features(tpl)
    f1, _ = pc.features(t1)
    f2, _ = pc.features(t2)
    return dict(n=len(stack), n_peaks=len(peaks), f_hr=f_hr, split=np.corrcoef(t1, t2)[0, 1], tpl=tpl, feat=f, f1=f1, f2=f2, l_r=l_r)


def surrogate(x):
    X = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), len(x))


# ---------------- real recording
rec = Recording.load(ROOT / "20260928_184032")
cfg = rec.config
fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
ch = pc.channels_of(rec)
b = 12
z, centre, radius, disp, w = st.site_signal(ch[:, :, b], lam)
pulse = pc.bp(disp, fs, (0.8, 10.0), 2)
real = chain(pulse, fs, 63.5 / 60)
print("REAL 184032 (tracker rate 63.5/min): beats kept", real["n"], "of", real["n_peaks"], "split-half corr %.3f" % real["split"])
print("   features", np.round(real["feat"], 3))
# 1. template vs autocorrelation
acf = st.autocorrelation(pulse)
l_r = real["l_r"]; h = int(l_r / 2)
acf_sym = np.concatenate([acf[h:0:-1], acf[:h]])
acf_rs = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(acf_sym)), acf_sym)
print("   corr(template, autocorrelation function of the pulse-band signal over +-half beat) = %.3f" % np.corrcoef(real["tpl"], acf_rs)[0, 1])
fa, _ = pc.features(acf_rs - acf_rs.mean())
print("   features of the ACF itself", np.round(fa, 3))
# time-asymmetry of template: corr with its own mirror image about the peak
t = real["tpl"]; pk = int(np.argmax(t)); m = min(pk, len(t) - 1 - pk)
print("   template mirror symmetry about its peak: corr(left, reversed right) = %.3f over +-%d samples" % (np.corrcoef(t[pk - m:pk], t[pk + m:pk:-1])[0, 1], m))

# 2. phase-randomised surrogates
res = [chain(surrogate(pulse), fs, 63.5 / 60) for _ in range(300)]
n = np.array([r["n"] for r in res])
ok = [r for r in res if "split" in r]
sp = np.array([r["split"] for r in ok])
F = np.array([r["feat"] for r in ok])
print("\nPHASE-RANDOMISED SURROGATES of the same signal (same spectrum, beat shape destroyed), 300 draws, same rate given:")
print("   beats kept: median %d (5-95 %%: %d-%d); real = %d" % (np.median(n), *np.percentile(n, [5, 95]), real["n"]))
print("   share of surrogates with >= real number of beats: %.2f" % np.mean(n >= real["n"]))
print("   split-half template corr: median %.3f (5-95 %%: %.3f-%.3f); real = %.3f" % (np.median(sp), *np.percentile(sp, [5, 95]), real["split"]))
print("   features median ", np.round(np.nanmedian(F, 0), 3))
print("   features 5 %     ", np.round(np.nanpercentile(F, 5, 0), 3))
print("   features 95 %    ", np.round(np.nanpercentile(F, 95, 0), 3))
print("   real             ", np.round(real["feat"], 3))
tc = np.array([np.corrcoef(r["tpl"], real["tpl"])[0, 1] for r in ok])
print("   corr(surrogate template, real template): median %.3f (5-95 %%: %.3f-%.3f)" % (np.median(tc), *np.percentile(tc, [5, 95])))

# 3a. pure sway noise 1/f^2, 60 s, band-passed, no cardiac component at all
print("\nNON-CARDIAC INPUT A: 60 s of 1/f^2 'sway' noise through the same 0.8-10 Hz filter (200 draws), rate from the spectral peak:")
N = int(60 * fs)
out = []
for _ in range(200):
    wn = rng.standard_normal(N)
    X = np.fft.rfft(wn); f = np.fft.rfftfreq(N, 1 / fs); X[1:] /= f[1:]; X[0] = 0
    x = pc.bp(np.fft.irfft(X, N), fs, (0.8, 10.0), 2)
    out.append(chain(x, fs))
n = np.array([r["n"] for r in out]); okk = [r for r in out if "split" in r]
print("   beats kept: median %d (5-95 %%: %d-%d); share of draws with >= 20 beats: %.2f" % (np.median(n), *np.percentile(n, [5, 95]), np.mean(n >= 20)))
if okk:
    sp = np.array([r["split"] for r in okk]); F = np.array([r["feat"] for r in okk])
    print("   split-half corr median %.3f (5-95 %%: %.3f-%.3f); 'rate' median %.0f /min" % (np.median(sp), *np.percentile(sp, [5, 95]), 60 * np.median([r["f_hr"] for r in okk])))
    print("   features median", np.round(np.nanmedian(F, 0), 3))

# 3b. breathing only + residual DC-offset error -> spurious pulse-band signal (no heartbeat)
print("\nNON-CARDIAC INPUT B: breathing only (no heartbeat), phase demodulated with a DC-offset error eps (fraction of radius):")
tt = np.arange(N) / fs
for (amp_mm, f_b, label) in ((2.0, 0.25, "rest 4 mm p-p, 15/min"), (4.0, 0.25, "rest 8 mm p-p, 15/min"), (8.0, 0.5, "recovery 16 mm p-p, 30/min")):
    # non-sinusoidal breathing: fundamental + 20 % 2nd + 8 % 3rd harmonic
    d = amp_mm * (np.sin(2 * np.pi * f_b * tt) + 0.2 * np.sin(2 * np.pi * 2 * f_b * tt + 1.0) + 0.08 * np.sin(2 * np.pi * 3 * f_b * tt + 2.0))
    row = []
    for eps in (0.0, 0.05, 0.1, 0.2, 0.3):
        zz = np.exp(1j * 4 * np.pi * d * 1e-3 / lam) + eps * np.exp(1j * 0.7)
        dd = signal.detrend(st.displacement_mm(zz, lam, 0j))
        q = pc.bp(dd, fs, (0.8, 10.0), 2)[int(fs):-int(fs)]
        row.append(q.std() * 1e3)
    print("   %-28s pulse-band rms (um) for eps = 0, 0.05, 0.1, 0.2, 0.3 :" % label, np.round(row, 0))
print("   (for scale: measured pulse-band rms of the clean recording = %.0f um; measured radial spread/radius there = 0.28)" % (pulse[int(fs):-int(fs)].std() * 1e3))

# 4. filter-imprinted heart-rate dependence of a FIXED true beat shape
print("\nFIXED BEAT SHAPE, different heart rates, through the fixed 0.8-10 Hz filter (noise-free, shape identical in beat-fraction units):")
def beat_shape(phase):  # asymmetric pulse, period 1
    return np.exp(-0.5 * ((phase - 0.25) / 0.07) ** 2) + 0.35 * np.exp(-0.5 * ((phase - 0.55) / 0.10) ** 2)
for hr in (50, 60, 75, 90, 120, 150):
    f0 = hr / 60
    x = beat_shape((tt * f0) % 1.0)
    q = pc.bp(x, fs, (0.8, 10.0), 2)
    r = chain(q, fs, f0)
    print("   HR %3d /min: features" % hr, np.round(r["feat"], 3) if "feat" in r else r)
