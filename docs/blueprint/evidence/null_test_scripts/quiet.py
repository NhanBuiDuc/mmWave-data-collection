import sys, numpy as np
from scipy import signal
sys.path.insert(0, r"C:\Users\nhanb\AppData\Local\Temp\claude\D--MMWAVE\d318dd2c-a9d2-4380-82c9-4f36c6c27097\scratchpad\refute")
import phys_check as pc
from phys_check import st, filters, bt, Recording, ROOT
rng = np.random.default_rng(1)
np.set_printoptions(precision=3, suppress=True, linewidth=170)
rec = Recording.load(ROOT / "20260928_184032"); cfg = rec.config; fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
ch = pc.channels_of(rec); b = 12
def surrogate(x):
    X = np.fft.rfft(x); ph = rng.uniform(0, 2*np.pi, len(X)); ph[0] = 0
    return np.fft.irfft(np.abs(X)*np.exp(1j*ph), len(x))
def run(pulse, f_hr):
    peaks, ok, l_r = pc.beats_of(pulse, fs, f_hr)
    tpl, stack = pc.template(pulse, peaks[ok], l_r)
    if len(stack) < 6: return None
    h = len(stack)//2
    t1, t2 = np.median(stack[:h],0), np.median(stack[h:],0)
    pk = int(np.argmax(tpl)); m = min(pk, len(tpl)-1-pk)
    sym = np.corrcoef(tpl[pk-m:pk], tpl[pk+m:pk:-1])[0,1] if m > 5 else np.nan
    return dict(n=len(stack), npk=len(peaks), split=np.corrcoef(t1,t2)[0,1], feat=pc.features(tpl)[0], sym=sym, tpl=tpl, l_r=l_r)
for name, s in (("quiet 20-40 s", slice(4000, 8000)), ("first 0-20 s", slice(0, 4000))):
    z, c, r, d, w = st.site_signal(ch[s, :, b], lam)
    pulse = pc.bp(d, fs, (0.8, 10.0), 2)
    hr = pc.heart_rate.estimate(ch[s, :, b-1:b+2], fs, lam)
    f_hr = hr.bpm/60
    real = run(pulse, f_hr)
    print(f"\n{name}: tracker {hr.bpm:.1f}/min; ", end="")
    if real is None:
        pk, ok, lr = pc.beats_of(pulse, fs, f_hr); print("beats kept", ok.sum(), "of", len(pk), "-> no template"); continue
    acf = st.autocorrelation(pulse); h = int(real['l_r']/2)
    a = np.concatenate([acf[h:0:-1], acf[:h]]); a = np.interp(np.linspace(0,1,100), np.linspace(0,1,len(a)), a)
    print(f"beats kept {real['n']} of {real['npk']}, split-half {real['split']:.3f}, mirror symmetry {real['sym']:.3f}, corr with ACF {np.corrcoef(real['tpl'], a)[0,1]:.3f}")
    print("   real features     ", np.round(real['feat'],3))
    res = [run(surrogate(pulse), f_hr) for _ in range(300)]
    ok = [x for x in res if x is not None]
    n_all = np.array([x['n'] if x else 0 for x in res])
    F = np.array([x['feat'] for x in ok]); sp = np.array([x['split'] for x in ok]); sy = np.array([x['sym'] for x in ok])
    tc = np.array([np.corrcoef(x['tpl'], real['tpl'])[0,1] for x in ok])
    print(f"   surrogates: template obtained in {len(ok)}/300; beats kept median {np.median(n_all):.0f} (5-95 %: {np.percentile(n_all,5):.0f}-{np.percentile(n_all,95):.0f})")
    print(f"   surrogate split-half median {np.median(sp):.3f} (5-95 %: {np.percentile(sp,5):.3f}-{np.percentile(sp,95):.3f}); mirror symmetry median {np.nanmedian(sy):.3f}; corr with real template median {np.median(tc):.3f} (5-95 %: {np.percentile(tc,5):.3f}-{np.percentile(tc,95):.3f})")
    print("   surrogate features 5 % ", np.round(np.nanpercentile(F,5,0),3))
    print("   surrogate features 95 %", np.round(np.nanpercentile(F,95,0),3))
    inside = (real['feat'] >= np.nanpercentile(F,5,0)) & (real['feat'] <= np.nanpercentile(F,95,0))
    print("   real feature inside surrogate 5-95 % band:", inside)
