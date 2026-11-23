"""Bounded diagnosis: which range bin, channel and phase processing make the radar heart rate agree better with
the Polar H10, on the same raw ADC (results/hr_diagnosis/report.md).

    python scripts/hr_diagnosis.py extract <recording> --person P      one pass over adc_data.bin -> cache/<P>.npz
    python scripts/hr_diagnosis.py run --person P [--drop-last 60] [--variants a,b]   -> runs/<P>.json
    python scripts/hr_diagnosis.py summary                              metrics.csv, windows.csv, figures, LOPO

Baseline = the tracked estimator behind the earlier tables (scripts/hr_vs_h10.py, dsp/heart_rate.estimate,
band 0.8-2 Hz): 25 Hz slow time (loops averaged, then 8 frames averaged), chest bin per 60 s window = largest
moving power within 0.3-0.8 m, bins b-1..b+1 x 12 channels, circle centre per signal over the window, unwrapped
displacement, velocity spectra (8 s, hop 1 s) + 0.5 x 2nd harmonic summed over signals, Viterbi, median.
Windows: 60 s every 10 s; Minh 0-240 s. Polar: mean of the belt's HR packets in the window, packets moved 2.3 s
earlier (report delay). Variants change one step each (A bin offset, B channel, C phase, D rate).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).parent))
import hr_vs_h10 as H  # noqa: E402
from radarpipe.dsp import heart_rate as HR, slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording  # noqa: E402
from radarpipe.live.stream import Frame  # noqa: E402
from radarpipe.pose.estimate import responses  # noqa: E402

OUT = Path("results/hr_diagnosis")
BAND = (0.8, 2.0)
WIN_S, STEP_S = 60.0, 10.0
CHEST_M = (0.30, 0.80)
KEEP_M = (0.15, 1.00)          # bins kept in the cache: the chest region with room for offsets +-2 and the +-1 spread
DECIM = 8                      # 200 -> 25 Hz, as the baseline
PEOPLE = {"Nhan": ("nhan_20261015_151016", 0.0), "Thien": ("Thien_20261015_153230", 0.0), "Bao": ("Bao_20261015_154832", 0.0),
          "Manh": ("Manh_20261015_160608", 0.0), "Minh": ("Minh_20261015_162421", 60.0), "Nghi": ("Nghi_20261015_165642", 0.0)}
ROOT = Path("recordings/datarec/BP_RawADC_v2_candidate")


def folder(person: str) -> Path:
    return ROOT / f"{PEOPLE[person][0]}_IWR6843AOP_BP_RawADC_v2_candidate"


# ------------------------------------------------------------------ extract
def extract(person: str) -> None:
    rec = Recording.load(folder(person))
    cfg = rec.config
    lo, hi = cfg.range_bin(KEEP_M[0]), cfg.range_bin(KEEP_M[1]) + 1
    out = []
    chunk = 2000
    with (rec.path / ADC_FILE).open("rb") as f:
        for start in range(0, rec.num_frames, chunk):
            k = min(chunk, rec.num_frames - start)
            frames = [Frame(start + j, f.read(cfg.bytes_per_frame), 0) for j in range(k)]
            out.append(responses(frames, cfg)[:, :, lo:hi])
    x = np.concatenate(out)                                                    # [frame, 12, bin] at 200 Hz
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "cache" / f"{person}.npz", x=x, first_bin=lo, fs=cfg.frame_rate_hz, res=cfg.range_resolution_m,
             wavelength=cfg.wavelength_m)
    print(person, x.shape, "bins", lo, hi - 1)


# ------------------------------------------------------------------ estimator with switches
def signals(w, bins, chans, wavelength, centre="window", long_centres=None):
    out = []
    for b in bins:
        for c in chans:
            z = w[:, c, b].astype(np.complex128)
            if centre == "window":
                ctr = slowtime.circle_fit(z)[0]
            elif centre == "none":
                ctr = 0j
            else:
                ctr = long_centres[c, b]
            out.append(signal.detrend(slowtime.displacement_mm(z, wavelength, ctr)))
    return np.array(out)


def scores(disp, fs, phase="velocity"):
    """dsp/heart_rate.score_map with the velocity step switchable (phase='displacement' skips np.gradient)."""
    grid = HR.rate_grid(BAND)
    step = max(1, int(round(fs / HR.WORK_FS)))
    if step > 1:
        disp = signal.decimate(disp, step, axis=1, zero_phase=True)
        fs = fs / step
    y = np.gradient(disp, axis=1) if phase == "velocity" else disp
    x = bandpass(y, fs, (BAND[0], min(2 * BAND[1], 0.45 * fs)))
    n, hop = int(HR.STFT_S * fs), max(1, int(HR.HOP_S * fs))
    starts = np.arange(0, x.shape[1] - n + 1, hop)
    nfft = max(4096, 1 << int(np.ceil(np.log2(4 * n))))
    frames = np.stack([x[:, s:s + n] for s in starts], axis=1) * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, nfft, axis=-1))
    at = lambda hz: spec[..., np.minimum(np.rint(hz * nfft / fs).astype(int), spec.shape[-1] - 1)]  # noqa: E731
    sc = at(grid) + HR.HARMONIC_WEIGHT * at(2 * grid) * (2 * grid < fs / 2)
    sc = sc / (sc.max(axis=-1, keepdims=True) + 1e-12)
    total = sc.sum(axis=0)
    return total / (total.max(axis=-1, keepdims=True) + 1e-12)


def rate(total):
    grid = HR.rate_grid(BAND)
    return float(60 * np.median(grid[HR.track(total, grid)]))


VARIANTS = {"baseline": {}}
for o in (-2, -1, 1, 2):
    VARIANTS[f"A_bin{o:+d}"] = {"offset": o}
for c in range(12):
    VARIANTS[f"B_ch{c:02d}"] = {"chans": [c]}
VARIANTS["C1_no_centre"] = {"centre": "none"}
VARIANTS["C2_centre_whole_recording"] = {"centre": "long"}
VARIANTS["C3_displacement"] = {"phase": "displacement"}
VARIANTS["D_rate200"] = {"rate": 200}


def parse_combo(name: str) -> dict:
    """'combo:A_bin+1+C1_no_centre' -> merged settings of the named variants."""
    merged = {}
    for part in name.removeprefix("combo:").split("&"):
        merged.update(VARIANTS[part])
    return merged


# ------------------------------------------------------------------ run
def run(person: str, drop_last: float, names: list[str]) -> None:
    d = np.load(OUT / "cache" / f"{person}.npz")
    x200, first, fs200, res, wl = d["x"], int(d["first_bin"]), float(d["fs"]), float(d["res"]), float(d["wavelength"])
    n25 = x200.shape[0] // DECIM
    x25 = x200[:n25 * DECIM].reshape(n25, DECIM, *x200.shape[1:]).mean(1)           # the baseline's 25 Hz
    fs25 = fs200 / DECIM
    t_belt, hr_belt, _ = H.belt(folder(person))
    lo, hi = int(round(CHEST_M[0] / res)) - first, int(round(CHEST_M[1] / res)) - first
    end = x25.shape[0] / fs25 - drop_last
    still25 = x25[:int(end * fs25)]
    long25 = np.array([[slowtime.circle_fit(still25[:, c, b].astype(np.complex128))[0] for b in range(x25.shape[2])] for c in range(12)])
    still200 = x200[:int(end * fs200)]
    long200 = np.array([[slowtime.circle_fit(still200[:, c, b].astype(np.complex128))[0] for b in range(x200.shape[2])] for c in range(12)])
    windows = []
    for s0 in np.arange(0, end - WIN_S + 1e-9, STEP_S):
        a = int(s0 * fs25)
        w = x25[a:a + int(WIN_S * fs25)]
        b = lo + int(np.argmax(slowtime.moving_power(w[:, :, lo:hi + 1])))      # the baseline's chest bin
        inside = (t_belt >= s0) & (t_belt < s0 + WIN_S)
        windows.append({"start_s": float(s0), "chest_bin": b + first, "chest_m": round((b + first) * res, 3),
                        "polar_bpm": float(hr_belt[inside].mean()) if inside.any() else None, "b": b})
    out = {"person": person, "drop_last_s": drop_last, "results": {}}
    for name in names:
        v = parse_combo(name) if name.startswith("combo:") else VARIANTS[name]
        rows = []
        for wd in windows:
            off = v.get("offset", 0)
            bc = wd["b"] + off
            bins = [k for k in (bc - 1, bc, bc + 1) if 1 <= k + first and 0 <= k < x25.shape[2]]
            chans = v.get("chans", list(range(12)))
            if v.get("rate", 25) == 200:
                a = int(wd["start_s"] * fs200)
                w, fs, longc = x200[a:a + int(WIN_S * fs200)], fs200, long200
            else:
                a = int(wd["start_s"] * fs25)
                w, fs, longc = x25[a:a + int(WIN_S * fs25)], fs25, long25
            try:
                total = scores(signals(w, bins, chans, wl, v.get("centre", "window"), longc), fs, v.get("phase", "velocity"))
                r = rate(total)
            except Exception as exc:                                              # recorded, not hidden
                r = None
                print(person, name, wd["start_s"], "no rate:", exc)
            rows.append({"start_s": wd["start_s"], "radar_bpm": r, "polar_bpm": wd["polar_bpm"],
                         "bins_m": [round((k + first) * res, 3) for k in bins]})
        out["results"][name] = rows
        print(person, name, "done")
    out["windows"] = [{k: v for k, v in wd.items() if k != "b"} for wd in windows]
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    f = OUT / "runs" / f"{person}.json"
    if f.exists():                                                                  # keep earlier variants
        old = json.loads(f.read_text(encoding="utf-8"))
        old["results"].update(out["results"])
        out["results"] = old["results"]
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ summary
def metrics(rows) -> dict:
    valid = [r for r in rows if r["radar_bpm"] is not None and r["polar_bpm"] is not None]
    e = np.array([r["radar_bpm"] - r["polar_bpm"] for r in valid])
    return {"windows": len(rows), "valid_percent": 100 * len(valid) / len(rows), "mse": float(np.mean(e ** 2)),
            "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "within5_percent": float(100 * np.mean(np.abs(e) <= 5))}


def load_runs():
    return {p: json.loads((OUT / "runs" / f"{p}.json").read_text(encoding="utf-8")) for p in PEOPLE}


def summary() -> None:
    runs = load_runs()
    names = sorted(set.intersection(*[set(r["results"]) for r in runs.values()]), key=lambda n: (n != "baseline", n))
    table = {n: {p: metrics(runs[p]["results"][n]) for p in PEOPLE} for n in names}
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "person", "windows", "valid_percent", "mse_bpm2", "rmse_bpm", "mae_bpm", "within5_percent"])
        for n in names:
            for p in PEOPLE:
                m = table[n][p]
                w.writerow([n, p, m["windows"], round(m["valid_percent"], 1), round(m["mse"], 2), round(m["rmse"], 2),
                            round(m["mae"], 2), round(m["within5_percent"], 1)])
            mean = {k: np.mean([table[n][p][k] for p in PEOPLE]) for k in ("valid_percent", "mse", "rmse", "mae", "within5_percent")}
            w.writerow([n, "MEAN6", sum(table[n][p]["windows"] for p in PEOPLE), round(mean["valid_percent"], 1),
                        round(mean["mse"], 2), round(mean["rmse"], 2), round(mean["mae"], 2), round(mean["within5_percent"], 1)])
    with (OUT / "windows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "person", "start_s", "chest_m", "bins_m", "radar_bpm", "polar_bpm", "error_bpm", "valid"])
        for n in names:
            for p in PEOPLE:
                for r, wd in zip(runs[p]["results"][n], runs[p]["windows"]):
                    ok = r["radar_bpm"] is not None and r["polar_bpm"] is not None
                    w.writerow([n, p, r["start_s"], wd["chest_m"], " ".join(map(str, r["bins_m"])),
                                "" if r["radar_bpm"] is None else round(r["radar_bpm"], 2), round(r["polar_bpm"], 2),
                                round(r["radar_bpm"] - r["polar_bpm"], 2) if ok else "", int(ok)])
    print(f"{'variant':32s} " + " ".join(f"{p:>6s}" for p in PEOPLE) + "   meanRMSE meanMSE meanMAE mean<=5%")
    for n in names:
        print(f"{n:32s} " + " ".join(f"{table[n][p]['rmse']:6.2f}" for p in PEOPLE) +
              f"   {np.mean([table[n][p]['rmse'] for p in PEOPLE]):7.2f} {np.mean([table[n][p]['mse'] for p in PEOPLE]):7.1f} "
              f"{np.mean([table[n][p]['mae'] for p in PEOPLE]):7.2f} {np.mean([table[n][p]['within5_percent'] for p in PEOPLE]):7.1f}")
    json.dump({n: table[n] for n in names}, (OUT / "metrics.json").open("w", encoding="utf-8"), indent=1)


def lopo(candidates: list[str]) -> None:
    """Leave one person out: on 5 people pick the candidate with the lowest mean RMSE, report it on the 6th."""
    runs = load_runs()
    table = {n: {p: metrics(runs[p]["results"][n]) for p in PEOPLE} for n in candidates}
    rows = []
    for test in PEOPLE:
        train = [p for p in PEOPLE if p != test]
        pick = min(candidates, key=lambda n: np.mean([table[n][p]["rmse"] for p in train]))
        rows.append({"test": test, "picked": pick, **{f"{k}_picked": table[pick][test][k] for k in ("rmse", "mae", "within5_percent", "mse")},
                     **{f"{k}_baseline": table["baseline"][test][k] for k in ("rmse", "mae", "within5_percent", "mse")}})
        print(f"test {test:6s} picked {pick:34s} RMSE {table[pick][test]['rmse']:6.2f} (baseline {table['baseline'][test]['rmse']:6.2f})  "
              f"MAE {table[pick][test]['mae']:5.2f} ({table['baseline'][test]['mae']:5.2f})  <=5 {table[pick][test]['within5_percent']:5.1f} % "
              f"({table['baseline'][test]['within5_percent']:5.1f} %)")
    m = lambda k: np.mean([r[k] for r in rows])  # noqa: E731
    print(f"mean over 6 tests: RMSE {m('rmse_picked'):.2f} vs baseline {m('rmse_baseline'):.2f}; MAE {m('mae_picked'):.2f} vs "
          f"{m('mae_baseline'):.2f}; <=5 {m('within5_percent_picked'):.1f} vs {m('within5_percent_baseline'):.1f} %")
    json.dump({"candidates": candidates, "folds": rows}, (OUT / "lopo.json").open("w", encoding="utf-8"), indent=1)


def figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = load_runs()
    people = list(PEOPLE)
    tab = lambda n: [metrics(runs[p]["results"][n])["rmse"] for p in people]  # noqa: E731
    # 1. RMSE per person, baseline and the groups
    shown = ["baseline", "A_bin-2", "A_bin-1", "A_bin+1", "C1_no_centre", "C2_centre_whole_recording", "C3_displacement", "D_rate200"]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    width = 0.8 / len(shown)
    for i, n in enumerate(shown):
        vals = tab(n)
        bars = ax.bar(np.arange(len(people)) + (i - len(shown) / 2 + 0.5) * width, np.minimum(vals, 15), width,
                      label=n, color="black" if n == "baseline" else None)
        for b_, v in zip(bars, vals):
            if v > 15:
                ax.text(b_.get_x() + b_.get_width() / 2, 15.2, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(people)), people)
    ax.set_ylabel("RMSE vs Polar H10 (bpm)")
    ax.set_ylim(0, 16.5)
    ax.set_title("RMSE per person: baseline and one-change variants (bars cut at 15 bpm, value written above)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_rmse_by_person.png", dpi=110)
    plt.close(fig)
    # 2. channel and bin maps
    ch = np.array([tab(f"B_ch{c:02d}") for c in range(12)]).T
    off = np.array([tab(n) for n in ("A_bin-2", "A_bin-1", "baseline", "A_bin+1", "A_bin+2")]).T
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    names = [f"TX{t}/RX{r}" for t in (1, 3, 2) for r in (1, 2, 3, 4)]
    for a, m, labels, title in ((ax[0], ch, names, "one channel alone (3 bins) - baseline uses all 12"),
                                (ax[1], off, ["-2", "-1", "0 (baseline)", "+1", "+2"], "bin offset from the chosen chest bin")):
        im = a.imshow(np.minimum(m, 15), cmap="viridis_r", vmin=0, vmax=15, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                a.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=7, color="w" if m[i, j] > 8 else "k")
        a.set_xticks(range(len(labels)), labels, rotation=45 if len(labels) > 6 else 0, fontsize=8)
        a.set_yticks(range(len(people)), people)
        a.set_title(f"RMSE (bpm): {title}", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="RMSE (bpm, cut at 15)")
    fig.savefig(OUT / "fig2_channel_bin_maps.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    # 3. baseline: the window with the largest |error| and the one nearest the median |error|
    allw = [(p, i, r) for p in people for i, r in enumerate(runs[p]["results"]["baseline"])]
    errs = np.array([abs(r["radar_bpm"] - r["polar_bpm"]) for _, _, r in allw])
    picks = [("largest |error|", allw[int(np.argmax(errs))]), ("nearest the median |error|", allw[int(np.argmin(np.abs(errs - np.median(errs))))])]
    fig, ax = plt.subplots(2, 2, figsize=(13, 6.5))
    for row, (why, (p, i, r)) in enumerate(picks):
        d = np.load(OUT / "cache" / f"{p}.npz")
        x200, first, wl = d["x"], int(d["first_bin"]), float(d["wavelength"])
        n25 = x200.shape[0] // DECIM
        x25 = x200[:n25 * DECIM].reshape(n25, DECIM, *x200.shape[1:]).mean(1)
        fs = float(d["fs"]) / DECIM
        a0 = int(r["start_s"] * fs)
        w = x25[a0:a0 + int(WIN_S * fs)]
        b = int(round(runs[p]["windows"][i]["chest_bin"])) - first
        disp = signals(w, [b - 1, b, b + 1], list(range(12)), wl)
        total = scores(disp, fs)
        t = np.arange(disp.shape[1]) / fs + r["start_s"]
        ax[row, 0].plot(t, disp[12 + 0], lw=0.8, label="TX1/RX1, chest bin")
        ax[row, 0].plot(t, disp[12 + 6], lw=0.8, label="TX3/RX3, chest bin")
        ax[row, 0].set(xlabel="time (s)", ylabel="displacement (mm)", title=f"{p}, {r['start_s']:.0f}-{r['start_s'] + 60:.0f} s ({why}): chest phase")
        ax[row, 0].legend(fontsize=7)
        grid = HR.rate_grid(BAND) * 60
        ax[row, 1].plot(grid, total.mean(0), color="k", lw=1)
        ax[row, 1].axvline(r["radar_bpm"], color="tab:red", ls="--", label=f"radar picked {r['radar_bpm']:.1f}")
        ax[row, 1].axvline(r["polar_bpm"], color="tab:green", ls=":", lw=2, label=f"Polar mean {r['polar_bpm']:.1f}")
        ax[row, 1].set(xlabel="rate (/min)", ylabel="summed score, mean over 8 s steps",
                       title="spectrum score before the tracker picks (36 signals)")
        ax[row, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_examples.png", dpi=110)
    plt.close(fig)
    print("figures written", [f"{p} {r['start_s']:.0f}s err {r['radar_bpm'] - r['polar_bpm']:.1f}" for _, (p, _, r) in picks])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("extract", "run", "summary", "lopo", "figures"))
    ap.add_argument("--person")
    ap.add_argument("--drop-last", type=float, default=None)
    ap.add_argument("--variants", default="")
    ap.add_argument("--candidates", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "extract":
        extract(args.person)
    elif args.action == "run":
        names = [n for n in args.variants.split(",") if n] or list(VARIANTS)
        run(args.person, PEOPLE[args.person][1] if args.drop_last is None else args.drop_last, names)
    elif args.action == "summary":
        summary()
    elif args.action == "figures":
        figures()
    else:
        lopo([n for n in args.candidates.split(",") if n])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
