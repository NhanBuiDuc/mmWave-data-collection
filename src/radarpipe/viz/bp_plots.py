"""Figures for the blood-pressure pipelines (one per stage) and for BP evaluation.

Waveform details are shown on a short excerpt from the middle of the recording so individual
beats stay readable; long-term views use the full record.
"""
from __future__ import annotations

import textwrap

import numpy as np

from radarpipe.dsp.spectral import to_db
from radarpipe.viz.style import (BASELINE, INK, INK_2, MUTED, SERIES, figure, finish,
                                 heatmap, mark_point, style_axes)

EXCERPT_S = 6.0


def _excerpt(n: int, fs: float, seconds: float = EXCERPT_S) -> slice:
    half = int(seconds * fs / 2)
    mid = n // 2
    return slice(max(0, mid - half), min(n, mid + half))


def _t(fs: float, n: int) -> np.ndarray:
    return np.arange(n) / fs


# ------------------------------------------------------------------ shared front end
def range_channels(ctx):
    cfg, adc, rng = ctx["config"], ctx["display_adc"], ctx["display_range"]
    r, t, data = ctx["range_m"], ctx["time_s"], ctx["range_time_db"]
    fig, ax = figure(1, 3, width=15)
    ax[0, 0].plot(adc[0, 0].real, color=SERIES[0], linewidth=1.5, label="I")
    ax[0, 0].plot(adc[0, 0].imag, color=SERIES[1], linewidth=1.5, label="Q")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], f"Frame {ctx['display_frame']}, chirp 0, RX{cfg.rx_channels[0]}", "ADC sample", "Value (int16)")
    ax[0, 1].plot(r, to_db(rng[0, 0]), color=MUTED, linewidth=1.2, label="1 chirp, 1 RX")
    ax[0, 1].plot(r, 10 * np.log10((np.abs(rng) ** 2).mean(axis=(0, 1)) + 1e-12), color=SERIES[0], linewidth=2,
                  label="Mean of the frame")
    ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], "Range profile", "Range (m)", "Magnitude (dB)")
    heatmap(ax[0, 2], data.T, (t[0], t[-1], 0, r[-1]), "dB", vmin=np.percentile(data, 5), fig=fig)
    style_axes(ax[0, 2], "Range-time map", "Time (s)", "Range (m)", grid=False)
    ch = ctx["channels"]
    return finish(fig, f"Raw ADC -> range FFT -> {ch.shape[1]} virtual channels "
                       f"({len(cfg.tx_order)} TX x {cfg.num_rx} RX), {ctx['fs']:.0f} Hz slow time, {ch.shape[0]} frames")


def locate(ctx):
    r = ctx["range_m"]
    person = ctx["person"]
    fig, ax = figure(1, 2, width=14, height=5.5)
    gate = ctx["motion_profile"] > 0
    ax[0, 0].plot(r[gate], 10 * np.log10(ctx["motion_profile"][gate]), color=SERIES[0], linewidth=2)
    mark_point(ax[0, 0], person["range_m"], 10 * np.log10(ctx["motion_profile"][person["bin"]]),
               f"person {person['range_m']:.2f} m", SERIES[1])
    style_axes(ax[0, 0], "Moving power vs range (static clutter removed)", "Range (m)", "Moving power (dB)")
    lim = float(min(r[-1], max(1.2, person["range_m"] * 1.5)))
    for edge in (-60, 60):
        ax[0, 1].plot([0, lim * np.sin(np.radians(edge))], [0, lim * np.cos(np.radians(edge))],
                      color=BASELINE, linewidth=1)
    for ring in np.arange(0.5, lim + 0.01, 0.5):
        t = np.radians(np.linspace(-90, 90, 181))
        ax[0, 1].plot(ring * np.sin(t), ring * np.cos(t), color=BASELINE, linewidth=0.8)
        ax[0, 1].annotate(f"{ring:.1f} m", (0, ring), xytext=(3, 2), textcoords="offset points", color=MUTED, fontsize=8)
    ax[0, 1].plot(0, 0, "s", color=INK, markersize=9)
    ax[0, 1].annotate("radar", (0, 0), xytext=(6, 6), textcoords="offset points", color=INK)
    ax[0, 1].plot([0, person["x_m"]], [0, person["y_m"]], color=SERIES[1], linewidth=1.5, linestyle="--")
    mark_point(ax[0, 1], person["x_m"], person["y_m"],
               f"person: az {person['azimuth_deg']:+.0f} deg, el {person['elevation_deg']:+.0f} deg", SERIES[1])
    ax[0, 1].set_aspect("equal")
    ax[0, 1].set_xlim(-lim, lim)
    ax[0, 1].set_ylim(0, lim)
    ax[0, 1].annotate("LEFT", (-lim * 0.95, 0.03), color=INK_2)
    ax[0, 1].annotate("RIGHT", (lim * 0.8, 0.03), color=INK_2)
    style_axes(ax[0, 1], "Top view looking along the radar beam (grey: nominal +-60 deg FoV)", "x (m)",
               "y (m, along beam)", grid=False)
    return finish(fig, f"Person at {person['range_m']:.2f} m, {person['side']} of the radar "
                       f"(azimuth {person['azimuth_deg']:+.0f} deg; front/back mirrored, elevation sign uncalibrated)")


def sites(ctx):
    r, profile = ctx["range_m"], ctx["range_time_db"].mean(axis=0)
    fig, ax = figure(1, 2)
    ax[0, 0].plot(r, profile, color=MUTED, linewidth=1.5)
    for i, (name, s) in enumerate(ctx["sites"].items()):
        lo, hi = r[s.candidates[0]], r[s.candidates[-1]]
        ax[0, 0].axvspan(lo, hi, color=SERIES[i], alpha=0.12, linewidth=0)
        mark_point(ax[0, 0], s.range_m, profile[s.bin], f"{name} {s.range_m:.2f} m", SERIES[i])
        ax[0, 1].plot(r[s.candidates], s.periodicity, "o-", color=SERIES[i], linewidth=2, markersize=5, label=name)
        mark_point(ax[0, 1], s.range_m, s.periodicity[list(s.candidates).index(s.bin)],
                   f"az {s.azimuth_deg:+.0f} deg, el {s.elevation_deg:+.0f} deg", SERIES[i])
    style_axes(ax[0, 0], "Mean range profile; shaded = search gate of each site", "Range (m)", "Magnitude (dB)")
    ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], "Heart-band periodicity (peak of the autocorrelation)", "Range (m)", "ACF peak")
    return finish(fig, "Body-site selection: most periodic bin, strongest among near-best (PolyPulse / airBP)")


FEATURE_LABELS = {"range_m": "range (m)", "breath_log_mm": "breathing, log10 mm RMS",
                  "cardiac_log_mm": "cardiac, log10 mm RMS", "breath_to_cardiac_db": "breathing / cardiac (dB)",
                  "rise_fraction": "upstroke share of the beat"}


def site_type(ctx):
    """One row per rule: bar to the left = evidence for a wrist, to the right = for a chest."""
    decisions = ctx["site_types"]
    fig, ax = figure(1, len(decisions), width=6.5 * len(decisions), height=4.2)
    for i, (name, d) in enumerate(decisions.items()):
        a = ax[0, i]
        ev = sorted(d.evidence, key=lambda e: abs(e.score))
        y = np.arange(len(ev))
        a.barh(y, [e.score for e in ev], height=0.55, color=[SERIES[1] if e.score > 0 else SERIES[0] for e in ev])
        a.set_yticks(y, [f"{FEATURE_LABELS.get(e.feature, e.feature)} = {e.value:.3g}" for e in ev])
        a.axvline(0, color=BASELINE, linewidth=1)
        lim = max(1.6, max((abs(e.score) for e in ev), default=1.0) * 1.15)
        a.set_xlim(-lim, lim)
        a.set_ylim(-1.1, len(ev) - 0.4)
        a.text(-lim * 0.97, -0.85, "<- wrist", color=SERIES[0], fontsize=10, va="center")
        a.text(lim * 0.97, -0.85, "chest ->", color=SERIES[1], fontsize=10, va="center", ha="right")
        style_axes(a, f"{name}: {d.kind.upper()} ({d.confidence:.0%}), total score {d.score:+.2f}",
                   "evidence score (< 0 wrist, > 0 chest)", "")
    return finish(fig, "Site type: is the radar looking at a chest or a wrist?")


def site_displacement(ctx):
    fs = ctx["fs"]
    fig, ax = figure(len(ctx["sites"]), 2, height=3.2 * len(ctx["sites"]))
    for i, (name, s) in enumerate(ctx["sites"].items()):
        z = s.iq[:: max(1, len(s.iq) // 4000)]
        ax[i, 0].plot(z.real, z.imag, ".", color=SERIES[i], markersize=2)
        circle = s.centre + s.radius * np.exp(1j * np.linspace(0, 2 * np.pi, 200))
        ax[i, 0].plot(circle.real, circle.imag, color=INK_2, linewidth=1)
        ax[i, 0].plot(s.centre.real, s.centre.imag, "+", color=INK, markersize=10)
        ax[i, 0].set_aspect("equal", adjustable="datalim")
        style_axes(ax[i, 0], f"{name}: I/Q with Taubin circle fit (DC offset = centre)", "I", "Q")
        ax[i, 1].plot(_t(fs, len(s.displacement_mm)), s.displacement_mm, color=SERIES[i], linewidth=1.2)
        style_axes(ax[i, 1], f"{name}: displacement at {s.range_m:.2f} m", "Time (s)", "Displacement (mm)")
    return finish(fig, "DC-corrected phase -> displacement (eigen-combined virtual channels)")


def estimate(ctx):
    fig, ax = figure(1, 1, width=10, height=4)
    a = ax[0, 0]
    a.axis("off")
    feats = ctx.get("bp_features", {})
    lines = [f"{k:<16} {v:10.4g}" for k, v in feats.items()]
    if "bp_inputs" in ctx:
        lines.append(f"{'network input':<16} {' x '.join(map(str, np.shape(ctx['bp_inputs'])))}")
    a.text(0.0, 1.0, "Features of this recording\n\n" + "\n".join(lines), va="top", family="monospace",
           color=INK, fontsize=10, transform=a.transAxes)
    if ctx.get("bp_waveforms") is not None and len(ctx["bp_waveforms"]):
        inset = a.inset_axes([0.0, 0.0, 0.5, 0.42])
        w = ctx["bp_waveforms"][len(ctx["bp_waveforms"]) // 2]
        inset.plot(np.arange(len(w)) / 125.0, w, color=SERIES[1], linewidth=1.5)
        inset.set_title("predicted BP waveform (mmHg)", fontsize=8, color=INK_2)
        inset.tick_params(labelsize=7)
    if ctx["bp"]:
        text = f"SBP {ctx['bp']['sbp']:.0f} mmHg\nDBP {ctx['bp']['dbp']:.0f} mmHg"
        note = "\n".join(textwrap.wrap(ctx["bp"]["label"], 45))
        if ctx["bp"].get("warning"):
            note += "\n\nWARNING: " + "\n".join(textwrap.wrap(ctx["bp"]["warning"], 45))
    else:
        text, note = "No BP value", "no calibrated model for this subject:\nrecord cuff readings, then run bp-fit"
    a.text(0.62, 0.8, text, va="top", color=INK, fontsize=20, fontweight="bold", transform=a.transAxes)
    a.text(0.62, 0.45, note, va="top", color=INK_2, fontsize=10, transform=a.transAxes)
    return finish(fig, f"BP estimate — {ctx['algorithm']}")


# ------------------------------------------------------------------ transit time
def ptt_signals(ctx):
    fs = ctx["fs"]
    sl = _excerpt(len(ctx["distal"]), fs)
    t = _t(fs, len(ctx["distal"]))[sl]
    fig, ax = figure(2, 1, height=6)
    ax[0, 0].plot(t, ctx["proximal"][sl], color=SERIES[0], linewidth=1.2)
    ax[1, 0].plot(t, ctx["distal"][sl], color=SERIES[1], linewidth=1.5)
    style_axes(ax[0, 0], "Proximal (chest): 2nd derivative of 0.5-10 Hz displacement (SCG-like; aortic opening = peak)",
               "Time (s)", "mm/s²")
    style_axes(ax[1, 0], "Distal (wrist): arterial pulse, 10 Hz low-pass" +
               (" (polarity flipped)" if ctx["distal_flipped"] else ""), "Time (s)", "Displacement (mm)")
    return finish(fig, "Proximal and distal pulse signals")


def ptt(ctx):
    fs, tt = ctx["fs"], ctx["transit"]
    sl = _excerpt(len(ctx["distal"]), fs)
    t = _t(fs, len(ctx["distal"]))
    fig, ax = figure(2, 2, height=7)
    ax[0, 0].plot(t[sl], ctx["proximal"][sl] / (np.abs(ctx["proximal"][sl]).max() + 1e-12) + 1.2,
                  color=SERIES[0], linewidth=1.2, label="proximal (scaled)")
    ax[0, 0].plot(t[sl], ctx["distal"][sl] / (np.ptp(ctx["distal"][sl]) + 1e-12), color=SERIES[1], linewidth=1.5,
                  label="distal (scaled)")
    for a, b, keep in zip(tt.proximal_s, tt.distal_s, tt.keep):
        if sl.start <= b * fs < sl.stop and np.isfinite(a) and a * fs >= sl.start:
            ax[0, 0].annotate("", xy=(b, 0.6), xytext=(a, 0.6),
                              arrowprops={"arrowstyle": "->", "color": INK if keep else MUTED, "linewidth": 1.2})
            ax[0, 0].axvline(a, color=SERIES[0], linewidth=0.8, linestyle="--")
            ax[0, 0].axvline(b, color=SERIES[1], linewidth=0.8, linestyle="--")
    ax[0, 0].legend(frameon=False, labelcolor=INK, loc="lower right")
    style_axes(ax[0, 0], "Aortic opening (proximal peak) -> tangent foot of the wrist pulse", "Time (s)", "")
    f = ctx["bp_features"]
    ax[0, 1].axis("off")
    ax[0, 1].text(0, 0.9, f"broad-search window w* = {tt.window_s * 1e3:.0f} ms\n"
                          f"beats kept: {int(tt.keep.sum())} of {len(tt.ptt_s)}\n"
                          f"session PTT: {f['ptt_s'] * 1e3:.1f} ms\n"
                          f"interquartile range: {f['ptt_iqr_s'] * 1e3:.1f} ms\n"
                          f"heart rate: {f['hr_bpm']:.0f} /min",
                  va="top", color=INK, fontsize=12, transform=ax[0, 1].transAxes)
    ts = tt.distal_s
    ax[1, 0].plot(ts[~tt.keep], tt.ptt_s[~tt.keep] * 1e3, "x", color=MUTED, label="rejected")
    ax[1, 0].plot(ts[tt.keep], tt.ptt_s[tt.keep] * 1e3, "o", color=SERIES[0], markersize=5, label="kept")
    ax[1, 0].axhline(f["ptt_s"] * 1e3, color=INK_2, linewidth=1, linestyle="--")
    ax[1, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[1, 0], "Per-beat PTT (dashed: session value = median of 5-beat means)", "Time (s)", "PTT (ms)")
    if tt.keep.any():
        ax[1, 1].hist(tt.ptt_s[tt.keep] * 1e3, bins=20, color=SERIES[0], edgecolor="white")
    style_axes(ax[1, 1], "Distribution of kept beats", "PTT (ms)", "Beats")
    return finish(fig, "Pulse transit time heart -> wrist (PolyPulse broad / refined search)")


# ------------------------------------------------------------------ morphology
def pulse_beats(ctx):
    fs, x = ctx["fs"], ctx["pulse"]
    sl = _excerpt(len(x), fs)
    t = _t(fs, len(x))
    fig, ax = figure(1, 2)
    ax[0, 0].plot(t[sl], x[sl], color=SERIES[0], linewidth=1.5)
    feet = ctx["pulse_feet"][(ctx["pulse_feet"] >= sl.start) & (ctx["pulse_feet"] < sl.stop)]
    ax[0, 0].plot(t[feet], x[feet], "o", color=SERIES[1], markersize=6, label="foot")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], f"Pulse wave {ctx['params']['pulse_band'][0]}-{ctx['params']['pulse_band'][1]} Hz" +
               (" (flipped)" if ctx["pulse_flipped"] else ""), "Time (s)", "Displacement (mm)")
    from radarpipe.bp.beats import normalise
    phase = np.linspace(0, 1, 100)
    for beat, ok in zip(ctx["beats"], ctx["beat_ok"]):
        ax[0, 1].plot(phase, normalise(beat), color=SERIES[0] if ok else MUTED, linewidth=0.6, alpha=0.5 if ok else 0.3)
    ax[0, 1].plot(phase, ctx["beat_template"], color=INK, linewidth=2.5, label="median template")
    ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], f"Normalised beats: blue r >= {ctx['params']['beat_min_r']}, grey rejected",
               "Beat phase", "Normalised amplitude")
    return finish(fig, f"Beat segmentation and template SQI: {int(np.sum(ctx['beat_ok']))} of {len(ctx['beats'])} kept")


def morphology(ctx):
    fs, rows = ctx["fs"], ctx["beat_features"]
    fig, ax = figure(1, 2)
    kept = [b for b, ok in zip(ctx["beats"], ctx["beat_ok"]) if ok]
    if kept:
        beat = kept[len(kept) // 2]
        p = (beat - beat.min()) / (np.ptp(beat) + 1e-12)
        t = _t(fs, len(p)) * 1e3
        ax[0, 0].plot(t, p, color=SERIES[0], linewidth=2)
        i_s = int(np.argmax(p))
        for level, color in ((0.25, SERIES[1]), (0.5, SERIES[2])):
            above = np.flatnonzero(p >= level)
            ax[0, 0].hlines(level, t[above[0]], t[above[-1]], color=color, linewidth=2,
                            label=f"width at {level:.0%} (SW + DW)")
        ax[0, 0].axvline(t[i_s], color=MUTED, linestyle="--", linewidth=1)
        ax[0, 0].fill_between(t, 0.5, p, where=p > 0.5, color=SERIES[0], alpha=0.15, label="area above 0.5 (Singh AUC)")
        ax[0, 0].legend(frameon=False, labelcolor=INK, fontsize=8)
    style_axes(ax[0, 0], "Example beat: systolic upstroke / widths / half-level area", "Time from foot (ms)",
               "Normalised")
    keys = ["sut_s", "dt_s", "sw50_s", "dw50_s", "half_area_s"]
    if rows:
        data = [[r[k] * 1e3 for r in rows if np.isfinite(r[k])] for k in keys]
        box = ax[0, 1].boxplot(data, labels=[k.replace("_s", "") for k in keys], patch_artist=True)
        for patch in box["boxes"]:
            patch.set(facecolor="#cde2fb", edgecolor=SERIES[0])
    style_axes(ax[0, 1], "Per-beat timing features", "", "ms")
    return finish(fig, f"Pulse-wave features (median of {len(rows)} beats feeds the model)")


# ------------------------------------------------------------------ cardiac timing
def integrated_spectrum(ctx):
    fs = ctx["fs"]
    sl = _excerpt(len(ctx["integrated"]), fs)
    t = _t(fs, len(ctx["integrated"]))[sl]
    fig, ax = figure(2, 1, height=6)
    ax[0, 0].plot(t, ctx["vibration"][sl], color=SERIES[0], linewidth=1)
    style_axes(ax[0, 0], "Chest velocity band-passed 8-30 Hz (heart-sound-like vibration)", "Time (s)", "mm/s")
    ax[1, 0].plot(t, ctx["integrated"][sl], color=SERIES[1], linewidth=1.5)
    style_axes(ax[1, 0], "Integrated STFT energy 5-30 Hz (256 ms window)", "Time (s)", "Energy")
    return finish(fig, "Integrated high-frequency spectrum (CardiacDuration 2025)")


def cardiac_timing(ctx):
    fs, tm = ctx["fs"], ctx["timing"]
    sl = _excerpt(len(ctx["integrated"]), fs)
    t = _t(fs, len(ctx["integrated"]))
    fig, ax = figure(1, 2)
    ax[0, 0].plot(t[sl], ctx["integrated"][sl], color=MUTED, linewidth=1.2)
    for s1, s2 in zip(tm.s1, tm.s2):
        if sl.start <= s1 * fs < sl.stop:
            ax[0, 0].axvline(s1, color=SERIES[0], linewidth=1.2)
            if np.isfinite(s2):
                ax[0, 0].axvspan(s1, s2, color=SERIES[0], alpha=0.12, linewidth=0)
    style_axes(ax[0, 0], "S1 = systole onset (line), shaded = systole until S2", "Time (s)", "Energy")
    ok = np.isfinite(tm.systolic_s)
    ax[0, 1].plot(tm.s1[:-1][ok], tm.systolic_s[ok] * 1e3, "o-", color=SERIES[0], markersize=4, label="systolic")
    ax[0, 1].plot(tm.s1[:-1][ok], tm.diastolic_s[ok] * 1e3, "o-", color=SERIES[1], markersize=4, label="diastolic")
    ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], "Per-beat durations", "Time (s)", "ms")
    f = ctx["bp_features"]
    return finish(fig, f"Cardiac timing: systolic {f['systolic_s'] * 1e3:.0f} ms, diastolic {f['diastolic_s'] * 1e3:.0f} ms, "
                       f"PW25 {f['pw25_s'] * 1e3:.0f} ms")


# ------------------------------------------------------------------ TRCCBP
def vmd(ctx):
    fs, modes, fc = ctx["trccbp_fs"], ctx["vmd_modes"], ctx["vmd_centres_hz"]
    t = _t(fs, modes.shape[1])
    fig, ax = figure(len(modes), 1, height=1.2 * len(modes) + 1)
    for i, m in enumerate(modes):
        kept = i in set(ctx["vmd_kept"].tolist())
        color = SERIES[1] if i == ctx["vmd_heart"] else SERIES[0] if kept else MUTED
        ax[i, 0].plot(t, m, color=color, linewidth=1)
        ax[i, 0].set_ylabel(f"{fc[i]:.2f} Hz", color=INK_2)
        ax[i, 0].tick_params(labelbottom=i == len(modes) - 1)
    ax[-1, 0].set_xlabel("Time (s)")
    return finish(fig, "VMD modes at 20 Hz (orange = heartbeat mode, blue = summed into the pulse wave, grey = dropped)")


def trccbp_beats(ctx):
    fs, pulse = ctx["trccbp_fs"], ctx["trccbp_pulse"]
    fig, ax = figure(1, 2)
    t = _t(fs, len(pulse))
    ax[0, 0].plot(t, pulse, color=SERIES[0], linewidth=1.2)
    for (a, b), r in zip(ctx["trccbp_bounds"], ctx["trccbp_r"]):
        if r <= ctx["params"]["trccbp_min_r"]:
            ax[0, 0].axvspan(a / fs, b / fs, color=MUTED, alpha=0.25, linewidth=0)
    style_axes(ax[0, 0], "Pulse wave; grey = beat rejected (r <= 0.6 with the heartbeat mode)", "Time (s)", "mm")
    for beat in ctx["bp_inputs"][:, 0]:
        ax[0, 1].plot(np.arange(len(beat)) / fs, beat, color=SERIES[0], linewidth=0.7, alpha=0.4)
    style_axes(ax[0, 1], "Network inputs: single beats zero-padded to 30 samples", "Time (s)", "Scaled")
    return finish(fig, f"TRCCBP single beats: {len(ctx['bp_inputs'])} kept")


# ------------------------------------------------------------------ RF-BP
def rfbp_gate(ctx):
    fs, x = ctx["rfbp_fs"], ctx["rfbp_x"]
    fig, ax = figure(1, 1)
    t = _t(fs, len(x))
    ax[0, 0].plot(t, x, color=MUTED, linewidth=1)
    seg = int(ctx["params"]["rfbp_segment_s"] * fs)
    for start, score, ok in zip(ctx["rfbp_segments"], ctx["rfbp_stationarity"], ctx["rfbp_stationary"]):
        ax[0, 0].axvspan(start / fs, (start + seg) / fs, color=SERIES[0] if ok else SERIES[1], alpha=0.1, linewidth=0)
        ax[0, 0].text(start / fs + 0.5, ax[0, 0].get_ylim()[1], f"ACF {score:.2f}", va="top", color=INK, fontsize=9)
    style_axes(ax[0, 0], "Blue = stationary 20 s segment (ACF > 0.6), orange = discarded", "Time (s)", "Displacement (mm)")
    return finish(fig, "RF-BP stationarity gate")


def rfbp_pulses(ctx):
    fs, pulse = ctx["rfbp_fs"], ctx["rfbp_pulse"]
    sl = _excerpt(len(pulse), fs)
    t = _t(fs, len(pulse))
    fig, ax = figure(1, 2)
    ax[0, 0].plot(t[sl], pulse[sl], color=SERIES[0], linewidth=1.2)
    pk, ok = ctx["rfbp_peaks"], ctx["rfbp_peak_ok"]
    inside = (pk >= sl.start) & (pk < sl.stop)
    ax[0, 0].plot(t[pk[inside & ok]], pulse[pk[inside & ok]], "o", color=SERIES[0], markersize=6, label="kept")
    ax[0, 0].plot(t[pk[inside & ~ok]], pulse[pk[inside & ~ok]], "x", color=SERIES[1], markersize=8, label="rejected")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], "0.8-10 Hz pseudo pulse, AMPD peaks + interval / PCA SQI", "Time (s)", "mm")
    if len(ctx["bp_inputs"]):
        w = ctx["bp_inputs"][len(ctx["bp_inputs"]) // 2]
        tw = (np.arange(w.shape[1]) - w.shape[1] / 2) / fs
        ax[0, 1].plot(tw, w[0], color=SERIES[0], linewidth=1.2, label="quasi pulse (z)")
        ax[0, 1].plot(tw, w[1], color=SERIES[1], linewidth=0.8, label="derivative (z)")
        ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], "Network input: +-4 s around one kept peak", "Time from peak (s)", "z-score")
    return finish(fig, f"RF-BP quasi-pulse windows: {len(ctx['bp_inputs'])}")


# ------------------------------------------------------------------ DualStage
def dual_windows(ctx):
    fs = ctx["dual_fs"]
    fig, ax = figure(1, 2)
    x = ctx["dual_x"]
    sl = _excerpt(len(x), fs, 8.0)
    ax[0, 0].plot(_t(fs, len(x))[sl], x[sl], color=SERIES[0], linewidth=1.2)
    n = int(ctx["params"]["dual_window_s"] * fs)
    for s in range(sl.start - sl.start % n, sl.stop, n):
        ax[0, 0].axvline(s / fs, color=BASELINE, linewidth=1)
    style_axes(ax[0, 0], "0.5-15 Hz chest signal at 150 Hz, 2 s windows", "Time (s)", "mm")
    if len(ctx["dual_windows"]):
        w = ctx["dual_windows"][len(ctx["dual_windows"]) // 2]
        tw = _t(fs, w.shape[1])
        ax[0, 1].plot(tw, w[0], color=SERIES[0], linewidth=1.5, label="signal (L2-normalised)")
        ax[0, 1].plot(tw, w[1], color=SERIES[1], linewidth=1, label="2nd derivative (L2-normalised)")
        ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], "One network input window", "Time (s)", "Normalised")
    return finish(fig, f"DualStageBP inputs: {len(ctx['dual_windows'])} windows -> "
                       f"{len(ctx['bp_inputs'])} sequences of {ctx['params']['dual_sequence']}")


# ------------------------------------------------------------------ WaveBP
def wavebp_windows(ctx):
    ch = ctx["wavebp_channels"]
    fs = 125.0
    fig, ax = figure(1, 2)
    sl = _excerpt(ch.shape[1], fs, 8.2)
    t = _t(fs, ch.shape[1])
    ax[0, 0].plot(t[sl], ch[0, sl], color=SERIES[0], linewidth=1.5)
    style_axes(ax[0, 0], "Input 1: chest displacement 0.5-15 Hz at 125 Hz", "Time (s)", "mm")
    ax[0, 1].plot(t[sl], ch[1, sl], color=SERIES[1], linewidth=1)
    style_axes(ax[0, 1], "Input 2: 2nd derivative (SCG-like)", "Time (s)", "mm/s²")
    return finish(fig, f"WaveBP inputs: {len(ctx['bp_inputs'])} windows of 8.19 s (50 % overlap)")


# ------------------------------------------------------------------ evaluation
def evaluation(predictions: dict, reference: dict, methods: list[str], title: str):
    """predictions[method][target] and reference[target] arrays -> Bland-Altman of the first
    method and MAE of every method (incl. baselines) per target."""
    fig, ax = figure(1, 3, width=15)
    main = methods[0]
    for i, target in enumerate(("sbp", "dbp")):
        est, ref = np.asarray(predictions[main][target]), np.asarray(reference[target])
        ok = np.isfinite(est) & np.isfinite(ref)
        mean, diff = (est[ok] + ref[ok]) / 2, est[ok] - ref[ok]
        ax[0, 0].plot(mean, diff, "o", color=SERIES[i], markersize=6, markeredgecolor="white", label=target.upper())
        if len(diff) > 1:
            me, sd = diff.mean(), diff.std(ddof=1)
            for y, style in ((me, "-"), (me + 1.96 * sd, "--"), (me - 1.96 * sd, "--")):
                ax[0, 0].axhline(y, color=SERIES[i], linewidth=1, linestyle=style)
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], f"Bland-Altman, {main} (line = bias, dashed = 95% limits)", "Mean of estimate and cuff (mmHg)",
               "Estimate - cuff (mmHg)")
    for i, target in enumerate(("sbp", "dbp")):
        ref = np.asarray(reference[target])
        maes = []
        for m in methods:
            e = np.asarray(predictions[m][target]) - ref
            maes.append(np.nanmean(np.abs(e)))
        y = np.arange(len(methods))
        ax[0, 1 + i].barh(y, maes, color=[SERIES[0] if not m.startswith("B") else MUTED for m in methods], height=0.6)
        ax[0, 1 + i].set_yticks(y, methods)
        ax[0, 1 + i].invert_yaxis()
        for yy, v in zip(y, maes):
            ax[0, 1 + i].text(v, yy, f" {v:.1f}", va="center", color=INK)
        style_axes(ax[0, 1 + i], f"{target.upper()} mean absolute error (grey = baselines)", "MAE (mmHg)", "")
    return finish(fig, title)
