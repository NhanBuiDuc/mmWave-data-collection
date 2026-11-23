"""One figure per pipeline stage. Each function takes the pipeline context and returns a Figure."""
from __future__ import annotations

import numpy as np

from radarpipe.dsp.spectral import power_db, to_db
from radarpipe.viz.style import (INK, MUTED, SERIES, colormap, figure, finish, heatmap,
                                 mark_point, style_axes)


def _frame(ctx) -> int:
    return ctx["display_frame"]


# ------------------------------------------------------------------ shared stages
def raw_adc(ctx):
    adc, f = ctx["adc"], _frame(ctx)
    fig, ax = figure(1, 2)
    chirp = adc[f, 0, 0]
    ax[0, 0].plot(chirp.real, color=SERIES[0], linewidth=1.5, label="I")
    ax[0, 0].plot(chirp.imag, color=SERIES[1], linewidth=1.5, label="Q")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], f"Frame {f}, chirp 0, RX{ctx['config'].rx_channels[0]}", "ADC sample", "Value (int16)")
    ax[0, 1].hist(adc.real.ravel(), bins=200, color=SERIES[0])
    peak = np.abs(np.concatenate([adc.real.ravel(), adc.imag.ravel()])).max()
    style_axes(ax[0, 1], f"Distribution of I values, max |x| = {peak:.0f} / 32767", "Value (int16)", "Count")
    return finish(fig, f"1. Raw ADC — {adc.shape[0]} frames × {adc.shape[1]} chirps × "
                       f"{adc.shape[2]} RX × {adc.shape[3]} samples")


def range_profile(ctx):
    cube, r, f = ctx["range_cube"], ctx["range_m"], _frame(ctx)
    fig, ax = figure(1, 1, height=4.5)
    mean = power_db((np.abs(cube) ** 2).mean(axis=(0, 1, 2)))
    ax[0, 0].plot(r, to_db(cube[f, 0, 0]), color=MUTED, linewidth=1.2, label="1 chirp, 1 RX")
    ax[0, 0].plot(r, mean, color=SERIES[0], linewidth=2, label="Mean over all chirps / RX / frames")
    peak = 4 + int(np.argmax(mean[4:]))
    mark_point(ax[0, 0], r[peak], mean[peak], f"{r[peak]:.2f} m")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], "Magnitude vs range (positive half of the complex spectrum)", "Range (m)", "Magnitude (dB)")
    return finish(fig, f"2. Range FFT — {ctx['config'].range_resolution_m * 100:.1f} cm/bin")


def range_time(ctx):
    data, r, t = ctx["range_time_db"], ctx["range_m"], ctx["time_s"]
    fig, ax = figure(1, 1, height=4.5)
    heatmap(ax[0, 0], data.T, (t[0], t[-1] + 1 / ctx["config"].frame_rate_hz, 0, r[-1]), "Magnitude (dB)",
            vmin=np.percentile(data, 5), fig=fig)
    style_axes(ax[0, 0], "Range profile over time (static objects = horizontal stripes)", "Time (s)", "Range (m)",
               grid=False)
    return finish(fig, "3. Range–time map")


# ------------------------------------------------------------------ point-cloud stages
def clutter_removal(ctx):
    r, f = ctx["range_m"], _frame(ctx)
    before = power_db((np.abs(ctx["loop_cube"][f]) ** 2).mean(axis=(0, 1, 2)))
    after = power_db((np.abs(ctx["loop_cube_mti"][f]) ** 2).mean(axis=(0, 1, 2)))
    fig, ax = figure(1, 1, height=4.5)
    ax[0, 0].plot(r, before, color=SERIES[0], linewidth=2, label="Before (static objects included)")
    ax[0, 0].plot(r, after, color=SERIES[1], linewidth=2, label="After subtracting the per-TX mean")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], f"Frame {f}: remaining energy comes only from moving objects", "Range (m)", "Magnitude (dB)")
    return finish(fig, "4. Static clutter removal")


def range_doppler(ctx):
    power, v, r, f = ctx["rd_power"], ctx["velocity"], ctx["range_m"], _frame(ctx)
    db = power_db(power[f])
    dv = v[1] - v[0] if len(v) > 1 else 1.0
    fig, ax = figure(1, 1, width=9, height=5.5)
    heatmap(ax[0, 0], db.T, (v[0] - dv / 2, v[-1] + dv / 2, 0, r[-1]), "Power (dB)",
            vmin=np.percentile(db, 5), fig=fig)
    style_axes(ax[0, 0], f"Frame {f}, non-coherent sum over {ctx['rd_cube'].shape[2]} TX × {ctx['rd_cube'].shape[3]} RX",
               "Velocity (m/s)", "Range (m)", grid=False)
    return finish(fig, "5. Range–Doppler map")


def cfar(ctx):
    power, v, r, f = ctx["rd_power"], ctx["velocity"], ctx["range_m"], _frame(ctx)
    det = ctx["detections"]
    dv = v[1] - v[0] if len(v) > 1 else 1.0
    fig, ax = figure(1, 2, width=13, height=5)
    db = power_db(power[f])
    heatmap(ax[0, 0], db.T, (v[0] - dv / 2, v[-1] + dv / 2, 0, r[-1]), "Power (dB)",
            vmin=np.percentile(db, 5), fig=fig)
    here = det[det["frame"] == f]
    ax[0, 0].scatter(v[here["doppler_bin"]], r[here["range_bin"]], s=60, facecolors="none",
                     edgecolors=SERIES[1], linewidths=2, label=f"{len(here)} detections")
    ax[0, 0].legend(frameon=False, labelcolor=INK, loc="upper right")
    style_axes(ax[0, 0], f"Frame {f}: cells above the CA-CFAR threshold", "Velocity (m/s)", "Range (m)", grid=False)
    counts = np.bincount(det["frame"], minlength=power.shape[0])
    ax[0, 1].plot(ctx["time_s"], counts, color=SERIES[0], linewidth=2, drawstyle="steps-mid")
    from matplotlib.ticker import MaxNLocator
    ax[0, 1].yaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0, 1].set_ylim(bottom=0)
    style_axes(ax[0, 1], "Detections per frame", "Time (s)", "Detections")
    p = ctx["params"]["cfar"]
    return finish(fig, f"6. 2D CFAR (guard {p.guard}, train {p.train}, Pfa {p.pfa:g})")


def range_azimuth(ctx):
    ra, az, r, f = ctx["range_azimuth"], ctx["azimuth_deg"], ctx["range_m"], _frame(ctx)
    db = power_db(ra)
    fig, ax = figure(1, 1, width=9, height=5.5)
    heatmap(ax[0, 0], db, (az[0], az[-1], 0, r[-1]), "Power (dB)", vmin=np.percentile(db, 20), fig=fig)
    style_axes(ax[0, 0], f"Frame {f}, after clutter removal, horizontal FFT over the AOP virtual array",
               "Azimuth (°)", "Range (m)", grid=False)
    return finish(fig, "7. Range–azimuth map")


def point_cloud(ctx):
    pts = ctx["points"]
    fig, ax = figure(1, 2, width=13, height=5.5)
    vmax = max(np.abs(pts["velocity"]).max(), 0.1) if len(pts) else 1.0
    # Near-zero velocity maps to the light-grey midpoint, so every point gets a muted ring
    ring = {"s": 22, "edgecolors": MUTED, "linewidths": 0.6}
    sc = ax[0, 0].scatter(pts["x"], pts["y"], c=pts["velocity"], cmap=colormap("diverging"), vmin=-vmax, vmax=vmax, **ring)
    style_axes(ax[0, 0], "Top view (x lateral, y along boresight)", "x (m)", "y (m)")
    ax[0, 0].set_aspect("equal", adjustable="datalim")
    ax[0, 1].scatter(pts["y"], pts["z"], c=pts["velocity"], cmap=colormap("diverging"), vmin=-vmax, vmax=vmax, **ring)
    style_axes(ax[0, 1], "Side view (y forward, z up)", "y (m)", "z (m)")
    bar = fig.colorbar(sc, ax=ax[0, 1], pad=0.02)
    bar.set_label("Velocity (m/s)")
    frames = len(np.unique(pts["frame"])) if len(pts) else 0
    return finish(fig, f"8. Point cloud — {len(pts)} points from {frames} frames (angle signs not yet calibrated)")


# ------------------------------------------------------------------ vital-sign stages
def target_bin(ctx):
    r, score, b = ctx["range_m"], ctx["motion_score"], ctx["chest_bin"]
    lo, hi = ctx["params"]["range_min_m"], ctx["params"]["range_max_m"]
    fig, ax = figure(1, 2, width=13, height=4.8)
    ax[0, 0].axvspan(lo, hi, color="#e1e0d9", alpha=0.6, linewidth=0, label="Search window")
    ax[0, 0].plot(r, score, color=SERIES[0], linewidth=2)
    mark_point(ax[0, 0], r[b], score[b], f"{r[b]:.2f} m")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], "Temporal variation of each range bin", "Range (m)", "Variation (|x − x̄|)")
    data, t = ctx["range_time_db"], ctx["time_s"]
    view = r <= max(hi * 1.5, r[b] + 0.5)
    heatmap(ax[0, 1], data[:, view].T, (t[0], t[-1], 0, r[view][-1]), "Magnitude (dB)",
            vmin=np.percentile(data[:, view], 5), fig=fig)
    ax[0, 1].axhline(r[b], color=SERIES[1], linewidth=2)
    style_axes(ax[0, 1], "Range–time, orange line = selected bin", "Time (s)", "Range (m)", grid=False)
    return finish(fig, "4. Chest range-bin selection")


def phase(ctx):
    z, t = ctx["chest_iq"], ctx["time_s"]
    fig, ax = figure(1, 2, width=13, height=4.8)
    ax[0, 0].plot(z.real, z.imag, ".", color=SERIES[0], markersize=3)
    ax[0, 0].set_aspect("equal", adjustable="datalim")
    style_axes(ax[0, 0], "Complex signal at the chest bin (arc = phase oscillation)", "I", "Q")
    ax[0, 1].plot(t, ctx["phase_wrapped"], color=MUTED, linewidth=1, label="Wrapped phase (−π..π)")
    ax[0, 1].plot(t, ctx["phase_unwrapped"], color=SERIES[0], linewidth=2, label="Unwrapped phase")
    ax[0, 1].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 1], "Phase over time", "Time (s)", "Phase (rad)")
    return finish(fig, "5. Phase extraction and unwrapping")


def displacement(ctx):
    t, d = ctx["time_s"], ctx["displacement_mm"]
    fig, ax = figure(1, 1, height=4.5)
    ax[0, 0].plot(t, d, color=SERIES[0], linewidth=2)
    style_axes(ax[0, 0], f"d = phase·λ/4π, linear trend removed; {ctx['impulses_removed']} impulses removed",
               "Time (s)", "Displacement (mm)")
    return finish(fig, "6. Chest displacement")


def bands(ctx):
    t = ctx["time_s"]
    fig, ax = figure(1, 2, width=13, height=4.8)
    ax[0, 0].plot(t, ctx["displacement_mm"], color=MUTED, linewidth=1.2, label="Displacement")
    ax[0, 0].plot(t, ctx["breath_mm"], color=SERIES[0], linewidth=2, label="Breathing 0.1–0.5 Hz")
    ax[0, 0].legend(frameon=False, labelcolor=INK)
    style_axes(ax[0, 0], "Breathing component", "Time (s)", "mm")
    ax[0, 1].plot(t, ctx["heart_mm"], color=SERIES[1], linewidth=2)
    style_axes(ax[0, 1], "Heartbeat component 0.8–2.0 Hz", "Time (s)", "mm")
    return finish(fig, "7. Band-pass filtering (4th-order Butterworth, zero-phase)")


def rates(ctx):
    fig, ax = figure(1, 2, width=13, height=4.8)
    for a, est, band, color, unit, name in (
            (ax[0, 0], ctx["breath"], ctx["params"]["breath_band"], SERIES[0], "breaths/min", "Breathing spectrum"),
            (ax[0, 1], ctx["heart"], ctx["params"]["heart_band"], SERIES[1], "beats/min", "Heart-rate spectrum")):
        view = (est.freqs >= band[0] - 0.1) & (est.freqs <= band[1] + 0.3)
        a.axvspan(band[0] * 60, band[1] * 60, color="#e1e0d9", alpha=0.6, linewidth=0)
        a.plot(est.freqs[view] * 60, est.spectrum[view], color=color, linewidth=2)
        peak = np.argmin(np.abs(est.freqs - est.freq_hz))
        mark_point(a, est.bpm, est.spectrum[peak], f"{est.bpm:.0f} {unit} (confidence {est.confidence:.2f})", color)
        a.set_ylim(0, est.spectrum[view].max() * 1.18)          # headroom for the peak label
        style_axes(a, name, f"Frequency ({unit})", "Spectral magnitude")
    heart_band = ctx["params"]["heart_band"]
    shown = [h for h in ctx["heart_avoid_hz"] if heart_band[0] - 0.1 <= h <= heart_band[1] + 0.3]
    for harmonic in shown:
        ax[0, 1].axvline(harmonic * 60, color=MUTED, linestyle="--", linewidth=1)
    note = " (dashed: breathing harmonics, skipped)" if shown else ""
    return finish(fig, f"8. Breathing {ctx['breath'].bpm:.0f} breaths/min · "
                       f"heart rate {ctx['heart'].bpm:.0f} beats/min{note}")
