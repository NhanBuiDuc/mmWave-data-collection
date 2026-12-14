"""One ~30-s MP4 per processing step (English, kept simple), drawn from s2m/out/<run>/steps.npz + trace.json
(matplotlib + ffmpeg). Each video has one or two pictures and one plain-language sentence at a time.

    python -m s2m.videos s2m/out/20261125_Ha_lan1_P5 [--only 1,8,13] [--seconds 30] [--fps 20]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402
from matplotlib.animation import FFMpegWriter                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                 # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection              # noqa: E402

# ------------------------------------------------------------------------------------------------- dark video theme
BG, PANEL = "#1a1a19", "#222220"
INK, INK2, MUTED, GRID = "#f0efec", "#c3c2b7", "#8f8e86", "#3a3a37"
C = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]   # categorical, dark steps
BLUE_RAMP = ["#1a1a19", "#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7",
             "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"]
SEQ = LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div", ["#f0a07a", "#d95926", "#7a3a20", "#3a3a37", "#1c4a80", "#3987e5", "#9ec5f4"])
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "DejaVu Sans", "legend.frameon": False,
                     "legend.fontsize": 9.5, "lines.linewidth": 1.8, "axes.spines.top": False, "axes.spines.right": False})

BIN_CM = 4.682
STEPS = {}


def step(num, title, section):
    def deco(f):
        STEPS[num] = (title, section, f)
        return f
    return deco


def ph(t, a, b):
    """progress of a phase [a, b] of the video, 0..1."""
    return float(np.clip((t - a) / (b - a), 0, 1))


def shape_txt(s):
    return "(" + ", ".join(str(x) for x in s) + ")"


class Ctx:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.d = dict(np.load(run_dir / "steps.npz", allow_pickle=True))
        self.T = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))

    def __getitem__(self, k):
        return self.d[k]


def new_fig(num, title, section, ctx):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.02, 0.95, f"Step {num}", fontsize=13, color=C[0], weight="bold")
    fig.text(0.1, 0.95, title, fontsize=17, color=INK, weight="bold")
    fig.text(0.98, 0.95, section, fontsize=10, color=MUTED, ha="right")
    T = ctx.T
    fig.text(0.02, 0.018, f"Session {T['session']} · point {T['point']} · {T['L']} s of radar data", fontsize=9, color=MUTED)
    return fig


def caption(fig):
    return fig.text(0.5, 0.065, "", ha="center", fontsize=13, color=INK)


def badge(fig, x=0.98, y=0.018):
    """bottom-right 'shape' badge."""
    return fig.text(x, y, "", ha="right", fontsize=11, color=C[3], weight="bold", family="DejaVu Sans Mono")


def say(cap, t, lines):
    """lines = [(t_from, text), ...] -> the last line whose t_from <= t."""
    txt = ""
    for a, s in lines:
        if t >= a:
            txt = s
    cap.set_text(txt)


def reveal(img, A, frac, axis=0):
    """show the first `frac` of A along `axis` (rest NaN)."""
    B = np.full(A.shape, np.nan, float)
    k = int(frac * A.shape[axis])
    sl = [slice(None)] * A.ndim
    sl[axis] = slice(0, k)
    B[tuple(sl)] = A[tuple(sl)]
    img.set_data(B)


# ================================================================================================ steps
@step(1, "Raw bytes → complex samples", "README A.2")
def s01(fig, x):
    head, c0 = x["s01_int16_head"][:32], x["s01_c_frame0"]
    ax1 = fig.add_axes([0.06, 0.56, 0.9, 0.3])
    ax2 = fig.add_axes([0.06, 0.15, 0.9, 0.31])
    cap, bd = caption(fig), badge(fig)
    n = len(head)
    bars = ax1.bar(np.arange(n), np.zeros(n), color=[C[0] if i % 2 == 0 else C[1] for i in range(n)], width=0.8)
    ax1.set_xlim(-1, n)
    ax1.set_ylim(min(head.min(), -10) * 1.25, max(head.max(), 10) * 1.25)
    ax1.set_title("The file is a long list of 16-bit numbers   (blue = real part I, orange = imaginary part Q)")
    ax1.set_xlabel("position in the file")
    s = np.arange(256)
    re, im = c0[0, 0, 0].real, c0[0, 0, 0].imag
    l_re, = ax2.plot([], [], color=C[0], label="real (I)")
    l_im, = ax2.plot([], [], color=C[1], label="imaginary (Q)")
    ax2.set_xlim(0, 255)
    v = max(np.abs(re).max(), np.abs(im).max()) * 1.15
    ax2.set_ylim(-v, v)
    ax2.set_title("Pairs of numbers become one complex sample → one chirp = 256 samples")
    ax2.set_xlabel("sample")
    ax2.legend(loc="upper right", ncol=2)

    def upd(t):
        k = int(ph(t, 0.03, 0.4) * n)
        for i, b in enumerate(bars):
            b.set_height(head[i] if i < k else 0)
        m = int(ph(t, 0.45, 0.85) * 256)
        l_re.set_data(s[:m], re[:m])
        l_im.set_data(s[:m], im[:m])
        bd.set_text("one frame = 24,576 numbers" if t < 0.45 else "shape (frames, 4, 3, 4, 256) complex")
        say(cap, t, [(0, "The radar writes its measurements as plain 16-bit integers."),
                     (0.45, "Every two numbers form one complex sample: real + imaginary."),
                     (0.85, "Result: complex samples, ready for signal processing.")])
    return upd


@step(2, "How one frame is organised", "README A.3")
def s02(fig, x):
    A = x["s02_frame0_abs"].reshape(48, 256)
    W = x["s02_chirp_tx1rx1"]
    ax1 = fig.add_axes([0.06, 0.15, 0.4, 0.7])
    ax2 = fig.add_axes([0.56, 0.15, 0.4, 0.7])
    cap, bd = caption(fig), badge(fig)
    im1 = ax1.imshow(np.full_like(A, np.nan), aspect="auto", cmap=SEQ, vmin=0, vmax=np.percentile(A, 99))
    ax1.set_title("One frame: 48 chirps × 256 samples")
    ax1.set_xlabel("sample")
    ax1.set_yticks([6 + 12 * i for i in range(4)], [f"loop {i + 1}" for i in range(4)])
    for i in range(1, 4):
        ax1.axhline(12 * i - 0.5, color=INK, lw=1)
    ax1.grid(False)
    im2 = ax2.imshow(np.full_like(W, np.nan), aspect="auto", cmap=DIV, vmin=-np.abs(W).max(), vmax=np.abs(W).max(),
                     extent=[0, 256, 2.0, 0])
    ax2.set_title("The same chirp, frame after frame (200 per second)")
    ax2.set_xlabel("sample")
    ax2.set_ylabel("time (s)")
    ax2.grid(False)

    def upd(t):
        reveal(im1, A, ph(t, 0.03, 0.45))
        reveal(im2, W, ph(t, 0.5, 0.92))
        bd.set_text("frame = (4 loops, 3 TX, 4 RX, 256 samples)")
        say(cap, t, [(0, "Each frame holds 4 loops × 3 transmitters × 4 receivers = 48 chirps."),
                     (0.5, "Frames repeat 200 times per second; the chest motion shows up across frames."),
                     (0.92, "3 transmitters × 4 receivers = 12 virtual channels.")])
    return upd


@step(3, "Lost frames", "README A.4")
def s03(fig, x):
    dt, inv = x["s03_dt_ms"], x["s03_invalid"]
    z = x["s07_z_chest"][:, 0]
    ax1 = fig.add_axes([0.06, 0.56, 0.9, 0.29])
    ax2 = fig.add_axes([0.06, 0.15, 0.9, 0.31])
    cap, bd = caption(fig), badge(fig)
    tt = np.arange(1, len(dt) + 1) / 200
    ln, = ax1.plot([], [], color=C[0], lw=0.9)
    ax1.set_xlim(0, len(inv) / 200)
    ax1.set_ylim(0, max(12, np.percentile(dt, 99.9) * 1.3))
    ax1.axhline(5, color=MUTED, lw=1, ls="--")
    ax1.set_title(f"Time between frames as received by the PC (radar sends one every 5 ms) · lost frames here: {int(inv.sum())}")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("ms")
    mask = np.zeros(400, bool)
    mask[120:150] = True
    mask[260:268] = True
    re = z[:400].real
    t4 = np.arange(400) / 200
    fill = re.copy()
    fill[mask] = np.interp(t4[mask], t4[~mask], re[~mask])
    ax2.plot(t4, np.where(mask, np.nan, re), color=MUTED, lw=1.2, label="received")
    l_fill, = ax2.plot([], [], color=C[1], lw=2.4, label="filled in")
    ax2.set_title("Example: if frames are missing, the gap is filled with a straight line")
    ax2.set_xlabel("time (s)")
    ax2.legend(loc="upper right")

    def upd(t):
        m = int(ph(t, 0.03, 0.5) * len(dt))
        ln.set_data(tt[:m], dt[:m])
        p2 = ph(t, 0.55, 0.85)
        show = mask & (np.arange(400) < p2 * 400)
        l_fill.set_data(t4, np.where(show, fill, np.nan))
        bd.set_text(f"lost frames: {int(inv.sum())} / {len(inv)}")
        say(cap, t, [(0, "The radar sends a frame every 5 ms; the PC logs when each one arrives and whether bytes are missing."),
                     (0.55, "Frames reported as incomplete are marked and filled by interpolation."),
                     (0.85, "This recording segment has no lost frames.")])
    return upd


@step(4, "Range FFT: from samples to distance", "README A.5")
def s04(fig, x):
    P = x["s04_profile512_frame0"].mean(0)[:42]
    RT = x["s04_rt512"]
    ax1 = fig.add_axes([0.06, 0.15, 0.4, 0.7])
    ax2 = fig.add_axes([0.56, 0.15, 0.4, 0.7])
    cap, bd = caption(fig), badge(fig)
    cm = np.arange(42) / 2 * BIN_CM
    l1, = ax1.plot([], [], color=C[0], marker="o", ms=3)
    ax1.set_xlim(0, cm[-1])
    ax1.set_yscale("log")
    ax1.set_ylim(P[1:].min() * 0.6, P.max() * 2)
    ax1.set_title("Reflection strength vs distance (one frame)")
    ax1.set_xlabel("distance from radar (cm)")
    rt = 20 * np.log10(RT + 1e-6)
    im = ax2.imshow(np.full_like(rt, np.nan), aspect="auto", cmap=SEQ, vmin=np.percentile(rt, 5), vmax=rt.max(),
                    extent=[0, cm[-1], len(RT) / 200, 0])
    ax2.set_title("Distance × time: the chest moves a little")
    ax2.set_xlabel("distance from radar (cm)")
    ax2.set_ylabel("time (s)")
    ax2.grid(False)

    def upd(t):
        m = int(ph(t, 0.03, 0.35) * 42)
        l1.set_data(cm[:m], P[:m])
        reveal(im, rt, ph(t, 0.4, 0.88))
        bd.set_text("range profile (frames, 12 channels, 42) complex")
        say(cap, t, [(0, "An FFT over the 256 samples turns each chirp into strength vs distance."),
                     (0.4, "Repeating it for every frame gives a distance × time picture."),
                     (0.88, "The 4 loops are averaged; only the first ~1 m is kept.")])
    return upd


@step(5, "Gain correction for near distances", "README A.6")
def s05(fig, x):
    g, b, a = x["s05_gain_db"], x["s05_before"], x["s05_after"]
    cm = np.arange(42) / 2 * BIN_CM
    ax1 = fig.add_axes([0.06, 0.15, 0.4, 0.7])
    ax2 = fig.add_axes([0.56, 0.15, 0.4, 0.7])
    cap, bd = caption(fig), badge(fig)
    gl, = ax1.plot([], [], color=C[1], marker="o", ms=4)
    ax1.set_xlim(0, cm[-1])
    ax1.set_ylim(-32, 1)
    ax1.set_title("Hardware filter loss (dB)")
    ax1.set_xlabel("distance (cm)")
    ax2.plot(cm, b, color=MUTED, label="before")
    la, = ax2.plot([], [], color=C[0], lw=2.4, label="after correction")
    ax2.set_yscale("log")
    ax2.set_xlim(0, cm[-1])
    ax2.set_title("Average reflection strength")
    ax2.set_xlabel("distance (cm)")
    ax2.legend()

    def upd(t):
        m = max(1, int(ph(t, 0.03, 0.4) * 42))
        gl.set_data(cm[:m], g[:m])
        k = int(ph(t, 0.45, 0.85) * 42)
        la.set_data(cm[:k], a[:k])
        bd.set_text("same shape, corrected level")
        say(cap, t, [(0, "The radar's high-pass filter weakens reflections close to the radar."),
                     (0.45, "Each distance is multiplied back up by the known loss."),
                     (0.85, "This changes the level only, not the motion signal.")])
    return upd


@step(6, "Nine readings at slightly shifted distances", "README A.7")
def s06(fig, x):
    pos, gos = x["s06_pos"], x["s06_gos"]
    from s2m.frontend import DELTA
    ax1 = fig.add_axes([0.08, 0.17, 0.88, 0.66])
    cap, bd = caption(fig), badge(fig)
    order = np.argsort([DELTA[int(g)] for g in gos])
    sc = []
    for r, i in enumerate(order):
        d = DELTA[int(gos[i])]
        col = MUTED if d == 0 else (C[1] if d < 0 else C[0])
        sc.append(ax1.scatter([], [], s=28, color=col))
        ax1.text(2.9 * BIN_CM, r, f"shift {d * BIN_CM:+.1f} cm", va="center", ha="right", fontsize=9.5, color=INK2)
    ax1.set_xlim(1.4 * BIN_CM, 21 * BIN_CM)
    ax1.set_ylim(-0.7, 8.7)
    ax1.set_yticks([])
    ax1.set_title("Each row = one reading: the same 18 distance points, shifted by a fraction of a bin")
    ax1.set_xlabel("distance from radar (cm)")

    def upd(t):
        k = ph(t, 0.03, 0.7) * 9
        for r, i in enumerate(order):
            sc[r].set_offsets(np.c_[pos[i] * BIN_CM, np.full(18, r)] if r < k else np.zeros((0, 2)))
        bd.set_text("9 readings × (frames, 12, 18)")
        say(cap, t, [(0, "The chest rarely sits exactly on a distance bin."),
                     (0.35, "So the profile is read 9 times, shifted by up to ±2.3 cm."),
                     (0.75, "Later, results are averaged over the readings to cancel this alignment noise.")])
    return upd


@step(7, "10-second windows: still part and moving part", "README A.8")
def s07(fig, x):
    z = x["s07_z_chest"][:, 0]
    starts = x.T["window_starts_s"]
    ax0 = fig.add_axes([0.06, 0.74, 0.9, 0.1])
    ax1 = fig.add_axes([0.3, 0.13, 0.4, 0.55])
    cap, bd = caption(fig), badge(fig)
    ax0.set_xlim(0, x.T["L"])
    ax0.set_ylim(0, 1)
    ax0.set_yticks([])
    ax0.grid(False)
    for i, a in enumerate(starts):
        ax0.add_patch(plt.Rectangle((a + 0.1, 0.15), 9.8, 0.7, color=C[i % 8], alpha=0.35))
        ax0.text(a + 5, 0.5, f"window {i + 1}", ha="center", va="center", fontsize=10)
    ax0.set_title(f"{x.T['L']} s → {len(starts)} windows of 10 s")
    cur = ax0.axvline(0, color=INK, lw=1.5)
    s = z.mean()
    tr, = ax1.plot([], [], color=C[0], lw=0.8)
    dot = ax1.scatter([], [], color=C[1], s=40, zorder=3)
    ax1.annotate("", xy=(s.real, s.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=C[3], lw=2.5))
    r = np.abs(z - s).max() * 1.3
    span = max(abs(s.real), abs(s.imag)) + r
    ax1.set_xlim(-span, span)
    ax1.set_ylim(-span, span)
    ax1.set_aspect("equal")
    ax1.set_title("Chest signal in the complex plane (yellow arrow = still part)")

    def upd(t):
        m = max(1, int(ph(t, 0.05, 0.9) * len(z)))
        cur.set_xdata([m / 200])
        tr.set_data(z[:m].real, z[:m].imag)
        dot.set_offsets([[z[m - 1].real, z[m - 1].imag]])
        bd.set_text("window = (2000 frames, 12, 18) complex")
        say(cap, t, [(0, "The signal is cut into 10-second windows."),
                     (0.35, "Still objects give a fixed arrow; breathing and heartbeat make small wiggles around its tip."),
                     (0.7, "The still part is subtracted; only the moving part is analysed.")])
    return upd


@step(8, "Spectrum maps (40 frequency cells)", "README A.9")
def s08(fig, x):
    Pl, m40, sb, cells = x["s08_P_logmean"], x["s08_m40"], x["s08_sbp"], x["s08_cells"]
    jc = x.T["chest"]["dbp_bin"][0] - 3
    ax1 = fig.add_axes([0.06, 0.15, 0.42, 0.7])
    ax2 = fig.add_axes([0.56, 0.15, 0.18, 0.7])
    ax3 = fig.add_axes([0.79, 0.15, 0.18, 0.7])
    cap, bd = caption(fig), badge(fig)
    f = np.arange(400) * 0.25
    pl, = ax1.plot([], [], color=C[0])
    ax1.set_xscale("log")
    ax1.set_xlim(0.1, 100)
    ax1.set_ylim(Pl[1:, jc].min() - 0.5, Pl[1:, jc].max() + 0.8)
    ax1.set_title("Frequency content at the chest")
    ax1.set_xlabel("frequency (Hz)")
    ax1.set_ylabel("log power")
    for a, b, n, col in ((0.1, 0.6, "breathing", C[2]), (0.8, 3.0, "heart", C[1])):
        ax1.axvspan(a, b, color=col, alpha=0.15)
        ax1.text(np.sqrt(a * b), Pl[1:, jc].max() + 0.5, n, ha="center", fontsize=10, color=INK)
    vls = [ax1.axvline(c, color=GRID, lw=0.7, visible=False) for c in cells]
    mats = []
    for ax, M, ttl in ((ax2, m40[0], "DBP map"), (ax3, sb[0], "SBP map")):
        im = ax.imshow(np.full((18, 40), np.nan), aspect="auto", cmap=SEQ, vmin=np.percentile(M, 2), vmax=np.percentile(M, 99.5),
                       origin="lower", extent=[0, 40, 3 * BIN_CM, 21 * BIN_CM])
        ax.set_title(ttl)
        ax.set_xlabel("frequency cell")
        ax.grid(False)
        mats.append((im, M))
    ax2.set_ylabel("distance (cm)")

    def upd(t):
        k = int(ph(t, 0.03, 0.35) * 400)
        pl.set_data(f[1:k], Pl[1:k, jc])
        p3 = ph(t, 0.38, 0.5)
        for i, v in enumerate(vls):
            v.set_visible(i < p3 * 41)
        if t >= 0.52:
            ch = min(11, int(ph(t, 0.52, 0.98) * 12))
            for im, M in mats:
                im.set_data(M[ch])
            bd.set_text(f"map = (12 channels, 18 distances, 40 cells) · channel {ch + 1}")
        else:
            bd.set_text("")
        say(cap, t, [(0, "For each distance, we measure how much power is at each frequency."),
                     (0.38, "The frequency axis is grouped into 40 cells from 0.1 to 50 Hz."),
                     (0.52, "Result: a map per channel — distance × frequency. Breathing and heart sit on the left.")])
    return upd


@step(9, "Finding the chest", "README A.10")
def s09(fig, x):
    r, cf = x["s09_r"], x["s09_cfrac"]
    from s2m.frontend import crop
    bins = np.arange(3, 21)
    cm = bins * BIN_CM
    ax1 = fig.add_axes([0.06, 0.15, 0.55, 0.7])
    ax2 = fig.add_axes([0.68, 0.15, 0.28, 0.7])
    cap, bd = caption(fig), badge(fig)
    ax1.axvspan(6 * BIN_CM, 16 * BIN_CM, color=C[2], alpha=0.1)
    ax1.text(11 * BIN_CM, 0.02, "search zone", ha="center", color=INK2, fontsize=10, transform=ax1.get_xaxis_transform())
    nW = r.shape[1]
    ls = [ax1.plot([], [], color=C[i], marker="o", ms=4, label=f"window {i + 1}")[0] for i in range(nW)]
    vl = ax1.axvline(np.nan, color=C[3], lw=2)
    ax1.set_xlim(cm[0] - 2, cm[-1] + 2)
    ax1.set_ylim(np.nanmin(r[0]) - 0.3, np.nanmax(r[0]) + 0.3)
    ax1.set_title("Breathing power at each distance")
    ax1.set_xlabel("distance from radar (cm)")
    ax1.legend(loc="upper left")
    c0 = int(x["s09_chest"][0, 0])
    csb = int(np.round(x["s09_cfrac_sbp"][0]))
    sp = [crop(csb, 1, 9), crop(c0, 1, 5)]
    ax2.set_xlim(cm[0] - 2, cm[-1] + 2)
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_yticks([0, 1], ["SBP: 9 bins", "DBP: 5 bins"])
    ax2.set_title("Region kept for the models")
    ax2.set_xlabel("distance (cm)")
    rects = [ax2.barh(i, 0, left=(s_[0] - 0.5) * BIN_CM, color=C[i], alpha=0.7, height=0.5) for i, s_ in enumerate(sp)]
    ax2.axvline(cf[0, 0] * BIN_CM, color=C[3], lw=2)

    def upd(t):
        for i in range(nW):
            m = int(ph(t, 0.03 + 0.12 * i, 0.15 + 0.12 * i) * 18)
            ls[i].set_data(cm[:m], r[0, i, :m])
        if t > 0.42:
            vl.set_xdata([cf[0, 0] * BIN_CM])
        for i, rc in enumerate(rects):
            q = ph(t, 0.55 + 0.1 * i, 0.65 + 0.1 * i)
            for b in rc:
                b.set_width(len(sp[i]) * BIN_CM * q)
        bd.set_text(f"chest found at {cf[0, 0] * BIN_CM:.0f} cm")
        say(cap, t, [(0, "The chest is where breathing is strongest."),
                     (0.42, f"Here the peak is at about {cf[0, 0] * BIN_CM:.0f} cm (fine position by fitting a parabola)."),
                     (0.55, "Only a few distance bins just behind the chest are kept for the models."),
                     (0.85, "For comparison, the README example (a training session) found the chest at about 42 cm.")])
    return upd


@step(10, "Extra DBP feature maps", "README A.11")
def s10(fig, x):
    items = [("beat shape (bsm)", x["s10_bsm"][0][0]), ("link to chest (xr)", x["s10_xr"][0][2]),
             ("link to neighbour (xra)", x["s10_xra"][0][2]), ("50–100 Hz noise (hf)", x["s10_hf"][0][0])]
    axs = [fig.add_axes([0.06 + 0.235 * i, 0.15, 0.2, 0.68]) for i in range(4)]
    cap, bd = caption(fig), badge(fig)
    ims = []
    for i, (ax, (name, M)) in enumerate(zip(axs, items)):
        cmap, lo, hi = (DIV, -np.abs(M).max(), np.abs(M).max()) if M.min() < 0 else (SEQ, M.min(), M.max())
        im = ax.imshow(np.full_like(M, np.nan), aspect="auto", cmap=cmap, vmin=lo, vmax=hi, origin="lower",
                       extent=[0, 40, 3 * BIN_CM, 21 * BIN_CM])
        ax.set_title(name, fontsize=11, color=C[i])
        ax.set_xlabel("cell")
        ax.grid(False)
        if i == 0:
            ax.set_ylabel("distance (cm)")
        ims.append((im, M))

    def upd(t):
        for i, (im, M) in enumerate(ims):
            reveal(im, M, ph(t, 0.03 + 0.2 * i, 0.2 + 0.2 * i))
        bd.set_text("each (3 or 12, 18, 40)")
        say(cap, t, [(0, "Beat shape: the average heartbeat waveform at each distance."),
                     (0.23, "Link to chest: how similar each distance moves compared with the chest."),
                     (0.43, "Link to neighbour: the same, between two adjacent distances."),
                     (0.63, "High-frequency noise: no heartbeat, but describes the background."),
                     (0.83, "These maps are stacked with the DBP map as extra input channels.")])
    return upd


@step(11, "Finding individual heartbeats", "README A.12")
def s11(fig, x):
    phs, tk = x["s11_ph"], x["s11_tk"]
    B = x.T["beat"]
    ci, T = B["ci"], B["T"]
    W, m = x["s11_W"].astype(np.float32), x["s11_m"]
    acf = x["s11_acf_env"]
    ax1 = fig.add_axes([0.06, 0.56, 0.62, 0.28])
    ax3 = fig.add_axes([0.75, 0.56, 0.21, 0.28])
    ax4 = fig.add_axes([0.06, 0.16, 0.9, 0.29])
    cap, bd = caption(fig), badge(fig)
    tt = np.arange(phs.shape[-1]) / 100
    p0 = phs[0, ci]
    ax1.plot([], [])
    l1, = ax1.plot([], [], color=C[0], lw=1.2)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(p0.min() * 1.15, p0.max() * 1.15)
    ax1.set_title("Chest displacement (mm) with detected beats")
    ax1.set_xlabel("time (s)")
    vl = [ax1.axvline(np.nan, color=C[3], lw=1.2) for _ in tk]
    lags = np.arange(len(acf)) / 100
    l3, = ax3.plot([], [], color=C[2])
    ax3.set_xlim(0, 2.5)
    ax3.set_ylim(min(-0.5, acf[:250].min()), 1.05)
    ax3.set_title("Repetition check")
    ax3.set_xlabel("delay (s)")
    tv = ax3.axvline(np.nan, color=C[3], lw=1.5)
    tt3 = ax3.text(1.35, 0.8, "", fontsize=10, color=INK)
    kept = np.nonzero(m)[0]
    jj = ci
    ws = [ax4.plot([], [], color=C[i % 8], lw=1.1, alpha=0.85)[0] for i in range(len(kept))]
    ax4.set_xlim(0, 63)
    ax4.set_ylim(W[kept, jj, 0].min() * 1.1, W[kept, jj, 0].max() * 1.1)
    ax4.set_title("Each beat is cut out and resampled to 64 points (x axis: one beat)")

    def upd(t):
        k = int(ph(t, 0.03, 0.3) * len(tt))
        l1.set_data(tt[:k], p0[:k])
        p2 = ph(t, 0.3, 0.45)
        l3.set_data(lags[: int(p2 * 250)], acf[: int(p2 * 250)])
        if p2 >= 1:
            tv.set_xdata([T])
            tt3.set_text(f"{60 / T:.0f} beats/min")
        p3 = ph(t, 0.45, 0.62)
        for i, v in enumerate(tk):
            vl[i].set_xdata([v] if i < p3 * len(tk) else [np.nan])
        p4 = ph(t, 0.62, 0.88)
        for i, kk in enumerate(kept):
            ws[i].set_data(np.arange(64), W[kk, jj, 0]) if i < p4 * len(kept) else ws[i].set_data([], [])
        bd.set_text(f"{int(m.sum())} beats → tokens (24 slots, 48, 2, 64)")
        say(cap, t, [(0, "The radar phase is turned into chest displacement in millimetres."),
                     (0.3, "The signal is compared with a delayed copy of itself to find the beat period."),
                     (0.45, "Beat times are placed one period apart and snapped to the nearest peak."),
                     (0.62, "Each beat becomes a small 'token' for the beat Transformer models.")])
    return upd


@step(12, "Possible chest positions", "README A.13")
def s12(fig, x):
    bpl, cb, cw = x["s12_bpl"], x["s12_cand_bins"], x["s12_cand_w"]
    bins = np.arange(4, 20)
    cm = bins * BIN_CM
    ax = fig.add_axes([0.08, 0.15, 0.86, 0.7])
    cap, bd = caption(fig), badge(fig)
    r = np.log10(np.mean(10.0 ** bpl[0][..., 0].astype(np.float64), 0))
    l_, = ax.plot([], [], color=C[0], marker="o", ms=5)
    ax.set_xlim(cm[0] - 3, cm[-1] + 3)
    ax.set_ylim(r.min() - 0.3, r.max() + 0.7)
    ax.set_title("Breathing power over the search region (window 1)")
    ax.set_xlabel("distance from radar (cm)")
    bars = []
    for j in range(cb.shape[1]):
        b = int(cb[0, j])
        if b < 0:
            continue
        bb = ax.bar(b * BIN_CM, 0, bottom=r.min() - 0.3, color=C[1 + j], width=2.5, alpha=0.85)
        tx = ax.text(b * BIN_CM, r[b - 4] + 0.2, "", ha="center", fontsize=11, color=INK)
        bars.append((bb, tx, r[b - 4] - (r.min() - 0.3), cw[0, j], j))

    def upd(t):
        k = int(ph(t, 0.03, 0.35) * 16)
        l_.set_data(cm[:k], r[:k])
        for bb, tx, h, w, j in bars:
            q = ph(t, 0.4 + 0.12 * j, 0.52 + 0.12 * j)
            for b in bb:
                b.set_height(h * q)
            tx.set_text(f"#{j + 1}  weight {w:.2f}" if q >= 1 else "")
        bd.set_text("up to 3 candidates per window")
        say(cap, t, [(0, "The beat models are not sure which bin is the chest."),
                     (0.4, "So up to 3 local peaks are tried as the chest, each with a weight."),
                     (0.8, "The model runs once per candidate; results are mixed using the weights.")])
    return upd


# ------------------------------------------------------------------------------------------------- tensors
NET_INFO = {
    "XSxikdO_sbp": ("SBP map CNN", "SBP map: 12 channels + 2 position channels"),
    "PSxikdO_sbp": ("SBP map CNN (10 s)", "SBP map: 12 channels + 2 position channels"),
    "PSxi_sbp": ("SBP map CNN (20/30 s)", "SBP map: 12 channels + 2 position channels"),
    "BSXaDHn_dbp": ("DBP multi-stream CNN", "DBP map + position + beat shape + links + noise"),
    "NXa2n_dbp": ("DBP CNN that picks its own bins", "whole search region (17 bins)"),
    "BSXaHA_dbp": ("DBP multi-stream CNN", "DBP map + position + beat shape + links + noise"),
    "RBSt_Laug_sbp": ("SBP beat Transformer (10 s)", "beats × channels × 2 bands × 64 points"),
    "RBS20t_sbp": ("SBP beat Transformer (20 s)", "beats × channels × 2 bands × 64 points"),
    "RBNdm_dbp": ("DBP beat Transformer", "beats × channels × 2 bands × 64 points"),
}
ORDER = list(NET_INFO)


def tensor_of(x, key):
    k = f"s13_{key}_z" if f"s13_{key}_z" in x.d else f"s13_{key}_W"
    return x.d[k][0] if k in x.d else None, x.T["models"][key].get("input_shapes", {})


def cuboid(ax, dims, color, alpha=0.35):
    a, b, c = dims
    v = np.array([[0, 0, 0], [a, 0, 0], [a, b, 0], [0, b, 0], [0, 0, c], [a, 0, c], [a, b, c], [0, b, c]])
    faces = [[v[i] for i in f] for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4))]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor=INK, alpha=alpha, linewidths=0.8))


@step(13, "The final model inputs (tensors)", "README B.4–B.7")
def s13(fig, x):
    ax3d = fig.add_axes([0.02, 0.12, 0.4, 0.66], projection="3d")
    axh = [fig.add_axes([0.46 + 0.13 * i, 0.2, 0.115, 0.5]) for i in range(4)]
    cap = caption(fig)
    head = fig.text(0.46, 0.84, "", fontsize=15, color=INK, weight="bold")
    sub = fig.text(0.46, 0.79, "", fontsize=11, color=INK2)
    shp = fig.text(0.04, 0.84, "", fontsize=18, color=C[3], weight="bold", family="DejaVu Sans Mono")
    state = {"key": None}
    keys = [k for k in ORDER if tensor_of(x, k)[0] is not None]
    seg = 1.0 / len(keys)

    def draw(key):
        A, shapes = tensor_of(x, key)
        ax3d.cla()
        for a in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            a.set_pane_color((0.13, 0.13, 0.125, 1))
            a.label.set_color(INK2)
        ax3d.tick_params(colors=MUTED, labelsize=7)
        if A.ndim == 3:                                 # map nets (C, K, F)
            Cc, K, F = A.shape
            cuboid(ax3d, (F, K, Cc), C[0])
            ax3d.set_xlabel("frequency cells")
            ax3d.set_ylabel("distance bins")
            ax3d.set_zlabel("channels")
            mx = max(F, K, Cc)
            shp.set_text(shape_txt([Cc, K, F]))
            idx = np.linspace(0, Cc - 1, 4).astype(int)
            sl = [(A[c], f"channel {c + 1}") for c in idx]
        else:                                          # beat nets (K, 33, 2, 64)
            K, Ch, Bd, S = A.shape
            cuboid(ax3d, (S, Ch, K), C[2])
            ax3d.set_xlabel("64 points")
            ax3d.set_ylabel("33 channels")
            ax3d.set_zlabel("beats")
            mx = max(S, Ch, K)
            shp.set_text(shape_txt([K, Ch, Bd, S]))
            mk = x.d.get(f"s13_{key}_m")
            kk = np.nonzero(mk[0])[0] if mk is not None else np.arange(K)
            sl = [(A[kk[min(i, len(kk) - 1)], :, 0, :], f"beat {kk[min(i, len(kk) - 1)] + 1}") for i in range(4)]
        ax3d.set_xlim(0, mx)
        ax3d.set_ylim(0, mx)
        ax3d.set_zlim(0, mx)
        for ax, (M, nm) in zip(axh, sl):
            ax.cla()
            v = np.nanmax(np.abs(M)) + 1e-9
            ax.imshow(M, aspect="auto", cmap=DIV, vmin=-v, vmax=v, origin="lower")
            ax.set_title(nm, fontsize=10)
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
        t_, d_ = NET_INFO[key]
        head.set_text(f"{t_}  ·  {key}")
        sub.set_text(d_)

    def upd(t):
        i = min(len(keys) - 1, int(t / seg))
        key = keys[i]
        if state["key"] != key:
            draw(key)
            state["key"] = key
        ax3d.view_init(elev=22, azim=-60 + 100 * ((t - i * seg) / seg))
        say(cap, t, [(0, "Map models get a 3-D block: channels × distance bins × frequency cells."),
                     (3 * seg, "DBP models stack extra feature maps as more channels."),
                     (6 * seg, "Beat models get a 4-D block: beats × channels × 2 bands × 64 points."),
                     (8 * seg, "Every input is standardised; each model has 12 members that all see the same input.")])
    return upd


@step(14, "Inside one model (SBP map CNN)", "README D.2")
def s14(fig, x):
    key = "XSxikdO_sbp"
    want = ("Conv2d", "MaxPool2d", "Pool", "GLinear")
    layers = [l_ for l_ in x.T["models"][key]["layers"] if l_["type"] in want and not l_["name"].startswith("me.se")]
    acts = {k.split("::", 1)[1]: v for k, v in x.d.items() if k.startswith(f"s14_{key}::")}
    A0 = x.d[f"s13_{key}_z"][0]
    names = {"Conv2d": "convolution", "MaxPool2d": "down-sample", "Pool": "pool to a vector", "GLinear": "dense layer"}
    seq = [("input", list(A0.shape), A0)] + [(names[l_["type"]], l_["out"], acts.get(l_["name"])) for l_ in layers]
    axl = fig.add_axes([0.03, 0.14, 0.3, 0.7])
    axl.axis("off")
    axm = [fig.add_axes([0.4 + 0.145 * i, 0.22, 0.13, 0.48]) for i in range(4)]
    cap = caption(fig)
    head = fig.text(0.4, 0.84, "", fontsize=15, color=INK, weight="bold")
    shp = fig.text(0.4, 0.78, "", fontsize=14, color=C[3], weight="bold", family="DejaVu Sans Mono")
    rows = [axl.text(0.0, 0.97 - i * 0.95 / len(seq), f"{i + 1:>2}. {n}", fontsize=11, color=MUTED, transform=axl.transAxes, va="top")
            for i, (n, _, _) in enumerate(seq)]
    seg = 1.0 / len(seq)
    state = {"i": -1}

    def show(i):
        name, shape, A = seq[i]
        head.set_text(name)
        shape = list(shape)
        shp.set_text(shape_txt(shape) + ("" if i == 0 else "   (rows, 12 members × …)"))
        for j, r in enumerate(rows):
            r.set_color(INK if j == i else (INK2 if j < i else MUTED))
            r.set_weight("bold" if j == i else "normal")
        for ax in axm:
            ax.cla()
            ax.axis("off")
        if A is None:
            return
        A = np.asarray(A, np.float32)
        if A.ndim == 3:
            nch = A.shape[0]
            per = nch // 12 if (i > 0 and nch % 12 == 0) else nch
            for ax, c in zip(axm, np.linspace(0, max(per - 1, 0), 4).astype(int)):
                v = np.abs(A[c]).max() + 1e-9
                ax.imshow(A[c], aspect="auto", cmap=DIV, vmin=-v, vmax=v, origin="lower")
                ax.set_title(f"feature map {c + 1}", fontsize=9.5)
        elif A.ndim == 2:
            ax = axm[0]
            ax.set_position([0.4, 0.2, 0.56, 0.52])
            v = np.abs(A).max() + 1e-9
            ax.imshow(A, aspect="auto", cmap=DIV, vmin=-v, vmax=v)
            ax.set_title("12 members (rows) × values", fontsize=10)

    def upd(t):
        i = min(len(seq) - 1, int(t / seg))
        if i != state["i"]:
            for k_, ax in enumerate(axm):
                ax.set_position([0.4 + 0.145 * k_, 0.22, 0.13, 0.48])
            show(i)
            state["i"] = i
        say(cap, t, [(0, "The input block enters the network."),
                     (seg, "Convolutions find patterns across distance and frequency."),
                     (0.55, "Down-sampling shrinks the maps; pooling turns them into one vector."),
                     (0.8, "Dense layers give one blood-pressure number per member.")])
    return upd


@step(15, "From model outputs to SBP / DBP", "README D.6–D.9")
def s15(fig, x):
    R = x.T["result"]
    om = R["omron"]
    pts = x.T.get("points")
    ax1 = fig.add_axes([0.08, 0.17, 0.34, 0.66])
    ax2 = fig.add_axes([0.53, 0.17, 0.43, 0.66])
    cap = caption(fig)
    ax1.set_xlim(-0.6, 1.6)
    hi = max(R["sbp"], om["sbp"]) * 1.2
    ax1.set_ylim(0, hi)
    ax1.set_xticks([0, 1], ["SBP", "DBP"])
    ax1.set_title(f"Point {x.T['point']}: radar vs cuff (mmHg)")
    br = ax1.bar([-0.18, 0.82], [0, 0], width=0.34, color=C[0], label="radar models")
    bo = ax1.bar([0.18, 1.18], [0, 0], width=0.34, color=MUTED, label="Omron cuff")
    ax1.legend(loc="upper right")
    tv = [ax1.text(xx, 0, "", ha="center", fontsize=11, color=INK) for xx in (-0.18, 0.82, 0.18, 1.18)]
    vals = [R["sbp"], R["dbp"], om["sbp"], om["dbp"]]
    if pts:
        ax2.set_xlim(-8, 8)
        ax2.set_ylim(54.5, 45.5)
        ax2.set_xlabel("left / right (cm)")
        ax2.set_ylabel("distance to chest (cm)")
        ax2.set_title("All 9 points: radar (top) vs cuff (bottom)")
        cells = []
        for p in sorted(pts, key=lambda d: d["point"]):
            tx = ax2.text(p["y_cm"], p["x_cm"], "", ha="center", va="center", fontsize=10, color=INK,
                          bbox=dict(boxstyle="round,pad=0.45", fc=PANEL, ec=C[0] if p["point"] == x.T["point"] else GRID, lw=1.5))
            cells.append((tx, p))
        mae_s = np.mean([abs(p["sbp"] - p["sbp_ref"]) for p in pts])
        mae_d = np.mean([abs(p["dbp"] - p["dbp_ref"]) for p in pts])
        summ = ax2.text(0, 54.2, "", ha="center", fontsize=11, color=INK)
    else:
        ax2.axis("off")
        cells, summ = [], None

    def upd(t):
        q = ph(t, 0.03, 0.3)
        for i, b in enumerate(list(br) + list(bo)):
            b.set_height(vals[[0, 1, 2, 3][i]] * q)
        for i, tx in enumerate(tv):
            tx.set_position((tx.get_position()[0], vals[i] * q + 2))
            tx.set_text(f"{vals[i]:.0f}" if q >= 1 else "")
        for j, (tx, p_) in enumerate(cells):
            on = ph(t, 0.4 + 0.04 * j, 0.44 + 0.04 * j) > 0
            tx.set_text(f"{p_['point']}\n{p_['sbp']:.0f}/{p_['dbp']:.0f}\n{p_['sbp_ref']:.0f}/{p_['dbp_ref']:.0f}" if on else "")
        if summ is not None and t > 0.8:
            summ.set_text(f"mean error: SBP {mae_s:.0f} · DBP {mae_d:.0f} mmHg")
        say(cap, t, [(0, "The map models and the beat models are averaged with fixed weights."),
                     (0.4, "The same steps were run on all 9 radar positions of this session."),
                     (0.8, "In this session the radar reads too high at every point; the chest was found farther away than in the README example.")])
    return upd


# ================================================================================================ render
def render(ctx: Ctx, num: int, out: Path, seconds: float, fps: int):
    title, section, f = STEPS[num]
    fig = new_fig(num, title, section, ctx)
    upd = f(fig, ctx)
    n = int(seconds * fps)
    w = FFMpegWriter(fps=fps, codec="libx264", bitrate=2500, extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"])
    path = out / f"step{num:02d}.mp4"
    with w.saving(fig, str(path), dpi=100):
        for i in range(n):
            upd(i / (n - 1))
            w.grab_frame()
    upd(1.0)
    fig.savefig(out / f"step{num:02d}.png", dpi=60)          # poster frame for the app (end state)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(prog="python -m s2m.videos")
    ap.add_argument("run_dir")
    ap.add_argument("--only", default="")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()
    plt.rcParams["animation.ffmpeg_path"] = shutil.which("ffmpeg") or "ffmpeg"
    run_dir = Path(a.run_dir)
    if a.run_dir == "latest":                       # the last run of s2m.pipeline
        base = Path(__file__).resolve().parent / "out"
        run_dir = base / (base / "latest.txt").read_text(encoding="utf-8").strip()
    ctx = Ctx(run_dir)
    out = run_dir / "videos"
    out.mkdir(exist_ok=True)
    nums = [int(s) for s in a.only.split(",") if s] or sorted(STEPS)
    meta = []
    for k in nums:
        t0 = time.time()
        p = render(ctx, k, out, a.seconds, a.fps)
        meta.append(dict(step=k, title=STEPS[k][0], section=STEPS[k][1], file=p.name))
        print(f"step {k:02d} {STEPS[k][0]}: {time.time() - t0:.0f} s -> {p}", flush=True)
    sj = out / "steps.json"
    allm = {m["step"]: m for m in json.loads(sj.read_text(encoding="utf-8"))} if sj.exists() else {}
    allm.update({m["step"]: m for m in meta})
    sj.write_text(json.dumps([allm[k] for k in sorted(allm)], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
