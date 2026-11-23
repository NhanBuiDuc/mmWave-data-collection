"""People detection, presence and tracking for the live view (pure numpy, testable offline).

Chain (what TI's people-tracking demo and the radar-presence literature use, adapted to 12 virtual
channels without calibrated TX phases):
  1. background: exponential moving average (EMA) of every (channel, range bin), time constant
     `background_s` (~1 s). EMA is a high-pass in slow time: a person who moves appears at once and
     the place they left fades within ~1 s (a block mean over 4 s left "ghosts" for 4 s). It starts
     (and restarts after the radar moved) from the MEAN of `learn_s` of data, without detections:
     an EMA seeded with one frame keeps whoever stood there as a ghost.
  2. detection: CA-CFAR along range (plus smallest-of CFAR for strong peaks, so a hand in front of
     the chest is not masked by it) on the motion energy |x - background|^2 of the last
     `motion_window_s`, plus a floor above the median, minus "ghosts" (bins whose current power
     fell below the background: someone left); local maxima -> direction from same-TX antenna
     pairs -> x, y, z points.
  3. clustering: points closer than `cluster_eps_m` belong to one body (DBSCAN with min_pts 1).
  4. tracking: constant-velocity Kalman filter in x, y per person; Mahalanobis gating, greedy
     nearest assignment, confirmation after `confirm_hits` hits in `confirm_window` updates
     (multipath through strong static reflectors flickers and rarely confirms); speed capped at
     `max_speed_mps`, a track without detections slows down (`coast_tau_s`) instead of drifting.
     State MOVING above `still_speed_mps`, else STATIC. The main person is the track with the
     most detections since birth.
  5. presence: a track without motion hits is kept while its range bin shows breathing
     (periodic micro-motion 0.1-0.6 Hz, as in mmCounter / static-presence work) -> STATIC;
     otherwise it is dropped after `miss_s` (or half its age, if younger: fresh ghosts go fast).
  6. movement level: RMS radial velocity of the body surface (mm/s) over the last second, from
     the phase of the person's range bins; still / slight / moderate / strong (`MOTION_LEVELS`).
  7. scene events: power change in the first bins (<= `near_range_m`) = something touches or
     covers the radar; motion in most bins at once = the radar itself moved -> re-learn the
     background instead of reporting ghosts everywhere.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools

import numpy as np

from radarpipe.dsp import angle
from radarpipe.dsp import slowtime as sig
from radarpipe import calibration
from radarpipe.dsp.detection import ca_cfar_1d
from radarpipe.dsp.filters import bandpass
from radarpipe.dsp.spectral import interpolate_peak

MOVING, STATIC, TENTATIVE = "moving", "static", "tentative"

# How much a person moves: upper limit (mm/s of body-surface speed) of each level. Measured on our
# recordings: sitting still and breathing 2-4 mm/s, isolated fidgets 10-60, typing 25-65; a body
# that walks (track speed > still_speed_mps) is "strong" whatever the phase says.
STILL, SLIGHT, MODERATE, STRONG = "still", "slight", "moderate", "strong"
MOTION_LEVELS = ((STILL, 6.0), (SLIGHT, 20.0), (MODERATE, 80.0), (STRONG, float("inf")))


@dataclass
class TrackingParams:
    background_s: float = 1.0          # EMA time constant of the moving-target background
    slow_background_s: float = 20.0    # EMA used for the near-radar check
    motion_window_s: float = 0.25
    range_min_m: float = 0.05          # bins 0-1 (the first 4-5 cm) hold the TX leakage; a body can be at 10 cm
    so_margin_db: float = 15.0         # smallest-of CFAR only this far above the floor (strong, masked peaks)
    edge_db: float = 10.0              # nearest surface = closest point within this of the cluster's peak
    range_max_m: float = 4.0
    cfar_guard: int = 2
    cfar_train: int = 6
    cfar_pfa: float = 1e-3
    floor_db: float = 8.0              # detections must also be this far above the median bin
    max_points: int = 32
    cluster_eps_m: float = 0.5
    accel_sigma: float = 2.0           # m/s^2, process noise of the constant-velocity model
    range_sigma_m: float = 0.06
    angle_sigma_deg: float = 25.0      # measured on the radar: azimuth of 1-2 points scatters +-15 deg,
                                       # range stays within 2 cm -> smooth cross-range much harder
    fov_deg: float = 75.0              # tracks stay inside the antenna's field of view (in front)
    gate_chi2: float = 13.8            # chi-square, 2 dof, 99.9 %
    confirm_hits: int = 5              # M of N updates (10 Hz): 0.5 s of steady evidence; multipath
    confirm_window: int = 8            # flickers through a strong static reflector are rarely that steady
    miss_s: float = 1.2                # a moving track without detections is dropped after this ...
    miss_age_fraction: float = 0.5     # ... or after half its age if younger (fresh ghosts go quickly)
    still_speed_mps: float = 0.25      # slower than this = standing / sitting still (state STATIC)
    max_speed_mps: float = 3.0         # people do not run in a room; caps velocity from noisy births
    coast_tau_s: float = 0.3           # a track without detections slows down instead of drifting away
    static_hold_s: float = 300.0       # a breathing (static) person is kept up to this long
    breath_min_score: float = 0.3      # breathing periodicity needed to keep a static track
    static_min_hits: int = 20          # ... and ~2 s of detections before: multipath of a breathing
                                       # person also "breathes" but only flickers
    micro_window_s: float = 12.0
    near_range_m: float = 0.10         # bins 0-2 with 4.4 and with 4.5 cm bins (0.09 fell between their bins 2)
    near_db: float = 6.0
    scene_change_fraction: float = 0.6
    scene_change_spread_m: float = 1.0
    learn_s: float = 1.0               # background learning (start / after the radar moved): no detections
    ghost_db: float = 3.0              # current power this far below the background = someone left
    box_min_m: tuple[float, float, float] = (0.45, 0.35, 0.6)
    motion_level_s: float = 1.0        # window of the movement-level measurement
    motion_smooth: float = 0.4         # EMA weight of a new movement value (10 Hz updates -> ~0.25 s)


@dataclass
class Detection:
    xyz: np.ndarray
    range_m: float
    azimuth_deg: float
    elevation_deg: float
    power_db: float
    bin: int
    peak: bool = True                  # a local maximum of the range profile (not a window skirt)


@dataclass
class Cluster:
    centre: np.ndarray
    size: np.ndarray
    power_db: float
    bin: int                           # range bin of the strongest point
    nearest_m: float = 0.0             # range of the closest strong point (the surface facing the radar)


@dataclass
class Track:
    id: int
    x: np.ndarray                      # [px, py, vx, vy]
    P: np.ndarray
    z: float
    size: np.ndarray
    bin: int
    created: float
    last_hit: float
    hits: deque = field(default_factory=deque)       # the tracker passes deque(maxlen=confirm_window)
    n_hits: int = 1                    # detections since birth: evidence for choosing the main person
    confirmed: bool = False
    state: str = TENTATIVE
    breath_score: float = 0.0
    breath_checked: float = -1e9
    nearest_m: float = 0.0             # smoothed range of the nearest surface of the body
    motion_mm_s: float = 0.0           # smoothed body-surface speed (see surface_speed_mm_s)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x[0], self.x[1], self.z])

    @property
    def speed(self) -> float:
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def range_m(self) -> float:
        return float(np.linalg.norm(self.position))


# ------------------------------------------------------------------ background and detection
class Background:
    """EMA clutter maps over [channel, bin]; `update` takes frames in time order."""

    def __init__(self, fs: float, fast_s: float, slow_s: float):
        self.a_fast, self.a_slow = 1 - np.exp(-1 / (fs * fast_s)), 1 - np.exp(-1 / (fs * slow_s))
        self.fast = self.slow = None

    def update(self, frames: np.ndarray) -> None:
        """Same result as one EMA step per frame, in closed form for the whole block:
        m_n = (1 - a)^n m_0 + a * sum_i (1 - a)^(n - 1 - i) x_i."""
        if self.fast is None:
            first, frames = frames[0], frames[1:]
            self.fast, self.slow = first.astype(np.complex64), (np.abs(first) ** 2).astype(np.float32)
        n = len(frames)
        if not n:
            return
        age = np.arange(n - 1, -1, -1)
        for name, a, x in (("fast", self.a_fast, frames), ("slow", self.a_slow, frames.real ** 2 + frames.imag ** 2)):
            weights = (a * (1 - a) ** age).astype(np.float32)
            old = getattr(self, name)
            setattr(self, name, ((1 - a) ** n * old + np.tensordot(weights, x, axes=1)).astype(old.dtype))

    def reset(self, frames: np.ndarray) -> None:
        self.fast = frames.mean(axis=0).astype(np.complex64)
        self.slow = (np.abs(frames) ** 2).mean(axis=0).astype(np.float32)


def detect(window: np.ndarray, background: np.ndarray, range_axis: np.ndarray, cfg, p: TrackingParams):
    """window [frame, ch, bin] complex, background [ch, bin] -> (detections, motion power dB per bin)."""
    moving = window - background
    power = (moving.real ** 2 + moving.imag ** 2).mean(axis=(0, 1))      # = slowtime.moving_power, one subtraction
    db = 10 * np.log10(power + 1e-12)
    gate = (range_axis >= p.range_min_m) & (range_axis <= p.range_max_m)
    floor = np.median(db[gate]) + p.floor_db
    # ghost rejection: where someone LEFT, the EMA background still holds their echo, so
    # |x - background| is large although the bin is now empty; its current power is then clearly
    # below the background's. Where someone is (arrived or moving), it is not.
    now_power = (np.abs(window) ** 2).mean(axis=(0, 1))
    here = now_power >= (np.abs(background) ** 2).mean(axis=0) * 10 ** (-p.ghost_db / 10)
    # cell-averaging CFAR for everything; smallest-of CFAR only for strong peaks: it un-masks a
    # hand in front of the chest, but on weak cells it also lets multipath flicker through
    ca = ca_cfar_1d(power, p.cfar_guard, p.cfar_train, p.cfar_pfa)
    so = ca_cfar_1d(power, p.cfar_guard, p.cfar_train, p.cfar_pfa, smallest_of=True) & (db > floor + p.so_margin_db)
    mask = gate & here & (ca | so) & (db > floor)
    local_max = np.r_[False, (power[1:-1] >= power[:-2]) & (power[1:-1] >= power[2:]), False]
    # keep local maxima plus their direct neighbours: an extended body spans a few bins
    keep = mask & (local_max | np.r_[local_max[1:], False] | np.r_[False, local_max[:-1]])
    bins = np.flatnonzero(keep)
    bins = bins[np.argsort(power[bins])[::-1][: p.max_points]]
    out = []
    res, bias = float(range_axis[1] - range_axis[0]), calibration.active().range_bias_m
    for b in bins:
        az, el, _ = angle.array_direction(sig.principal_vector(moving[:, :, b]), cfg.tx_order, cfg.rx_channels)
        # a bin is 4.4-4.5 cm wide (cfg): the parabola through the peak and its neighbours gives ~1 cm
        r = max((interpolate_peak(db, b) if local_max[b] else float(b)) * res - bias, 0.0)
        out.append(Detection(angle.to_xyz(np.array([r]), np.array([az]), np.array([el]))[0], r, az, el,
                             float(db[b]), int(b), bool(local_max[b])))
    return out, db, float(floor)


def cluster(detections: list[Detection], eps_m: float, box_min_m, edge_db: float = 10.0) -> list[Cluster]:
    """DBSCAN with min_pts = 1 = connected components of the eps-neighbourhood graph. Each
    cluster also reports `nearest_m`: a body spans several range bins (a hand at 15 cm, the
    chest at 40 cm), so its power centroid is not "how close the person is"; the closest point
    within `edge_db` of the cluster's strongest one is. Only range-profile peaks count: the bins
    beside a peak are the FFT window's skirt, not a nearer surface."""
    n = len(detections)
    if not n:
        return []
    xyz = np.array([d.xyz for d in detections])
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    near = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) <= eps_m
    for i, j in zip(*np.nonzero(np.triu(near, 1))):
        parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for members in groups.values():
        pw = np.array([detections[i].power_db for i in members])
        w = 10 ** ((pw - pw.max()) / 10)
        pts = xyz[members]
        strongest = detections[members[int(np.argmax(pw))]]
        strong = [detections[i].range_m for i, v in zip(members, pw)
                  if v >= pw.max() - edge_db and detections[i].peak] or [strongest.range_m]
        out.append(Cluster(centre=(pts * w[:, None]).sum(axis=0) / w.sum(),
                           size=np.maximum(np.ptp(pts, axis=0) + 0.2, box_min_m), power_db=float(pw.max()),
                           bin=strongest.bin, nearest_m=float(min(strong))))
    return sorted(out, key=lambda c: -c.power_db)


# ------------------------------------------------------------------ Kalman tracker
class Tracker:
    """Multi-person constant-velocity Kalman tracker in the horizontal plane (x, y); z smoothed."""

    def __init__(self, params: TrackingParams | None = None):
        self.p = params or TrackingParams()
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)
        self._t: float | None = None

    def _meas_cov(self, centre: np.ndarray) -> np.ndarray:
        """Range / angle noise turned into x, y covariance (radial and cross-range axes)."""
        r = max(float(np.hypot(centre[0], centre[1])), 0.1)
        u = np.array([centre[0], centre[1]]) / r
        v = np.array([-u[1], u[0]])
        cross = r * np.radians(self.p.angle_sigma_deg)
        return np.outer(u, u) * self.p.range_sigma_m ** 2 + np.outer(v, v) * cross ** 2

    def _keep_in_view(self, t: Track) -> None:
        """A filter overshoot must not put a person beside or behind the radar: project the
        position back onto the field-of-view edge at the same range and stop the motion."""
        fov = np.radians(self.p.fov_deg)
        r = float(np.hypot(t.x[0], t.x[1]))
        if r > 0 and t.x[1] < r * np.cos(fov):
            t.x[0], t.x[1] = np.sign(t.x[0]) * r * np.sin(fov), r * np.cos(fov)
            t.x[2:] = 0.0

    def _predict(self, dt: float) -> None:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.p.accel_sigma ** 2
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        for t in self.tracks:
            t.x = F @ t.x
            t.P = F @ t.P @ F.T + G @ G.T * q

    def step(self, clusters: list[Cluster], now: float, breath_score=None) -> list[Track]:
        """One update. `breath_score(bin) -> float` checks micro-motion for tracks without hits."""
        dt = 0.1 if self._t is None else max(1e-3, now - self._t)
        self._t = now
        self._predict(dt)
        H = np.eye(2, 4)
        # gated greedy assignment: best (smallest Mahalanobis) pairs first
        pairs = []
        for ti, t in enumerate(self.tracks):
            for ci, c in enumerate(clusters):
                S = H @ t.P @ H.T + self._meas_cov(c.centre)
                d = c.centre[:2] - t.x[:2]
                m2 = float(d @ np.linalg.solve(S, d))
                if m2 <= self.p.gate_chi2:
                    pairs.append((m2, ti, ci))
        used_t, used_c = set(), set()
        for m2, ti, ci in sorted(pairs):
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            t, c = self.tracks[ti], clusters[ci]
            R = self._meas_cov(c.centre)
            S = H @ t.P @ H.T + R
            K = t.P @ H.T @ np.linalg.inv(S)
            t.x = t.x + K @ (c.centre[:2] - H @ t.x)
            t.P = (np.eye(4) - K @ H) @ t.P
            t.z += 0.3 * (c.centre[2] - t.z)
            t.size = 0.7 * t.size + 0.3 * c.size
            speed = np.hypot(*t.x[2:])
            if speed > self.p.max_speed_mps:
                t.x[2:] *= self.p.max_speed_mps / speed
            self._keep_in_view(t)
            t.bin, t.last_hit = c.bin, now
            t.nearest_m += 0.5 * (c.nearest_m - t.nearest_m)
            t.n_hits += 1
            t.hits.append(True)
            if t.confirmed or sum(t.hits) >= self.p.confirm_hits:
                t.state = MOVING if t.speed > self.p.still_speed_mps else STATIC
            else:
                t.state = TENTATIVE
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.hits.append(False)
                t.x[2:] *= np.exp(-dt / self.p.coast_tau_s)
        for ci, c in enumerate(clusters):              # births
            if ci not in used_c:
                P = np.diag([*np.diag(self._meas_cov(c.centre)), 1.0, 1.0])
                self.tracks.append(Track(next(self._ids), np.r_[c.centre[:2], 0.0, 0.0], P, float(c.centre[2]),
                                         c.size.copy(), c.bin, now, now, deque([True], maxlen=self.p.confirm_window),
                                         nearest_m=c.nearest_m))
        for t in self.tracks:
            if not t.confirmed and sum(t.hits) >= self.p.confirm_hits:
                t.confirmed = True
        self.tracks = [t for t in self.tracks if self._keep(t, now, breath_score)]
        return self.tracks

    def _keep(self, t: Track, now: float, breath_score) -> bool:
        idle = now - t.last_hit
        if idle <= min(self.p.miss_s, max(0.3, self.p.miss_age_fraction * (t.last_hit - t.created))):
            return True
        if not t.confirmed or t.n_hits < self.p.static_min_hits:
            return False
        if breath_score is not None and now - t.breath_checked >= 1.0:
            t.breath_score, t.breath_checked = breath_score(t.bin), now
        if t.breath_score >= self.p.breath_min_score and idle <= self.p.static_hold_s:
            t.state = STATIC
            return True
        return False

    def reset(self) -> None:
        self.tracks = []
        self._t = None

    def people(self) -> list[Track]:
        """Confirmed tracks, most evidence (detections since birth) first: the person who has been
        there all along stays the main one when a short-lived reflection appears."""
        return sorted((t for t in self.tracks if t.confirmed), key=lambda t: -t.n_hits)


# ------------------------------------------------------------------ how much is the person moving
def surface_bins(b: int, n_bins: int, spread: int = 2) -> tuple[int, int]:
    """Range bins [lo, hi) the surface speed of a body at bin `b` is measured on."""
    return max(1, b - spread), min(n_bins - 1, b + spread + 1)


def surface_speed_mm_s(window: np.ndarray, b: int, fs: float, wavelength_m: float, spread: int = 2,
                       bins: tuple[int, int] | None = None) -> float:
    """RMS radial velocity (mm/s) of the body surface around range bin `b` over window
    [frame, ch, bin] (about 1 s): v = d(phase)/dt * lambda / (4 pi), per bin after eigen-combining
    and DC (circle-fit) removal, averaged over b +- `spread` bins weighted by their moving power.
    With `bins`, `window` already holds only the bins surface_bins(b) (no full-width copy).

    A physical quantity, independent of distance and reflectivity (unlike motion power in dB).
    Above lambda / 4 per frame (0.25 m/s at 200 fps) the phase aliases; whole-body motion that
    fast is covered by the track speed instead (`motion_speed`)."""
    lo, hi = surface_bins(b, window.shape[-1], spread) if bins is None else bins
    window = window[:, :, lo:hi] if bins is None else window
    lo, hi = 0, window.shape[-1]
    moving = window - window.mean(axis=0)                                         # [frame, ch, bins]
    power = (moving.real ** 2 + moving.imag ** 2).mean(axis=(0, 1))
    if not np.any(power > 0):
        return 0.0
    # principal vectors of all bins in one batched eigen-decomposition (as slowtime.principal_vector)
    cov = np.einsum("fcb,fdb->bcd", moving.conj(), moving)
    weights = np.linalg.eigh(cov)[1][:, :, -1].conj()                             # [bins, ch]
    z = np.einsum("fcb,bc->fb", window, weights.conj())                           # combined signal per bin
    speeds = np.empty(hi - lo)
    for k in range(hi - lo):
        centre, _ = sig.circle_fit(z[:, k])
        v = np.diff(np.unwrap(np.angle(z[:, k] - centre))) * wavelength_m / (4 * np.pi) * fs * 1e3
        speeds[k] = np.sqrt(np.mean(v ** 2))
    return float(np.dot(power, speeds) / power.sum())


def motion_speed(surface_mm_s: float, track_speed_mps: float, still_speed_mps: float) -> float:
    """One number for "how much is this person moving" (mm/s): the body-surface speed, or the
    track's own speed when the whole body travels."""
    return max(surface_mm_s, 1e3 * track_speed_mps if track_speed_mps > still_speed_mps else 0.0)


def motion_level(mm_s: float) -> str:
    return next(name for name, limit in MOTION_LEVELS if mm_s < limit)


# ------------------------------------------------------------------ scene events
def near_radar(frames: np.ndarray, slow_power: np.ndarray, range_axis: np.ndarray, p: TrackingParams) -> float:
    """Power change (dB) of the first bins against their slow average: a hand on / over the radar."""
    near = range_axis <= p.near_range_m
    now = (np.abs(frames[:, :, near]) ** 2).mean()
    return float(10 * np.log10((now + 1e-12) / (slow_power[:, near].mean() + 1e-12)))


def scene_changed(motion_db: np.ndarray, slow_power: np.ndarray, range_axis: np.ndarray, p: TrackingParams) -> bool:
    """The radar itself moved (bumped, turned): most STRONG static reflectors (walls, furniture:
    long-term power 10 dB above the median bin) suddenly change as much as their own power. A
    person only disturbs the few bins they occupy (< ~0.5 m of range), so the changed reflectors
    must also spread over `scene_change_spread_m`."""
    gate = (range_axis >= p.range_min_m) & (range_axis <= p.range_max_m)
    static_db = 10 * np.log10(slow_power.mean(axis=0) + 1e-12)
    strong = gate & (static_db > np.median(static_db[gate]) + 10)
    if strong.sum() < 4:
        return False
    changed = strong & (motion_db > static_db - 6)
    if not changed.any():
        return False
    spread = float(np.ptp(range_axis[changed]))                 # a person spans ~0.5 m, a room several m
    return bool(changed.sum() / strong.sum() >= p.scene_change_fraction and spread >= p.scene_change_spread_m)


def breathing_score(window: np.ndarray, b: int, fs: float, wavelength_m: float, min_snr_db: float = 10.0,
                    power: np.ndarray | None = None) -> float:
    """Periodicity (autocorrelation peak) of the 0.1-0.6 Hz displacement of bin `b` of window
    [frame, ch, bin]: a static person breathes; a chair or a wall does not. The bin must hold a
    real reflector (power `min_snr_db` above the median bin): the phase of pure noise wanders.
    `power` [bin] is the window's mean power per bin when the caller already has it."""
    if len(window) < fs * 6:
        return 0.0
    if power is None:
        power = (window.real ** 2 + window.imag ** 2).mean(axis=(0, 1))
    if 10 * np.log10(power[b] / (np.median(power) + 1e-12)) < min_snr_db:
        return 0.0
    disp = sig.site_signal(window[:, :, b], wavelength_m)[3]
    band = bandpass(disp, fs, (0.1, 0.6), order=2)
    if np.std(band) < 0.02:                            # < 20 um: no body micro-motion at this bin
        return 0.0
    return sig.periodicity(band, fs, (0.1, 0.6))[0]
