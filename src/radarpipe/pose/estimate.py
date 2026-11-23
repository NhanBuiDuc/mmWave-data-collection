"""Where the radar points, from what it sees. The IWR6843AOPEVM has no orientation sensor, so the pose comes
from the fixed reflectors around it (walls, furniture, a corner reflector):

1. `find_reflectors`: the strongest peaks of the power along range over the last WINDOW_S (all 12 virtual
   antennas, all frames), each with its direction from the principal vector of its bin
   (dsp/angle.array_direction) -> range, azimuth, elevation, x / y / z in the radar's axes.
2. `Tracker`: 'Set reference' keeps the reflectors of that moment as a map, and the radar's axes at that
   moment become the room's axes. Afterwards every reflector of the map is looked for where the last pose
   puts it; the rotation that turns the directions seen now into those of the map is the radar's
   orientation (Wahba's problem, one SVD), taking the radar to turn about itself. How far it moved comes
   separately from the 3-D points (`kabsch`), is only shown, and is rough.
3. `find_people`: what moves over the last MOTION_S (a breathing person) is a person, what does not is an object;
   people are kept out of the map.

Why the orientation does not use the position: with the radar at 0.8-2.5 m from 3-8 reflectors, moving it a
little looks almost like turning it. Estimating both together from 1.5 deg / 0.5 cm noisy reflectors (400 made
cases each, 2026-10-14) gave a median orientation error of 5.3 / 3.6 / 2.6 deg for 3 / 5 / 8 reflectors, the
turning-about-itself model 3.0 / 2.0 / 1.7 deg, as long as the radar moves no more than ~3 cm (at 10 cm both
are about 3-4 deg). The position from the points was off by a median 4-8 cm.

What this can know and what it cannot:
* only relative to the moment of 'Set reference' (the board knows neither gravity nor north);
* one reflector gives turning left / right and up / down but not the roll about the line to it: roll needs
  two reflectors in different directions; until then the last roll is kept;
* the position needs three reflectors not in one line and is rough (see above); moving the radar more than
  ~10 cm shifts the directions of near reflectors (parallax) and bends the orientation;
* the field of view is about +-60 deg; reflectors that come into view while the pose is good join the map,
  so the radar can turn further than one field of view (with errors that add up);
* left / right and up / down are those of dsp/angle.py (left / right tentative, up / down not calibrated);
  `mirror` turns either over.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from radarpipe import calibration
from radarpipe.dsp import angle
from radarpipe.dsp.spectral import interpolate_peak, range_fft
from radarpipe.io.recording import decode_complex_2lane

WINDOW_S, UPDATE_S = 0.25, 0.1           # frames that make one detection; how often the pose is worked out
RANGE_M = (0.30, 3.0)                    # where reflectors are looked for (nearer: the hand, the stand, TX-RX leakage)
MAX_FOUND = 8                            # reflectors per detection, strongest first
PEAK_DB = 10.0                           # a peak of the range profile counts this far above the profile's median
MIN_COHERENCE = 0.75                     # one plane wave fits the bin's 12 antennas this well (1 = one clean reflector)
EDGE_DEG = 75.0                          # directions beyond this (azimuth or elevation) are the estimate running into
#                                          its +-90 deg limit, not a reflector there
RANGE_GATE_M, ANGLE_GATE_DEG = 0.10, 30.0     # how far from where the last pose puts it a map reflector may be found
RANGE_UNIT_M, ANGLE_UNIT_DEG = 0.03, 8.0      # matching cost (range miss / unit)^2 + (angle miss / unit)^2
OUTLIER_DEG = 8.0                        # a pair that misses the common rotation by more is left out
ROLL_SPREAD_DEG = 10.0                   # two reflectors at least this far apart in direction fix the roll
PLANE_M = 0.05                           # three or more reflectors spread at least this much off one line fix the position
PRIOR = 0.02                             # weight of the last orientation: what the reflectors leave open stays as it was
POSITION_GAIN = 0.3                      # share of each new (rough) position measurement taken
GOOD_RMS_DEG = 4.0                       # the pose is good: reflectors that come into view may join the map
MAP_MAX, NEW_APART_M, NEW_WEIGHT, SETTLED = 24, 0.15, 0.5, 5   # map size; a newcomer's distance to the others,
#                                                                its weight until it was found SETTLED times
LOST_S = 2.0                             # no map reflector found for this long: lost
SEARCH_MAX = 40                          # candidate pairs (by range alone) tried after a fast turn
# People and objects. A sitting person breathes: the chest moves millimetres, the phase at 4.8 mm wavelength turns by
# radians; a table or a wall does not move. Measured 2026-10-14 on three recordings (person at 0.47-0.52 m, 15 windows
# of 2 s): the person's moving power was 20.6-32.3 dB over the noise floor and -0.1 to -6.2 dB of the bin's power;
# fixed objects at 2.08-2.43 m -6.9 to +10.1 dB and -18.4 to -46.2 dB. Echoes of the person (at twice its range,
# 0.89-0.98 m, and at 2.11-2.20 m) came from its direction, 7-19 dB over the floor and at least 8 dB under the person.
MOTION_S = 2.0                           # frames whose slow-time variation tells a person from an object
PERSON_DB, SHARE_DB = 15.0, -10.0        # a person: moving power this far over the floor and this share of the bin
PERSON_SPAN_M = 0.25                     # moving peaks this near a stronger one are the same body
PERSON_COHERENCE = 0.6                   # a body is several reflectors, its plane-wave fit is looser
GHOST_DEG, GHOST_DB = 20.0, 8.0          # farther, this near in direction and this much weaker: an echo of a person
MAX_PEOPLE = 3


def responses(frames: list, config) -> np.ndarray:
    """Raw frames -> [frame, tx * rx, range bin] antenna responses: the loops of a frame averaged (before the range
    FFT, which is the same as after it), tx-major in config.tx_order and rx in config.rx_channels as dsp/angle wants."""
    cfg, n = config, len(frames)
    raw = np.frombuffer(b"".join(f.data for f in frames), dtype="<i2")
    adc = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(n, cfg.num_loops, cfg.chirps_per_loop, cfg.num_rx,
                                                                   cfg.num_samples)
    spectrum = range_fft(adc.mean(1), cfg.num_range_bins)
    return spectrum.reshape(n, cfg.chirps_per_loop * cfg.num_rx, -1).astype(np.complex64)


def sidelobe_db(bins_apart: float) -> float:
    """At least how much weaker than a peak something this many bins from it must be to be taken for the peak's own
    range sidelobe: the Hann window's first sidelobe is 31.5 dB down at 2.5 bins and they fall 18 dB per octave;
    6 dB of margin."""
    return 25.0 + 60.0 * float(np.log10(max(bins_apart, 2.5) / 2.5))


@dataclass
class Reflector:
    """One reflector of one detection, in the radar's axes (x right, y along the beam, z up: dsp/angle.to_xyz)."""
    range_m: float
    az_deg: float
    el_deg: float
    coherence: float
    peak_db: float                       # power over the median of the range profile

    @property
    def xyz(self) -> np.ndarray:
        return angle.to_xyz(np.array([self.range_m]), np.array([self.az_deg]), np.array([self.el_deg]))[0]


def find_reflectors(window: np.ndarray, config, first_bin: int, mirror: tuple[bool, bool] = (False, False),
                    max_found: int = MAX_FOUND) -> list[Reflector]:
    """`window`: [frame, tx * rx, bin] responses of the bins first_bin, first_bin + 1, ... (`responses`).
    Peaks of the mean power PEAK_DB over its median, strongest first, without the range sidelobes of stronger ones,
    kept when one plane wave explains the bin's antennas (MIN_COHERENCE) and the direction is inside +-EDGE_DEG;
    `mirror` = (left / right, up / down) turned over."""
    power = (window.real ** 2 + window.imag ** 2).mean((0, 1))
    floor = float(np.median(power)) + 1e-30
    strong = sorted((i for i in range(1, len(power) - 1) if power[i] >= power[i - 1] and power[i] >= power[i + 1]
                     and power[i] >= floor * 10 ** (PEAK_DB / 10)), key=lambda k: -power[k])
    peaks = [i for n, i in enumerate(strong)
             if not any(10 * np.log10(power[k] / power[i]) >= sidelobe_db(abs(i - k)) for k in strong[:n])]
    log, bias = np.log(power + 1e-30), calibration.active().range_bias_m
    found = []
    for i in peaks[:3 * max_found]:
        x = window[:, :, i]
        weights = np.linalg.eigh(x.conj().T @ x)[1][:, -1].conj()          # the bin's response to its strongest reflector
        az, el, coherence = angle.array_direction(weights, config.tx_order, config.rx_channels)
        if coherence < MIN_COHERENCE or abs(az) > EDGE_DEG or abs(el) > EDGE_DEG:
            continue
        found.append(Reflector((first_bin + interpolate_peak(log, i)) * config.range_resolution_m - bias,
                               -az if mirror[0] else az, -el if mirror[1] else el, coherence,
                               float(10 * np.log10(power[i] / floor))))
        if len(found) == max_found:
            break
    return found


@dataclass
class Person:
    """Something that moves (a breathing or moving person) over the last MOTION_S, in the radar's axes."""
    range_m: float
    az_deg: float
    el_deg: float
    coherence: float
    moving_db: float                     # moving power over the noise floor (the median over all bins)
    share_db: float                      # moving power over the bin's whole power

    @property
    def xyz(self) -> np.ndarray:
        return angle.to_xyz(np.array([self.range_m]), np.array([self.az_deg]), np.array([self.el_deg]))[0]


def _apart_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def find_people(window: np.ndarray, config, first_bin: int, mirror: tuple[bool, bool] = (False, False),
                still: list[Reflector] = ()) -> tuple[list[Person], bool]:
    """People in `window` ([frame, tx * rx, bin] over MOTION_S, `responses`): peaks of the moving power (the mean
    taken off) PERSON_DB over the median of the bins and SHARE_DB of their bin, strongest first, one per
    PERSON_SPAN_M, without the echoes of a stronger one (GHOST_DEG, GHOST_DB); direction from the moving part.

    `still`: the static reflectors of the same moment (find_reflectors). When most of them move as much as a person
    does, it is the radar that moves (turned, in a hand): nobody is reported and the second value is True."""
    moving = window - window.mean(0)
    move = (moving.real ** 2 + moving.imag ** 2).mean((0, 1))
    total = (window.real ** 2 + window.imag ** 2).mean((0, 1)) + 1e-30
    over, share = 10 * np.log10(move / (float(np.median(move)) + 1e-30) + 1e-30), 10 * np.log10(move / total + 1e-30)
    res, bias = config.range_resolution_m, calibration.active().range_bias_m
    at = [int(round((f.range_m + bias) / res)) - first_bin for f in still]
    shares = [share[b] for b in at if 0 <= b < len(share)]
    if len(shares) >= 2 and float(np.median(shares)) >= SHARE_DB:
        return [], True
    log = np.log(move + 1e-30)
    peaks = sorted((i for i in range(1, len(move) - 1) if move[i] >= move[i - 1] and move[i] >= move[i + 1]
                    and over[i] >= PERSON_DB and share[i] >= SHARE_DB), key=lambda k: -move[k])
    people: list[Person] = []
    for i in peaks:
        r = (first_bin + interpolate_peak(log, i)) * res - bias
        if any(abs(r - p.range_m) <= PERSON_SPAN_M for p in people):           # the same body
            continue
        x = moving[:, :, i]
        weights = np.linalg.eigh(x.conj().T @ x)[1][:, -1].conj()           # dsp/slowtime.principal_vector
        az, el, coherence = angle.array_direction(weights, config.tx_order, config.rx_channels)
        if coherence < PERSON_COHERENCE or abs(az) > EDGE_DEG or abs(el) > EDGE_DEG:
            continue
        person = Person(r, -az if mirror[0] else az, -el if mirror[1] else el, coherence, float(over[i]), float(share[i]))
        if any(r > p.range_m and _apart_deg(person.xyz, p.xyz) <= GHOST_DEG and person.moving_db <= p.moving_db - GHOST_DB
               for p in people):                                                 # an echo of a stronger person
            continue
        people.append(person)
        if len(people) == MAX_PEOPLE:
            break
    return people, False


def beside(person: Person, reflector: Reflector) -> bool:
    """The reflector is part of the person's body (its still part)."""
    return abs(reflector.range_m - person.range_m) <= PERSON_SPAN_M and _apart_deg(reflector.xyz, person.xyz) <= 25.0


# ------------------------------------------------------------------ rotations
def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def wahba(room: np.ndarray, radar: np.ndarray, weights: np.ndarray, prior: np.ndarray | None = None,
          prior_weight: float = 0.0) -> np.ndarray:
    """The rotation R (radar axes -> room axes) that best turns the unit vectors `radar` [n, 3] into `room`:
    maximises sum w_i room_i . R radar_i + prior_weight * trace(prior^T R) with one SVD (Markley 1988).
    The prior settles what the vectors leave open (one vector: the turn about itself)."""
    b = np.einsum("i,ij,ik->jk", weights, room, radar)
    if prior is not None:
        b = b + prior_weight * prior
    u, _, vt = np.linalg.svd(b)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def kabsch(room: np.ndarray, radar: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) that best put the points `radar` [n, 3] onto `room`: minimise sum w_i |room_i - (R radar_i + t)|^2."""
    w = weights / weights.sum()
    centre_room, centre_radar = w @ room, w @ radar
    r = wahba(room - centre_room, radar - centre_radar, w)
    return r, centre_room - r @ centre_radar


def angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """(turn, tilt, roll) in degrees of R = Rz(turn) Rx(tilt) Ry(roll), radar axes x right, y beam, z up:
    turn + = beam to the left (anticlockwise seen from above), tilt + = beam up,
    roll + = top of the board to the right (seen from behind the radar)."""
    r = rotation
    return (float(np.degrees(np.arctan2(-r[0, 1], r[1, 1]))), float(np.degrees(np.arcsin(np.clip(r[2, 1], -1, 1)))),
            float(np.degrees(np.arctan2(-r[2, 0], r[2, 2]))))


def rotation(turn_deg: float, tilt_deg: float, roll_deg: float) -> np.ndarray:
    """Inverse of `angles`."""
    a, b, c = np.radians([turn_deg, tilt_deg, roll_deg])
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    ry = np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
    return rz @ rx @ ry


def _greedy(cost: np.ndarray) -> list[tuple[int, int]]:
    """Pairs (row, column) of finite cost, cheapest first, each row and column used once."""
    pairs, rows, cols = [], set(), set()
    for k in np.argsort(cost, axis=None):
        i, j = divmod(int(k), cost.shape[1])
        if not np.isfinite(cost[i, j]):
            break
        if i not in rows and j not in cols:
            pairs.append((i, j))
            rows.add(i)
            cols.add(j)
    return pairs


# ------------------------------------------------------------------ the map and the pose
@dataclass
class Landmark:
    """A reflector of the map, in room axes (m)."""
    xyz: np.ndarray
    weight: float                        # coherence when it was taken
    reference: bool                      # taken at 'Set reference' (else: joined while the radar turned)
    seen: int = 1
    last_s: float = 0.0


class Tracker:
    """The map of reflectors and the radar's pose in it: `rotation` (columns = the radar's x, y, z in room axes;
    the radar taken to turn about itself) and `position` (m, rough, only shown: it is used for nothing else).
    `reset` at 'Set reference', `update` with every detection after it."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.rotation, self.position = np.eye(3), np.zeros(3)
        self.landmarks: list[Landmark] = []
        self.matched: list[tuple[int, int]] = []          # (landmark, reflector of the last detection)
        self.misfit_deg = np.zeros(0)                     # per pair: angle between the map's and the turned direction
        self.state, self.why = "no reference", "press 'Set reference' with the radar still and fixed objects in view"
        self.roll_known = self.position_known = self.searched = False
        self.reference_s = self.seen_s = 0.0

    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.misfit_deg ** 2))) if self.misfit_deg.size else float("nan")

    def reset(self, found: list[Reflector], now_s: float) -> None:
        """'Set reference': the radar's axes now are the room's axes, the reflectors seen now are the map."""
        self.clear()
        if not found:
            self.why = (f"no reflector found: nothing fixed in view at the distances looked at, or all of it weaker than "
                        f"{PEAK_DB:g} dB over the rest")
            return
        self.landmarks = [Landmark(f.xyz, f.coherence, True, 1, now_s) for f in found]
        self.matched, self.misfit_deg = [(k, k) for k in range(len(found))], np.zeros(len(found))
        self.reference_s = now_s
        points = np.array([lm.xyz for lm in self.landmarks])
        self.roll_known, self.position_known = self._spread_ok(points), self._plane_ok(points)
        self._judge(now_s)

    def update(self, found: list[Reflector], now_s: float) -> None:
        if not self.landmarks:
            return
        pairs, self.searched = self._match(found), False
        if len(pairs) < 2:
            again = self._search(found)
            if len(again) > len(pairs):
                pairs, self.searched = again, True
        if pairs:
            self._solve(found, pairs, 0.0 if self.searched else PRIOR)     # after a search the last orientation is wrong
            for i, _ in self.matched:
                self.landmarks[i].seen += 1
                self.landmarks[i].last_s = now_s
            if len(self.matched) >= 3 and self.rms() <= GOOD_RMS_DEG:
                self._grow(found, now_s)
        else:
            self.matched, self.misfit_deg = [], np.zeros(0)
        self._judge(now_s)

    # -------------------------------------------------------------- steps
    def _weight(self, i: int) -> float:
        lm = self.landmarks[i]
        return lm.weight * (1.0 if lm.reference or lm.seen >= SETTLED else NEW_WEIGHT)

    def _expected(self) -> np.ndarray:
        """Where each map reflector should be now, in the radar's axes (rows R^T P: turned about itself)."""
        return np.array([lm.xyz for lm in self.landmarks]) @ self.rotation

    def _match(self, found: list[Reflector]) -> list[tuple[int, int]]:
        if not found:
            return []
        expected, now = self._expected(), np.array([f.xyz for f in found])
        miss_m = np.abs(np.linalg.norm(expected, axis=1)[:, None] - np.linalg.norm(now, axis=1)[None, :])
        miss_deg = np.degrees(np.arccos(np.clip(unit(expected) @ unit(now).T, -1, 1)))
        cost = (miss_m / RANGE_UNIT_M) ** 2 + (miss_deg / ANGLE_UNIT_DEG) ** 2
        cost[(miss_m > RANGE_GATE_M) | (miss_deg > ANGLE_GATE_DEG)] = np.inf
        return _greedy(cost)

    def _search(self, found: list[Reflector]) -> list[tuple[int, int]]:
        """The reflectors were lost (a fast turn): pair map and detection by range alone (turning about the radar
        keeps every range) and keep the rotation that most pairs agree with; every two pairs propose one."""
        if len(found) < 2:
            return []
        room = np.array([lm.xyz for lm in self.landmarks])
        now = np.array([f.xyz for f in found])
        miss_m = np.abs(np.linalg.norm(room, axis=1)[:, None] - np.linalg.norm(now, axis=1)[None, :])
        candidates = sorted(zip(*np.nonzero(miss_m <= RANGE_GATE_M)), key=lambda p: miss_m[p])[:SEARCH_MAX]
        d_room, d_now = unit(room), unit(now)
        best: list[tuple[int, int]] = []
        for a, (i1, j1) in enumerate(candidates):
            for i2, j2 in candidates[a + 1:]:
                if i1 == i2 or j1 == j2:
                    continue
                apart_room = np.degrees(np.arccos(np.clip(d_room[i1] @ d_room[i2], -1, 1)))
                apart_now = np.degrees(np.arccos(np.clip(d_now[j1] @ d_now[j2], -1, 1)))
                if apart_room < ROLL_SPREAD_DEG or abs(apart_room - apart_now) > OUTLIER_DEG:   # a turn keeps angles
                    continue
                rot = wahba(d_room[[i1, i2]], d_now[[j1, j2]], np.ones(2))
                miss = np.degrees(np.arccos(np.clip(np.sum(d_room[[i for i, _ in candidates]] *
                                                           (d_now[[j for _, j in candidates]] @ rot.T), 1), -1, 1)))
                cost = np.full(miss_m.shape, np.inf)
                for (i, j), m in zip(candidates, miss):
                    if m <= OUTLIER_DEG:
                        cost[i, j] = m
                agree = _greedy(cost)
                if len(agree) > len(best):
                    best = agree
        return best if len(best) >= 3 else []

    def _fit(self, found, pairs, prior):
        i, j = (np.array(k) for k in zip(*pairs))
        w = np.array([self._weight(k) for k in i]) * np.array([found[k].coherence for k in j])
        room, seen = np.array([self.landmarks[k].xyz for k in i]), np.array([found[k].xyz for k in j])
        rot = wahba(unit(room), unit(seen), w, self.rotation, prior)
        miss = np.degrees(np.arccos(np.clip(np.sum(unit(room) * unit(seen @ rot.T), 1), -1, 1)))
        return rot, miss, w, room, seen

    def _solve(self, found: list[Reflector], pairs: list[tuple[int, int]], prior: float) -> None:
        rot, miss, w, room, seen = self._fit(found, pairs, prior)
        while len(pairs) > 2 and miss.max() > OUTLIER_DEG:         # leave out the worst pair until the rest agree
            worst = int(np.argmax(miss))
            pairs = pairs[:worst] + pairs[worst + 1:]
            rot, miss, w, room, seen = self._fit(found, pairs, prior)
        self.rotation, self.matched, self.misfit_deg = rot, pairs, miss
        self.roll_known, self.position_known = self._spread_ok(room), self._plane_ok(room)
        if self.position_known:                                      # rough, shown only (see the module's text)
            self.position = self.position + POSITION_GAIN * (kabsch(room, seen, w)[1] - self.position)

    @staticmethod
    def _spread_ok(vectors: np.ndarray) -> bool:
        if len(vectors) < 2:
            return False
        d = unit(vectors)
        return float(np.degrees(np.arccos(np.clip((d @ d.T).min(), -1, 1)))) >= ROLL_SPREAD_DEG

    @staticmethod
    def _plane_ok(points: np.ndarray) -> bool:
        """Three or more points, not all near one line (the second spread of the points)."""
        if len(points) < 3:
            return False
        return float(np.linalg.svd(points - points.mean(0), compute_uv=False)[1] / np.sqrt(len(points))) >= PLANE_M

    def _grow(self, found: list[Reflector], now_s: float) -> None:
        """Reflectors seen now that are on no landmark join the map, placed with the (good) pose of now. A full map
        gives up its longest unseen newcomer."""
        used, kept = {j for _, j in self.matched}, {i for i, _ in self.matched}
        for j, f in enumerate(found):
            xyz = self.rotation @ f.xyz
            if j in used or min(np.linalg.norm(lm.xyz - xyz) for lm in self.landmarks) < NEW_APART_M:
                continue
            new = Landmark(xyz, f.coherence, False, 1, now_s)
            if len(self.landmarks) < MAP_MAX:
                self.landmarks.append(new)
                continue
            old = [k for k, lm in enumerate(self.landmarks) if not lm.reference and k not in kept]
            if not old:
                return
            self.landmarks[min(old, key=lambda k: self.landmarks[k].last_s)] = new

    def _judge(self, now_s: float) -> None:
        n = len(self.matched)
        if n:
            self.seen_s = now_s
        if n >= 2 and self.roll_known and self.rms() <= GOOD_RMS_DEG:
            self.state, self.why = "tracking", (f"{n} reflectors of the map found again; they miss the common turn by "
                                                f"{self.rms():.1f} deg rms")
        elif n and not self.roll_known:
            self.state, self.why = "weak", (f"{n} reflector{'s' if n > 1 else ''} of the map found again, all in one "
                                            "direction: turning left / right and up / down are measured, the roll is "
                                            "kept from before")
        elif n:
            self.state, self.why = "weak", f"{n} reflectors found again, but they miss the common turn by {self.rms():.1f} deg rms"
        elif now_s - self.seen_s > LOST_S:
            self.state, self.why = "lost", (f"no reflector of the map found for {now_s - self.seen_s:.0f} s: turn the radar "
                                            "back to where it was, or press 'Set reference' again")
        else:
            self.state, self.why = "weak", "no reflector of the map in this detection"
        if self.searched:
            self.why += " (found again by range alone after a fast turn)"
