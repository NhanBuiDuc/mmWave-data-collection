"""Shared front end of every BP algorithm:

    raw ADC -> range FFT -> virtual channels -> person location -> measurement sites (periodicity
    ranking) -> site type (chest or wrist?) -> DC-corrected displacement per site

Stages only read the context and return new keys; numerics live in radarpipe.bp, figures in
radarpipe.viz.bp_plots.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from radarpipe.bp import signal as sig
from radarpipe.bp import site_type
from radarpipe.dsp import angle, spectral
from radarpipe.io.recording import ADC_FILE, Recording
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import bp_plots as plots

# parameters of the front end (site search, person location); algorithms add their own
FRONT_PARAMS = {"sites": {"target": (0.03, 1.2)}, "site_band": (0.8, 10.0), "site_power_db": 20.0,
                "rate_band": (0.7, 3.0), "locate_range_m": (0.06, 3.0), "target_follow_person": True,
                "side_threshold_deg": 10.0}


@lru_cache(maxsize=2)
def _channels_of(path: str, size: int, mtime: float, chunk_frames: int = 2000):
    """Decode + range FFT in chunks (60 s at 500 Hz is 1.5 GB of ADC samples), keeping only the
    virtual channels [frame, virtual, bin] and the range-time map [frame, bin]. Memoised per
    file (path, size, mtime): running several algorithms on one recording decodes it once."""
    rec = Recording.load(path)
    cfg, n = rec.config, rec.num_frames
    channels, range_time = [], []
    for start in range(0, n, chunk_frames):
        rng = spectral.range_fft(rec.cube(slice(start, min(n, start + chunk_frames))), cfg.num_range_bins)
        channels.append(sig.virtual_channels(rng, cfg.chirps_per_loop))
        range_time.append(spectral.power_db((np.abs(rng) ** 2).mean(axis=(1, 2))))
    channels, range_time = np.concatenate(channels), np.concatenate(range_time)
    channels.flags.writeable = range_time.flags.writeable = False          # shared between callers
    return channels, range_time


def _range_channels(ctx) -> dict:
    """channels [frame, virtual, bin] (loops averaged per TX), range_time_db [frame, bin], the
    ADC / range spectrum of the display frame for the figure, and fs = slow-time rate."""
    rec, cfg, f = ctx["recording"], ctx["config"], ctx["display_frame"]
    adc_file = rec.path / ADC_FILE
    channels, range_time = _channels_of(str(rec.path), adc_file.stat().st_size, adc_file.stat().st_mtime)
    display_adc = rec.cube(slice(f, f + 1))
    return {"channels": channels, "range_time_db": range_time, "display_adc": display_adc[0],
            "display_range": spectral.range_fft(display_adc, cfg.num_range_bins)[0], "fs": cfg.frame_rate_hz,
            "range_m": cfg.range_axis_m,
            "time_s": np.arange(len(channels)) / cfg.frame_rate_hz}


def _locate(ctx) -> dict:
    """Where is the person? Range = bin with the most *moving* power inside `locate_range_m`;
    direction from the bin's principal vector (`angle.array_direction`). Left/right follows angle.AZIMUTH_POSITIVE_IS_LEFT (looking along
    the beam); front and back are mirrored (planar array)."""
    cfg, p, r = ctx["config"], ctx["params"], ctx["range_m"]
    gate = (r >= p["locate_range_m"][0]) & (r <= p["locate_range_m"][1])
    profile = np.where(gate, sig.moving_power(ctx["channels"]), 0.0)
    b = int(np.argmax(profile))
    # principal_vector removes the static clutter itself (mean over time)
    azd, eld, _ = angle.array_direction(sig.principal_vector(ctx["channels"][:, :, b]), cfg.tx_order, cfg.rx_channels)
    rng = float(r[b])
    x, y, _ = angle.to_xyz(np.array([rng]), np.array([azd]), np.array([eld]))[0]
    side = angle.side(float(x), rng, p["side_threshold_deg"])
    return {"motion_profile": profile,
            "person": {"range_m": rng, "azimuth_deg": azd, "elevation_deg": eld, "side": side,
                       "x_m": float(x), "y_m": float(y), "bin": b}}


def _locate_summary(ctx) -> dict:
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in ctx["person"].items()}


def select_site(channels: np.ndarray, gate_m: tuple[float, float], name: str, fs: float, cfg, p: dict) -> sig.Site:
    """In a range gate keep the bins holding a real reflector (power within `site_power_db` of
    the strongest), then take the one whose displacement is most periodic in the heart-rate band
    (PolyPulse ranks by autocorrelation then power; airBP picks the most periodic cell).
    Periodicity alone would pick empty bins that only see sidelobes."""
    res, lam = cfg.range_resolution_m, cfg.wavelength_m
    lo, hi = cfg.bin_gate(*gate_m, first=1)
    bins = np.arange(lo, min(hi, channels.shape[-1] - 2) + 1)
    scores, powers, cache = [], [], {}
    for b in bins:
        z, centre, radius, disp, w = sig.site_signal(channels[:, :, b], lam)
        scores.append(sig.periodicity(sig.bandpass(disp, fs, p["site_band"]), fs, p["rate_band"])[0])
        powers.append(float(np.mean(np.abs(channels[:, :, b]) ** 2)))
        cache[int(b)] = (z, centre, radius, disp, w)
    scores, powers = np.array(scores), np.array(powers)
    strong = np.flatnonzero(powers >= powers.max() * 10 ** (-p["site_power_db"] / 10))
    best = int(bins[strong[np.argmax(scores[strong])]])
    z, centre, radius, disp, w = cache[best]
    az, el, _ = angle.array_direction(w, cfg.tx_order, cfg.rx_channels)
    return sig.Site(name=name, bin=best, range_m=best * res, azimuth_deg=az, elevation_deg=el, iq=z,
                    centre=centre, radius=radius, displacement_mm=disp, periodicity=scores, candidates=bins)


def _sites(ctx) -> dict:
    """sites {name: Site}, one per range gate in params["sites"]; the "target" gate follows the
    located person (+-0.25 m) unless target_follow_person is off."""
    p = ctx["params"]
    gates = dict(p["sites"])
    if "target" in gates and p["target_follow_person"] and "person" in ctx:
        r = ctx["person"]["range_m"]
        gates["target"] = (max(0.03, r - 0.25), r + 0.25)
    return {"sites": {name: select_site(ctx["channels"], gate, name, ctx["fs"], ctx["config"], p)
                      for name, gate in gates.items()}}


def _site_summary(ctx) -> dict:
    out = {}
    for n, s in ctx["sites"].items():
        out.update({f"{n}_range_m": round(s.range_m, 3), f"{n}_azimuth_deg": round(s.azimuth_deg, 1),
                    f"{n}_elevation_deg": round(s.elevation_deg, 1)})
    return out


def _site_type(ctx) -> dict:
    """site_types {name: SiteDecision}: is each selected site a chest or a wrist?"""
    return {"site_types": {n: site_type.detect(s.displacement_mm, ctx["fs"], s.range_m)
                           for n, s in ctx["sites"].items()}}


def _site_type_summary(ctx) -> dict:
    return {n: {"kind": d.kind, "confidence": round(d.confidence, 3), "score": round(d.score, 2),
                "evidence": {e.feature: round(e.score, 2) for e in d.evidence}}
            for n, d in ctx["site_types"].items()}


FRONT = [
    Stage("range_channels", "Raw ADC -> range FFT -> virtual channels", _range_channels, plots.range_channels,
          lambda c: {"frames": int(c["channels"].shape[0]), "fs_hz": c["fs"],
                     "virtual_channels": int(c["channels"].shape[1])}),
    Stage("locate", "Person location (moving power + same-TX direction)", _locate, plots.locate, _locate_summary),
    Stage("sites", "Measurement-site selection by periodicity", _sites, plots.sites, _site_summary),
    Stage("site_type", "Site type: chest or wrist?", _site_type, plots.site_type, _site_type_summary),
    Stage("displacement", "DC-corrected displacement", lambda c: {}, plots.site_displacement),
]
