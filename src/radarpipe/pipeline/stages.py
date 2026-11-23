"""Processing stages and the two predefined pipelines (point cloud, vital signs).

Context keys are documented where they are produced. Stage run functions only read the context
and return new keys; all numerics live in radarpipe.dsp, all figures in radarpipe.viz.plots.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from radarpipe.dsp import angle, detection, spectral, vitals
from radarpipe.io.recording import Recording
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import plots


# ------------------------------------------------------------------ shared stages
def _load_adc(ctx) -> dict:
    """adc [frame, chirp, rx, sample] complex64; time_s [frame]."""
    adc = ctx["recording"].cube()
    return {"adc": adc, "time_s": np.arange(adc.shape[0]) / ctx["config"].frame_rate_hz}


def _range_fft(ctx) -> dict:
    """range_cube [frame, chirp, rx, bin]; range_m [bin]."""
    cube = spectral.range_fft(ctx["adc"], ctx["config"].num_range_bins)
    return {"range_cube": cube, "range_m": ctx["config"].range_axis_m}


def _range_time(ctx) -> dict:
    """range_time_db [frame, bin]: mean power over chirps and RX."""
    return {"range_time_db": spectral.power_db((np.abs(ctx["range_cube"]) ** 2).mean(axis=(1, 2)))}


LOAD = Stage("raw_adc", "Load and decode raw ADC", _load_adc, plots.raw_adc,
             lambda c: {"frames": int(c["adc"].shape[0]), "adc_max_abs": float(np.abs(c["adc"].real).max())})
RANGE_FFT = Stage("range_fft", "Range FFT", _range_fft, plots.range_profile)
RANGE_TIME = Stage("range_time", "Range-time map", _range_time, plots.range_time)


# ------------------------------------------------------------------ point cloud
def _clutter(ctx) -> dict:
    """loop_cube [frame, loop, tx, rx, bin] and loop_cube_mti: minus the mean over loops.

    The mean must be taken per TX: each TX sees a static target with a different phase (its
    antenna position), so averaging over mixed TDM chirps would not cancel static clutter.
    """
    loops = spectral.split_tx(ctx["range_cube"], ctx["config"].chirps_per_loop)
    return {"loop_cube": loops, "loop_cube_mti": spectral.remove_static(loops, axis=1)}


def _range_doppler(ctx) -> dict:
    """rd_cube [frame, doppler, tx, rx, bin]; rd_power [frame, doppler, bin]; velocity [doppler]."""
    cfg = ctx["config"]
    rd = spectral.doppler_fft(ctx["loop_cube_mti"])
    return {"rd_cube": rd, "rd_power": spectral.noncoherent_power(rd),
            "velocity": spectral.velocity_axis(cfg.num_loops, cfg.max_velocity_mps)}


def _cfar(ctx) -> dict:
    """detections: structured (frame, doppler_bin, range_bin, snr_db) over all frames."""
    params = ctx["params"]["cfar"]
    first = ctx["config"].range_bin(params.min_range_m)
    found = []
    for f, power in enumerate(ctx["rd_power"]):
        mask, threshold = detection.ca_cfar_2d(power, params, first)
        det = detection.detections(power, detection.group_peaks(power, mask), threshold)
        frame_col = np.full(len(det), f, dtype=np.int32)
        found.append((frame_col, det))
    frames = np.concatenate([fc for fc, _ in found]) if found else np.zeros(0, np.int32)
    dets = np.concatenate([d for _, d in found]) if found else np.zeros(0)
    out = np.zeros(len(dets), dtype=[("frame", "i4"), ("doppler_bin", "i4"), ("range_bin", "i4"), ("snr_db", "f4")])
    if len(dets):
        out["frame"] = frames
        for key in ("doppler_bin", "range_bin", "snr_db"):
            out[key] = dets[key]
    return {"detections": out}


def _angles(ctx) -> dict:
    """det_az_deg / det_el_deg per detection; range_azimuth [bin, azimuth] of the display frame."""
    cfg = ctx["config"]
    positions, signs = angle.virtual_array(cfg.tx_order, cfg.rx_channels)
    rd, det = ctx["rd_cube"], ctx["detections"]
    snapshots = rd[det["frame"], det["doppler_bin"], :, :, det["range_bin"]].reshape(len(det), -1)
    directions = np.array([angle.direction(g) for g in angle.to_grid(snapshots, positions, signs)])
    az, el = (directions[:, 0], directions[:, 1]) if len(directions) else (np.zeros(0), np.zeros(0))

    n_az = 64
    loops = ctx["loop_cube_mti"][ctx["display_frame"]]                                  # [loop, tx, rx, bin]
    per_bin = np.moveaxis(loops, -1, 1).reshape(loops.shape[0], loops.shape[-1], -1)   # [loop, bin, virt]
    ra = angle.azimuth_profile(angle.to_grid(per_bin, positions, signs), n_az).mean(axis=0)
    az_axis = np.degrees(np.arcsin(np.clip(angle.sine_axis(n_az), -1, 1)))
    return {"det_az_deg": az, "det_el_deg": el, "range_azimuth": ra, "azimuth_deg": az_axis}


def _point_cloud(ctx) -> dict:
    """points: structured (frame, x, y, z, velocity, snr_db)."""
    det = ctx["detections"]
    r = ctx["range_m"][det["range_bin"]]
    xyz = angle.to_xyz(r, ctx["det_az_deg"], ctx["det_el_deg"])
    pts = np.zeros(len(det), dtype=[("frame", "i4"), ("x", "f4"), ("y", "f4"), ("z", "f4"),
                                    ("velocity", "f4"), ("snr_db", "f4")])
    pts["frame"], pts["snr_db"] = det["frame"], det["snr_db"]
    pts["x"], pts["y"], pts["z"] = xyz.T if len(det) else (0, 0, 0)
    pts["velocity"] = ctx["velocity"][det["doppler_bin"]]
    return {"points": pts}


POINT_CLOUD = [
    LOAD, RANGE_FFT, RANGE_TIME,
    Stage("clutter_removal", "Static clutter removal", _clutter, plots.clutter_removal),
    Stage("range_doppler", "Doppler FFT", _range_doppler, plots.range_doppler),
    Stage("cfar", "2D CA-CFAR", _cfar, plots.cfar, lambda c: {"detections": int(len(c["detections"]))}),
    Stage("range_azimuth", "Angle of arrival", _angles, plots.range_azimuth),
    Stage("point_cloud", "Point cloud", _point_cloud, plots.point_cloud,
          lambda c: {"points": int(len(c["points"]))}),
]


# ------------------------------------------------------------------ vital signs
def _target(ctx) -> dict:
    """chest_bin, chest_range_m, motion_score [bin], chest_rx [frame, rx]."""
    p, res = ctx["params"], ctx["config"].range_resolution_m
    frames = ctx["range_cube"].mean(axis=1)                         # coherent chirp average [frame, rx, bin]
    lo, hi = ctx["config"].bin_gate(p["range_min_m"], p["range_max_m"])       # never empty, never out of range
    b, score = vitals.select_target_bin(frames, lo, hi)
    return {"chest_bin": b, "chest_range_m": b * res, "motion_score": score, "chest_rx": frames[:, :, b]}


def _phase(ctx) -> dict:
    z = vitals.combine_rx(ctx["chest_rx"])
    return {"chest_iq": z, "phase_wrapped": np.angle(z), "phase_unwrapped": np.unwrap(np.angle(z))}


def _displacement(ctx) -> dict:
    raw = ctx["phase_unwrapped"]
    clean = vitals.remove_impulses(raw, ctx["params"]["impulse_threshold_rad"])
    disp = signal.detrend(vitals.phase_to_displacement_mm(clean, ctx["config"].wavelength_m))
    return {"displacement_mm": disp, "impulses_removed": int(np.count_nonzero(clean != raw))}


def _bands(ctx) -> dict:
    """breath_mm / heart_mm band signals; the rates are estimated from them in the next stage."""
    fs, p = ctx["config"].frame_rate_hz, ctx["params"]
    v = vitals.breathing_and_heart(ctx["displacement_mm"], fs, p["breath_band"], p["heart_band"])
    return {"vitals": v, "breath_mm": v.breath_mm, "heart_mm": v.heart_mm}


def _rates(ctx) -> dict:
    v = ctx["vitals"]
    return {"breath": v.breath, "heart": v.heart, "heart_avoid_hz": v.avoid_hz}


VITALS = [
    LOAD, RANGE_FFT, RANGE_TIME,
    Stage("target_bin", "Chest range-bin selection", _target, plots.target_bin,
          lambda c: {"chest_range_m": round(float(c["chest_range_m"]), 3)}),
    Stage("phase", "Phase extraction and unwrapping", _phase, plots.phase),
    Stage("displacement", "Chest displacement", _displacement, plots.displacement,
          lambda c: {"impulses_removed": c["impulses_removed"],
                     "displacement_pp_mm": round(float(np.ptp(c["displacement_mm"])), 3)}),
    Stage("bands", "Breathing / heart band-pass", _bands, plots.bands),
    Stage("rates", "Rate estimation", _rates, plots.rates,
          lambda c: {"breath_rate_bpm": round(c["breath"].bpm, 1),
                     "breath_confidence": round(c["breath"].confidence, 3),
                     "heart_rate_bpm": round(c["heart"].bpm, 1),
                     "heart_confidence": round(c["heart"].confidence, 3)}),
]

PIPELINES = {"pointcloud": POINT_CLOUD, "vitals": VITALS}


def default_params() -> dict:
    return {"cfar": detection.CfarParams(), "range_min_m": 0.30, "range_max_m": 0.70,
            "impulse_threshold_rad": 1.5, "breath_band": vitals.BREATH_BAND,
            "heart_band": vitals.HEART_BAND}


def initial_context(recording: Recording, params: dict | None = None,
                    display_frame: int | None = None) -> dict:
    frames = recording.num_frames
    return {"recording": recording, "config": recording.config,
            "params": {**default_params(), **(params or {})},
            "display_frame": frames // 2 if display_frame is None else min(display_frame, frames - 1)}
