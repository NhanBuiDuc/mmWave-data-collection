"""A Recorder session -> the slow-time rFFT cube at the radar's own frame rate (200 Hz), no down-sampling.

The layout follows what the best40 code (parralejo_fe) reads through parralejo_coherence.cube.load, but the data
are ours and are kept as they are:
    rF       [T, 12 virtual channels, NBINS] complex64: one sample per radar frame (200 Hz); the loops of each TX
             averaged coherently (TX 1/3/2 x 4 RX of the IWR6843AOP); Parralejo has 8 antennas at 10 Hz
    range    FFT over the samples of a chirp WITHOUT a window and without zero padding (as best40 3.1); only the
             first NBINS bins are kept (0 .. 0.70 m with the 128-sample cfg, 0 .. 0.75 m with v2: the chest gate
             0.30-0.70 m is inside)
    invalid  [T] frames that never arrived (all-zero ADC); they are not filled here
    rBins, lam, t, fs
Config-dependent gains removed (v2, 2026-11-02; needed because the sessions were recorded with different cfgs:
128 vs 256 samples per chirp, 166 vs 100 MHz/us, 6.25 vs 8 Msps):
    / N      the FFT of N samples grows with N; divided by N, a tone has the same amplitude in every cfg
    / HPF    the receiver high-pass filters (profileCfg fields 12 / 13, first order each; datarec.process model)
             attenuate a reflector differently when its IF differs (the chest at 0.45 m: 498 kHz with the 128-sample
             cfg, 300 kHz with v2); every range bin is divided by the filters' amplitude response at its IF
             (bin k at IF = k x sample rate / N), at most HPF_MAX_DB of correction (bin 0 is the radar's own leakage)
Range grid of the REFERENCE configuration (v3, 2026-11-02): the v2 raw-ADC cfg (configs/IWR6843AOP_BP_RawADC_v2_
candidate.cfg, 256 samples, 4.68 cm per bin) is the one used from now on; a session of another cfg (the 128-sample
cfg of 20261005: 4.41 cm per bin) is sampled at the SAME distances: bin k of the cube is k x 4.68 cm in every
session. The range spectrum is evaluated exactly there (DTFT of the chirp samples at the fractional source bin
k x 4.68 / 4.41, no window, no zero padding); for a v2 session that is the FFT itself, bin for bin.
The cube is kept in <session>/derived/bpstudy/rf200.npz (keyed by the size and time of adc_data.bin).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from radarpipe.dsp.spectral import split_tx
from radarpipe.recorder.store import load_session

NBINS = 16
CHUNK = 2000
HPF_MAX_DB = 30.0
REFERENCE_CFG = Path(__file__).resolve().parents[3] / "configs" / "IWR6843AOP_BP_RawADC_v2_candidate.cfg"
CACHE = Path("derived") / "bpstudy" / "rf200.npz"


def _key(session) -> str:
    stat = (session.recording.path / "adc_data.bin").stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:200hz-v3-refgrid"


def cube(folder: Path, progress=None) -> dict:
    """The 200-Hz cube of a session folder (computed once, then read from the cache)."""
    session = load_session(folder)
    cache = session.path / CACHE
    key = _key(session)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["key"]) == key:
                return {k: z[k] for k in z.files if k != "key"} | {"session": str(session.path)}
    cfg = session.config
    from radarpipe.datarec.process import hpf_codes, hpf_db
    n, channels = session.num_frames, len(cfg.tx_order) * cfg.num_rx
    from radarpipe.config import RadarConfig
    ref_res = RadarConfig.from_file(REFERENCE_CFG).range_resolution_m
    q = np.arange(NBINS) * ref_res / cfg.range_resolution_m                # fractional source bin of every target bin
    E = np.exp(-2j * np.pi * np.outer(np.arange(cfg.num_samples), q) / cfg.num_samples).astype(np.complex64)
    if_hz = q * cfg.sample_rate_hz / cfg.num_samples
    gain_db = np.maximum(hpf_db(if_hz, *hpf_codes(cfg)[2:]), -HPF_MAX_DB)
    scale = (1.0 / cfg.num_samples / 10 ** (gain_db / 20)).astype(np.float32)   # per bin: / N / HPF amplitude
    rF = np.zeros((n, channels, NBINS), np.complex64)
    invalid = np.zeros(n, bool)
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        adc = session.adc(start, stop)                                     # [f, chirp, rx, sample]
        invalid[start:stop] = ~adc.reshape(len(adc), -1).any(axis=1)      # a frame that never came is all zeros
        x = split_tx(adc, cfg.chirps_per_loop).mean(axis=1) @ E             # [f, tx, rx, bin] on the reference grid
        rF[start:stop] = x.reshape(len(x), channels, NBINS) * scale
        if progress is not None:
            progress(stop / n)
    out = {"rF": rF, "invalid": invalid, "rBins": np.arange(NBINS) * ref_res, "source_bin": q,
           "lam": np.array(cfg.wavelength_m), "t": np.arange(n) / cfg.frame_rate_hz, "fs": np.array(cfg.frame_rate_hz),
           "config": np.array(cfg.summary()), "hpf_gain_db": gain_db, "if_hz": if_hz}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, key=np.array(key), **out)
    return out | {"session": str(session.path)}
