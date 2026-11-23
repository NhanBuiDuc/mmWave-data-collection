"""Radar-only blood-pressure study with two (or more) Omron anchors per session (protocol of 2026-11-02).

    python -m radarpipe.bpstudy build    <session> ...          radar -> 200-Hz rFFT cube and window maps
    python -m radarpipe.bpstudy manifest --train <s> --test <s>  audit of the timestamps, anchors, manifest, split
    python -m radarpipe.bpstudy train    --arms A,A_aug,B,C,D --seeds 0,1,2
    python -m radarpipe.bpstudy report   <run folder>

Modules (no Qt):
    data      a Recorder session -> rF [T, 12 virtual channels, 16 range bins] at the radar's 200 Hz (no
              down-sampling; layout of the parralejo_fe / best40 input), frames that never came, range axis, wavelength
    maps      window maps adapted from best40 (parralejo_fe.dl_rdm._rec, per antenna): 30 s windows, 10 s step,
              best40's 0-5 Hz cells + log cells up to 100 Hz that only 200-Hz data can fill
    best40 (parralejo_fe, 10-Hz Parralejo data) is the reference design; the study runs on our own 200-Hz data
    manifest  Omron timestamps, quality flags, anchor windows, weak labels, split; written before any training
    model     the best40 map CNN (encoder + head), augmentations
    train     arms A / A_aug / B / C / D, losses kept apart, mean teacher, evaluation on measured labels only

Omron readings are labels and training constraints only, never an input. Interpolated labels are an assumption
about the course of BP between two readings, never ground truth; no metric is computed against them.
"""
