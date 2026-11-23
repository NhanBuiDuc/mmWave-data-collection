"""Blood-pressure building blocks distilled from the papers in D:\\mmwave_blood_pressure\\papers.

    signal     body Site, VMD, integrated spectrum (+ re-exports of dsp.slowtime / dsp.filters:
               virtual channels, eigen-combining, DC removal, displacement, periodicity)
    beats      AMPD / peak / foot detection, tangent foot, beat SQI (template, interval, PCA)
    features   pulse-wave morphology, half-level area, mmBP features, cardiac timing, PTT
    models     subject-calibrated regression (physics PTT transforms or features), Poon-Zhang
               one-point model, baselines B0-B2
    nets       TRCCBP / RF-BP / DualStageBP networks + shared trainer (PyTorch)
    site_type  is the radar looking at a chest or a wrist? explainable rule scores
    evaluate   ISO 81060-2 criteria 1 and 2, BHS, IEEE 1708, PTE, tracking
    workflow   session CSV -> cached features -> leave-one-subject-out evaluation / fitting
    estimators model file -> BP for one recording (regression | net | wavebp), registry
    wavebp     WaveBP mmFormer: inputs, model, training with resume, SBP / DBP from the waveform
    datasets   public datasets: Erlangen phase 1 (radar + continuous BP), Zenodo participants
    prior      population prior for the BP level (age, sex, BMI, heart rate), optional

The algorithms themselves (which stages, in which order) are declared in
radarpipe.pipeline.bp.
"""
