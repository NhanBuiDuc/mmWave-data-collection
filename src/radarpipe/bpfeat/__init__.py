"""BP-oriented radar signal processing and feature engineering (research guidelines of November 2026).

    Raw ADC -> range FFT -> chest region selection -> I/Q correction -> phase unwrapping -> chest displacement ->
    respiratory / cardiac separation -> beat segmentation -> feature extraction -> feature-BP validation

Modules (no Qt; the project's own 200-frame/s TI recordings, via the cube of radarpipe.bpstudy.data):
    core       bin / antenna selection (amplitude, cardiac SNR, phase coherence, morphology), I/Q correction (atan2,
               DC removal, circle, ellipse), separation (filtering, VMD, EEMD, adaptive respiratory suppression)
    decomp     VMD and EEMD written here (no extra package on this PC)
    beats      beat segmentation, landmarks in neutral terms (onset, primary peak, maximum slope, curvature extrema),
               beat quality, normalised beats
    h10ref     beat times from the Polar H10 RR intervals (ECG R-peak based) aligned to the radar beats; the
               reference for HR agreement and beat timing (there is no ECG in these recordings)
    features   the candidate features, groups A (time / morphology), B (frequency), D (respiratory / variability),
               E (signal quality); group C (ECG-radar timing) is not measurable here (see h10ref)
    ml         ridge, elastic net, random forest, gradient boosting, written here (no scikit-learn on this PC)
    experiments  the scripts 01-07 of the guidelines and EXP-01..04; results in results/bpfeat/

Chest motion is not an arterial pressure waveform: landmarks keep neutral names. BP labels are the Omron readings of
two sessions only (Manh 20261005, 7 readings; Jeff 20261102, 2 readings); every other session's BP table is ignored.
"""
