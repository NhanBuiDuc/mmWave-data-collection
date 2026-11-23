"""Signal-processing bench from the raw ADC up, scored against the Polar H10 (no blood pressure involved).

    adc.py    one pass over adc_data.bin per recording -> every range-stage variant at once (gate bins only)
    est.py    the multi-signal Viterbi heart-rate estimator of dsp.heart_rate with every knob exposed
    bench.py  one step changed at a time against D0; selection recordings vs confirmation recordings
"""
