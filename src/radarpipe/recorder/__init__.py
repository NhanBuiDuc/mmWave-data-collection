"""Radar BP Recorder: run a measurement-session plan while the radar records in the background.

    radarpipe recorder                          a session on the radar (default plan: C1, C2, then
                                                radar steps and readings around a step test)
    radarpipe recorder --replay <session dir>   look at a recorded session again

Modules (only `app` and `explorer` need Qt):
    plan      steps, plan.csv, the state machine that runs a plan on the radar frame clock
    settings  recorder_settings.json (the radar configurations a session may be recorded with) and
              the phase calibration a session names
    store     the session folder (raw ADC + steps / events / Omron readings / QC) and `load_session`
    qc        the check of every radar step right after it (qc_segments.csv)
    process   the signal chain, one step at a time, computed only for what is looked at
    engine    the writer / processing threads, the frame source of the review mode
    system    what Windows does to the radar stream, and the switches that stop it
    explorer  the pipeline explorer: one picture per processing step
    app       the window
    timeline  a recorded session on one time axis: radar rates, Omron with its delays, Polar H10
    review    the review program (`radarpipe review`): timeline pictures, Omron numbers typed after a session

Frames come from the radar or from a session file the radar wrote; there is no artificial
signal in the program. The Recorder never estimates or shows blood pressure.
"""
from radarpipe.recorder.store import load_session  # noqa: F401
