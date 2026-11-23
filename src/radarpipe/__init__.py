"""radarpipe: IWR6843AOP + DCA1000EVM raw-ADC recording and step-by-step radar processing.

Layers (each depends only on the ones above it):
    config      .cfg -> RadarConfig (all derived physical quantities)
    io          DCA1000 UDP, radar CLI UART, capture, recordings, diagnostics
    calibration range bias and per-antenna phase of this board (calibration.json)
    dsp         pure numpy/scipy functions (spectral, detection, angle, slowtime, vitals, filters)
    bp          blood-pressure signal processing, features, models, networks, evaluation
    viz         one figure per stage, shared style
    pipeline    Stage + run_pipeline, predefined pipelines (pointcloud, vitals, bp-*)
    live        real time: frame sources, tracking, engine, 3-D viewer
    cli         `radarpipe check | reset | calibrate | record | process | export | live |
                bp-list | bp-eval | bp-fit`
"""
__version__ = "0.3.6"
