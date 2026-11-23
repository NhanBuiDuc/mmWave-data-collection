# 05 Architecture Design Chart (設計架構圖)

## Functional units and data flow

```mermaid
flowchart LR
    subgraph HW["Hardware (off the shelf)"]
        R["IWR6843AOP radar<br/>TI demo firmware"] -- LVDS --> D["DCA1000EVM"]
    end
    R -- "USB serial: config, sensorStart/Stop" --- IO
    D -- "UDP 4098 raw ADC<br/>UDP 4096 control" --> IO

    subgraph SW["radarpipe (PC)"]
        IO["io<br/>capture, DCA1000, radar CLI,<br/>packet validation, diagnostics"]
        ST["live.stream<br/>frame reassembly"]
        DSP["dsp<br/>range FFT, CFAR, angle,<br/>slow-time, vitals, filters"]
        TR["live.tracking<br/>background, detection,<br/>Kalman tracker, movement"]
        EN["live.engine<br/>ring buffer, validity gates,<br/>snapshot"]
        BP["bp + pipeline.bp<br/>site type, algorithms,<br/>models, evaluation"]
        UI["live.viewer / cli<br/>display, labelling"]
        AU["audit, integrity, calibration"]
        REG["regulatory<br/>requirements, hazards, dossier, bench"]
    end
    IO --> ST --> EN
    EN --> DSP --> TR --> EN
    EN --> BP --> EN
    EN --> UI
    EN --> AU
    AU --> UI
    F[("Files: recordings, models + manifest,<br/>calibration.json, audit log, results")]
    IO --> F
    BP --- F
    AU --- F
    REG -.reads.-> F
```

## Layers (a unit depends only on units above it)

| Unit | Responsibility | Depends on |
|---|---|---|
| `config` | Radar profile to physical quantities | - |
| `calibration` | Board range bias and antenna phases | - |
| `io` | Device communication, capture, recordings, device check, reset | config |
| `dsp` | Numerics without device or BP knowledge | config, calibration |
| `bp` | BP signal processing, features, models, networks, evaluation, clinical protocol check | dsp |
| `viz` | Figures | dsp, bp |
| `pipeline` | Stage pipelines and the algorithm registry | dsp, io, bp, viz |
| `live` | Real-time stream, tracking, engine, viewer, offline replay | config, io, dsp, bp, pipeline |
| `audit`, `integrity`, `labeling` | Evidence, model integrity, product notice | - |
| `regulatory` | Requirements, hazards, dossier generation, bench scoring | live, tests |
| `cli` | Commands | all |

## Live session state diagram

```mermaid
stateDiagram-v2
    [*] --> DeviceCheck
    DeviceCheck --> Refused: any FAIL (SRS-DAT-005)
    DeviceCheck --> ModelCheck: all PASS
    ModelCheck --> Refused: model modified (SRS-SEC-002)
    ModelCheck --> Learning: verified or unlisted (marked UNVERIFIED)
    Learning --> Empty: 1 s background learnt
    Empty --> Present: person confirmed (5 of 8 updates)
    Present --> Empty: lost > 1.2 s and no breathing
    Present --> Measuring: still, body site matches the algorithm
    Measuring --> Withheld: movement moderate / strong (SRS-BP-004)
    Measuring --> Withheld: body site mismatch (SRS-BP-003)
    Withheld --> Measuring: conditions met again
    Present --> Learning: radar moved (SRS-DET-008)
    Empty --> NoData: no frames for 2 s (SRS-DAT-004)
    Present --> NoData: no frames for 2 s
    Measuring --> NoData: no frames for 2 s
    NoData --> Empty: frames return
    Refused --> [*]
```

A blood-pressure value is on screen only in state **Measuring**; in every other state the field is
empty and the reason is displayed and written to the audit log.

## Threads

| Thread | Work | Shared data |
|---|---|---|
| UDP receive (`RadarSource._receive`) | Validate packets, reassemble frames, put them in a bounded queue | queue (thread safe), counters |
| Engine, fast lane (`LiveEngine._run`) | Ingest frames, track, movement, validity gates, publish a snapshot every 0.1 s (about 17 ms of work) | immutable `Snapshot` replaced under a lock; ring buffer under `_history_lock` |
| Engine, slow lane (`LiveEngine._slow_run`) | Vital signs (every 1 s) and BP (every 2 s) for the person and validity the fast lane handed over | results dict `_slow` under `_slow_lock`; a value computed while the conditions became invalid is discarded |
| GUI (Qt main thread) | Read the latest snapshot every 50 ms and draw | reads the snapshot only |
