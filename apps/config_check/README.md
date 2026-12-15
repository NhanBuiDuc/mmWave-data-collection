# Radar Config Check

`CfgVerify.bat` (double-click). Is the radar running the config the PC sent, at the frame rate the config says?

The main window **starts empty** and shows only what is read from the radar itself, never a file or what the PC sent:
**Load firmware from radar** (CLI port: `version` + `queryDemoStatus` -> firmware, SDK, device, sensor state) and
**Load config from radar** (8 s, sends nothing to the radar; two readings of what it outputs):
1. the **raw-data stream** to the DCA1000 (`src/radarpipe/cfgverify/lvds.py`): the radar sends one burst of ADC samples per
   frame, so the repeat rate of the bursts is the **frame rate** (200.00 Hz measured for v2, 100.00 Hz for the 100 Hz cfg) and
   the bytes between bursts are the **bytes per frame** (49152 for v2 = 256 samples x 4 RX x 12 chirps x 4 B). This works at
   any rate, also at 200 Hz, and proves the radar runs the loaded config with no firmware rebuild;
2. the **frame headers on the data UART** (COM5): the firmware's own frame counter and 200 MHz chip clock -> frame rate on
   the chip's clock. At 200 Hz the demo is too busy to write headers (~7 ms of processing per frame): then only reading 1 is shown.

The main window also **draws 100 ms of the radar's output** (the raw-data packets as they arrive, 0.25 ms per bar):
each frame is one tall block, so blocks 5 ms apart = 200 Hz, 10 ms apart = 100 Hz, 20 ms apart = 50 Hz; count them.
Nothing is detected or fitted for the picture (the 100 ms where the PC delivered packets most evenly is shown).

**Live view** (button above the picture) keeps listening and redraws the picture and the frame rate five times a second
until you press Stop, so you can send a new config from another window and watch the blocks move (5 ms -> 10 ms apart).
It starts the DCA1000 stream, so do not use it while the Recorder is recording; other buttons stop it first.

At 100 Hz the two agree (100.002 Hz from the bursts, 99.999 Hz from the chip clock). TI's demo has no command that reads the chirp
settings back (slope, bandwidth), so those are not shown. The raw-data reading needs the DCA1000 connected and the sensor already
started (it sets the DCA1000 FPGA to stream, as the Recorder does).
Sub-windows (buttons): **Send new config** (edit a cfg, send it, every command and the board's reply on COM4),
**Command console** (one command at a time), **Checks** (the board must refuse wrong values; frame rate measured on the
radar's own clock via COM5, or with TI's DCA1000 CLI; compare our bytes with TI Visualizer's `sendCfg`).

Code: `src/radarpipe/cfgverify/` (`app.py` window, `probe.py` COM4, `session.py` + `tiuart.py` COM5, `ti_dca.py`, `ti_reference.py`),
tests `tests/test_cfgverify.py`. Configs to try are in `../../configs/` and `configs/` here (`test_100hz.cfg` = v2 at 100 Hz, for testing only).
