# Radar Config Check

`CfgVerify.bat` (double-click). Is the radar running the config the PC sent, at the frame rate the config says?

The main window **starts empty** and shows only what is read from the radar itself, never a file or what the PC sent:
**Load firmware from radar** (CLI port: `version` + `queryDemoStatus` -> firmware, SDK, device, sensor state) and
**Load config from radar** (data port: listens 4 s to the frame headers the firmware writes -> frame rate on the chip's own
clock, frame period, frames counted / lost, packet size, platform / SDK). TI's demo has no command that reads the chirp settings
back (slope, bandwidth, samples), so those are not shown. At 200 Hz the demo is too busy to write headers: the window says
"no data", and Checks -> TI DCA1000 tool measures the raw data instead.
Sub-windows (buttons): **Send new config** (edit a cfg, send it, every command and the board's reply on COM4),
**Command console** (one command at a time), **Checks** (the board must refuse wrong values; frame rate measured on the
radar's own clock via COM5, or with TI's DCA1000 CLI; compare our bytes with TI Visualizer's `sendCfg`).

Code: `src/radarpipe/cfgverify/` (`app.py` window, `probe.py` COM4, `session.py` + `tiuart.py` COM5, `ti_dca.py`, `ti_reference.py`),
tests `tests/test_cfgverify.py`. Configs to try are in `../../configs/` and `configs/` here (`test_100hz.cfg` = v2 at 100 Hz, for testing only).
