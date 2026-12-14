# Radar Config Check

`CfgVerify.bat` (double-click). Is the radar running the config the PC sent, at the frame rate the config says?

Main window = numbers only: **firmware** (xWR68xx MMW Demo 03.06.00.00, file `xwr68xx_mmw_demo.bin`, TI out-of-box demo), **frame rate**
(200 Hz …, with the last measured value), **sensor state**, and the parameters of the config the board last accepted.
Sub-windows (toolbar): **Send new config** (edit a cfg, send it, every command and the board's reply on COM4),
**Command console** (one command at a time), **Checks** (the board must refuse wrong values; frame rate measured on the
radar's own clock via COM5, or with TI's DCA1000 CLI; compare our bytes with TI Visualizer's `sendCfg`).

TI's demo cannot read its settings back, so "current parameters" are what the board confirmed with `Done`
(`verify/last_accepted.cfg`). At 200 Hz the demo is too busy to answer commands after `sensorStart` — see `src/radarpipe/cfgverify/probe.py`.
Code: `src/radarpipe/cfgverify/` (`app.py` window, `probe.py` COM4, `session.py` + `tiuart.py` COM5, `ti_dca.py`, `ti_reference.py`),
tests `tests/test_cfgverify.py`. Configs to try are in `../../configs/` and `configs/` here (`test_100hz.cfg` = v2 at 100 Hz, for testing only).
