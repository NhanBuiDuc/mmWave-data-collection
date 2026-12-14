"""Config Verify: is the radar really running the cfg we sent? Evidence from TI's firmware, not from radarpipe.

    radarpipe cfgverify [--cfg configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg]     (or double-click CfgVerify.bat)

Three pieces of evidence, each independent of radarpipe's own frame-rate arithmetic:
  1. CLI transcript  every command goes through radarpipe's RadarCLI.send_config (the code the Recorder uses) and the
                     firmware's own reply to each one is shown and saved ("Done" / error).
  2. Firmware clock  the xWR68xx MMW Demo writes a header for every frame on the data UART (COM5, 921600 baud):
                     frameNumber (frame-start interrupts of the RF front end) and timeCpuCycles (PMU cycle counter of
                     the 200 MHz R4F). The frame period is measured on the chip's clock: mss_main.c, SDK 3.6.
  3. TI's own code   the bytes TI's Industrial Visualizer (radar_toolbox, gui_parser.UARTParser.sendCfg, read from
                     C:\\ti at run time) would write for the same cfg are compared with what RadarCLI writes.
And a fourth, by hand: close this window and open TI's Industrial Visualizer, x843 Out of Box Demo,
"Start without Send Configuration": TI's tool reads the radar this program configured.
"""
