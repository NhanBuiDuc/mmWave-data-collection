# radarpipe — IWR6843AOP + DCA1000: ghi ADC thô và xử lý từng bước có hình

Ghi dữ liệu ADC thô từ radar IWR6843AOPEVM (Rev G) qua DCA1000EVM **không cần mmWave Studio**,
rồi chạy pipeline xử lý; **mỗi bước lưu một hình PNG** và `summary.json`.

## Cấu trúc

```
trial_v1/
  apps/                        3 chương trình, mỗi chương trình một thư mục (launcher .bat + README riêng)
    bp_5min/                   RadarBP5min.bat (+ _DEMO.bat, demo_recorder.py): Omron, radar 5 phút, Omron
    bp_9points/                RadarB1.bat: Protocol B1, 9 vị trí radar, 4 phút mỗi vị trí, thứ tự ngẫu nhiên
    config_check/              CfgVerify.bat: firmware, tần số, tham số radar đang chạy, gửi config và phản hồi COM4
    _env.bat                   dùng chung: về thư mục dự án, PYTHONPATH=src, RADAR_PY (python của env ncs2)
  tools/                       launcher còn lại: RadarBPRecorder, RadarBPReview, DataRecorder, RadarPose, RadarS2M
  configs/                     cấu hình radar (.cfg của mmWave SDK demo); từ 07/10/2026 có hai file
    base_line.cfg              cấu hình baseline, cfg mặc định: 3 TX x 4 vòng, 200 fps, 9.8 MB/s (sóng mạch,
                               huyết áp; chirp: 65 MHz/µs, 256 mẫu ở 5 Msps)
    wave_bp.cfg                cấu hình WaveBP: như base_line.cfg, chỉ khác slope của chirp, 66.5 MHz/µs
                               (chạy bằng --cfg configs\wave_bp.cfg)
  src/radarpipe/
    config.py                  .cfg -> RadarConfig: mọi đại lượng dẫn xuất (range res, v_max, fs...)
    io/                        phần cứng và file
      dca1000.py               giao thức UDP DCA1000 (lệnh, nhận gói, ghép theo offset)
      radar_cli.py             UART CLI của demo (gửi cfg, đọc version, banner khởi động)
      capture.py               quy trình ghi một bản ghi
      recording.py             định dạng bản ghi + giải mã ADC [frame, chirp, rx, sample]
      diagnostics.py           kiểm tra USB, CLI, Ethernet, DCA1000, cáp 60 chân
    dsp/                       hàm thuần numpy/scipy, không vẽ, không I/O
      spectral.py              range FFT, Doppler FFT, loại nhiễu tĩnh, tách TX
      detection.py             CA-CFAR 2D, gom đỉnh
      angle.py                 mảng ảo 2D của AOP, FFT góc, toạ độ xyz
      vitals.py                chọn bin ngực, pha, dịch chuyển, lọc, ước lượng nhịp
    recorder/                  Radar BP Recorder (cửa sổ, engine, lưu buổi đo, QC); recorder/protocols/ =
                               five_min.py (5 phút), nine_points.py + nine_points_view.py (B1, 9 vị trí)
    cfgverify/                 Radar Config Check (probe COM4, session/tiuart COM5, ti_dca, ti_reference)
    bp/                        huyết áp: signal, beats, features, models, nets, evaluate, workflow
    viz/                       style.py (bảng màu chung) + plots.py / bp_plots.py (một hình mỗi bước)
    pipeline/                  stage.py (Stage + run_pipeline) + stages.py (pointcloud, vitals)
                               + bp/ (registry, front chung, một module mỗi họ thuật toán huyết áp)
    cli.py                     lệnh radarpipe check | record | process | export
  tests/                       unittest với tín hiệu giả lập biết trước đáp án
  recordings/                  bản ghi (tự tạo)
  results/                     hình + CSV + summary.json (tự tạo)
```

Mỗi tầng chỉ dùng tầng phía trên: `config` → `io` → `dsp` → `viz` → `pipeline` → `cli`.

## Cấu hình radar từ 07/10/2026: hai file cfg, `configs\base_line.cfg` (baseline, mặc định) và `configs\wave_bp.cfg` (WaveBP)

Dự án có hai cấu hình radar. Hai file văn bản của chủ dự án định nghĩa chúng:
`D:\mmwave_blood_pressure\reports\baseline_configuration.txt` và
`D:\mmwave_blood_pressure\reports\waveBP_configuration.txt`.

- **Baseline** = `configs\base_line.cfg`, cfg mặc định của dự án: giá trị mà phần lớn bài báo đo huyết áp bằng
  radar ở ngực dùng (slide 3.1–3.9 của `D:\mmwave_blood_pressure\reports\radar_parameter_tables.pdf`), slope
  65 MHz/µs. Dòng lệnh: `profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158`.
- **WaveBP** = `configs\wave_bp.cfg`: baseline với đúng một giá trị của cfg đổi theo WaveBP (slide 4.1 "Radar
  Settings Adapted to WaveBP"), slope 66.5 MHz/µs, băng quét thành 3.99 GHz (WaveBP quét 4 GHz và không công bố
  slope). Dòng lệnh: `profileCfg 0 60 10 6 60 0 0 66.5 1 256 5000 0 0 158`. Mọi dòng lệnh khác của hai file
  giống nhau. Không phải mặc định: chạy bằng `--cfg configs\wave_bp.cfg`.

`radarpipe recorder` và `radarpipe datarec` dùng `IWR6843AOP_BP_RawADC_v2_candidate.cfg` khi không có `--cfg`
(từ 14/10/2026); `radarpipe collect` dùng `base_line.cfg`; `record`, `live` và
`calibrate` nhận file cfg qua `--cfg`; `scripts\hw_test_lit.py` thu bằng `base_line.cfg` khi không có `--cfg`.

| | `base_line.cfg` (baseline, mặc định) | `wave_bp.cfg` (WaveBP) |
|---|---|---|
| Slope của chirp (giá trị trong cfg) | 65 MHz/µs | 66.5 MHz/µs |
| Băng quét | 60.00–63.90 GHz (3.90 GHz) | 60.00–63.99 GHz (3.99 GHz) |
| Băng tần được lấy mẫu | 60.39–63.72 GHz (3.33 GHz) | 60.40–63.80 GHz (3.40 GHz) |
| Một bin cự ly | 4.50 cm | 4.40 cm |
| Cự ly tối đa | 11.53 m | 11.27 m |
| Tần số IF của ngực ở 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 177 / 200 / 222 kHz |
| `config_sha256` trong `meta.json` của buổi đo | `9935c165…` | `3e88fcf8…` |

Tâm băng được lấy mẫu và bước sóng: baseline 62.05 GHz, 4.831 mm; WaveBP 62.10 GHz, 4.827 mm (2.60 rad pha cho
mỗi mm dịch chuyển ở cả hai). Giống nhau ở cả hai cấu hình: 256 mẫu ở 5 Msps, idle 10 µs, ADC start 6 µs, ramp
end 60 µs, chu kỳ chirp 70 µs, 12 chirp mỗi frame (TX 1, 3, 2 x 4 vòng), 200 khung/giây, duty 16.8 %,
48 KB/frame, 9.8 MB/s, khoảng 590 MB/phút, RX gain 30 dB, HPF1 175 kHz, HPF2 350 kHz; ngực ở 0.40 / 0.45 / 0.50 m
rơi vào bin 9 / 10 / 11, cổng ngực 0.30–0.70 m là bin 7 đến 15.

Chạy cấu hình WaveBP:

```powershell
.\tools\RadarBPRecorder.bat --cfg configs\wave_bp.cfg                                # Recorder
& $py -X utf8 -m radarpipe record --cfg configs\wave_bp.cfg --frames 12000     # một bản ghi 60 s
& $py -X utf8 -m radarpipe live --cfg configs\wave_bp.cfg
& $py -X utf8 -m radarpipe calibrate --cfg configs\wave_bp.cfg --distance 0.45
& $py -X utf8 scripts\hw_test_lit.py --cfg wave_bp h1                          # --cfg đặt trước tên bài
```

`waveBP_configuration.txt` còn liệt kê phần xử lý tín hiệu (mục 4.2) và mô hình cùng cách huấn luyện (mục "MODEL
AND TRAINING"). Hai phần đó thuộc về code, không thuộc về cfg; thay đổi ngày 07/10/2026 chỉ tạo file cfg, hai phần
đó chưa được cài đặt (`src\radarpipe\bp\wavebp.py` và `wavebp_inputs.py` có ngày 01/10/2026).

Từng con số kèm nguồn: `docs/blueprint/01_radar_spec_and_parameter_register.md`. Đặc tả
`docs/SPEC_bp_3tx_200fps_lit.md` viết ngày 06/10/2026 cho slope 65 MHz/µs (file cfg khi đó tên
`bp_3tx_200fps_lit.cfg`); mục 1.2 của nó ghi quyết định ngày 07/10/2026, phụ lục 3.1–3.9 là bảng tham số của các
bài báo, mục 5 là sáu bài kiểm thử phần cứng H1–H6.

Lịch sử: các buổi đo ngày 05/10/2026 thu bằng chirp cũ (166 MHz/µs, 128 mẫu ở 6.25 Msps; file
`bp_3tx_200fps.cfg`). Ngày 06/10/2026 mặc định là `bp_3tx_200fps_lit.cfg` (slope 65 MHz/µs, 4.50 cm/bin); các
dòng lệnh của nó đúng bằng các dòng lệnh của `base_line.cfg` hôm nay; không có buổi đo nào thu bằng nó. Ngày
07/10/2026 năm file cfg cũ đã bị xóa khỏi `configs\` (chuyển vào Thùng rác): `bp_3tx_200fps.cfg` (chirp cũ),
`bp_3tx_200fps_lit.cfg`, `bp_3tx_500fps.cfg`, `pointcloud_3tx_10fps.cfg`, `vitals_1tx_20fps.cfg`; từ đó
`configs\` có `base_line.cfg` và `wave_bp.cfg`. Trong khoảng 16:00–16:30 cùng ngày `configs\` từng chỉ có một
file `base_line.cfg`, khi ấy mang slope 66.5 MHz/µs (băm file khi ấy `b3c8e717…`; nội dung đó nay là
`wave_bp.cfg`). `waveBP_configuration.txt` (bản v2, sửa ngày 08/10/2026) ghi file cfg của nó là
`configs/wave_bp.cfg` và mục C của nó là bản chép nguyên văn file đó. Dòng "cfg file" ở đầu
`baseline_configuration.txt` còn ghi theo trạng thái cũ (file cfg của nó đã bị xóa); các dòng lệnh ở mục C của
file đó đúng bằng các dòng lệnh của `base_line.cfg` hiện nay.

Baseline so với chirp cũ của các buổi đo ngày 05/10/2026 (`wave_bp.cfg` khác `base_line.cfg` ở các dòng của bảng
trên):

| | `base_line.cfg` | chirp cũ (các buổi đo 05/10/2026; không còn file cfg) |
|---|---|---|
| Slope, số mẫu, tốc độ ADC | 65 MHz/µs, 256 mẫu, 5 Msps | 166 MHz/µs, 128 mẫu, 6.25 Msps |
| Băng quét | 3.90 GHz (60.00–63.90 GHz) | 3.98 GHz (60.00–63.98 GHz) |
| Băng tần được lấy mẫu | 3.33 GHz (60.39–63.72 GHz) | 3.40 GHz (60.50–63.90 GHz) |
| Tâm băng được lấy mẫu, bước sóng | 62.05 GHz, 4.831 mm | 62.20 GHz, 4.820 mm |
| Một bin cự ly, số bin, cự ly tối đa | 4.50 cm, 256 bin, 11.53 m | 4.41 cm, 128 bin, 5.64 m |
| Chu kỳ chirp, duty | 70 µs, 16.8 % | 31 µs, 7.4 % |
| Dữ liệu | 48 KB/frame, 9.8 MB/s, khoảng 590 MB/phút | 24 KB/frame, 4.9 MB/s, khoảng 295 MB/phút |
| Tần số IF của ngực ở 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 443 / 498 / 554 kHz |
| `config_sha256` trong `meta.json` của buổi đo | `9935c165…` | `715ea60b…` |

- Khoảng cách radar–ngực: 40–50 cm, danh định 45 cm, đo bằng thước laser. Với cả ba chirp (baseline, WaveBP,
  chirp cũ), ngực ở 0.40 / 0.45 / 0.50 m rơi vào bin 9 / 10 / 11.
- Bốn buổi đo ngày 05/10/2026 thu bằng chirp cũ và được phát lại bằng `config_used.cfg` nằm trong chính thư mục
  buổi đo; phát lại không cần file nào trong `configs\`.
- Hiệu chuẩn bo mạch (`radarpipe calibrate`) thuộc về profile chirp lúc đo: thu bằng `base_line.cfg` thì hiệu
  chuẩn làm với `base_line.cfg`, thu bằng `wave_bp.cfg` thì làm với `wave_bp.cfg`; kết quả hiệu chuẩn làm với
  profile khác thuộc về profile đó. `calibration.json` là một file duy nhất cho cả hai cấu hình (các trường
  `range_bias_m`, `phase_deg`, `note`; không có trường nào ghi profile đã dùng để đo).
- `config_sha256` trong `meta.json` của buổi đo (Recorder) cho biết buổi đo thu bằng cấu hình nào. Ba giá trị đã
  biết:
  - `715ea60b4bc14772f4cc1f1b42f332d7317d0c3c3b5c25c7d31beff89faad2f8`: chirp cũ, bốn buổi đo ngày 05/10/2026;
  - `9935c165521ff091abaf45de783085bebd9d1b4ca834d1fdabae6a603de1258d`: `base_line.cfg` (baseline; cũng là
    giá trị của `bp_3tx_200fps_lit.cfg` ngày 06/10/2026, vì các dòng lệnh giống nhau);
  - `3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576`: `wave_bp.cfg` (WaveBP).

  Tính đến 07/10/2026 chưa có buổi đo nào thu bằng một trong hai cấu hình mới. Đây là băm của các dòng lệnh đã
  gửi cho radar (nội dung `config_used.cfg` với dấu xuống dòng LF; tệp trên đĩa dùng CRLF nên băm của chính tệp
  đó ra số khác), không phải băm của file trong `configs\` (băm của file `base_line.cfg` là `e5605a5b…`, của
  file `wave_bp.cfg` là `38fd1fc4…`). Buổi đo của các cấu hình khác nhau không được train chung
  (`train_RF-BP\train_quick.py` gặp hai cấu hình thì dừng trước khi train; với `--mix-configs` nó train chung
  nhưng không xuất mô hình), và mô hình train trên buổi đo của một cấu hình từ chối chạy trên buổi đo của cấu
  hình khác (`train_RF-BP` so `radar_cfg_sha256` của mô hình với `config_sha256` của phiên).
- Tính đến 07/10/2026 chưa chạy bài kiểm thử phần cứng nào (H1–H6 trong đặc tả) cho cấu hình nào trong hai cấu
  hình, và chưa có bản thu nào bằng `base_line.cfg` hay `wave_bp.cfg`: mất frame ở 9.8 MB/s, bão hòa ADC ở
  0.40 m, SNR của ngực so với chirp cũ đều chưa có số đo. IF của ngực ở 0.40–0.50 m (baseline 173–217 kHz,
  WaveBP 177–222 kHz) nằm dưới góc lọc HPF2 350 kHz; con số mất khoảng 2.6 dB (slide 3.5) là ước tính cho IF
  173–217 kHz của baseline, chưa đo; chưa tính lại cho IF của WaveBP.
- Sáu bài kiểm thử phần cứng đó chạy bằng `scripts\hw_test_lit.py` (radar và DCA1000 đã cắm, `radarpipe check`
  đạt, không mở Recorder), từng bài một. Tùy chọn `--cfg base_line|wave_bp` (mặc định `base_line`) đặt trước tên
  bài và chọn cấu hình được thu. Mỗi bài in con số, ghi `results\cfg_lit\<cfg>\<bài>_<giờ>.json` và lưu bản thu ở
  `recordings\cfg_lit\<cfg>\` (`<cfg>` là `base_line` hoặc `wave_bp`), nên kết quả của hai cấu hình nằm riêng:

  ```powershell
  $env:PYTHONPATH = "src"
  & $py -X utf8 scripts\hw_test_lit.py h1                    # khởi động 5 lần
  & $py -X utf8 scripts\hw_test_lit.py h2                    # mất frame: 3 lần x 60 s (1,8 GB)
  & $py -X utf8 scripts\hw_test_lit.py h3 --distance 0.45    # tấm kim loại / gương góc, khoảng cách đo bằng laser
  & $py -X utf8 scripts\hw_test_lit.py h4                    # người ngồi ở 0,40 m; 30 dB rồi 40 dB
  & $py -X utf8 scripts\hw_test_lit.py h5 --pr 72            # cùng người ở 0,45 m: chirp cũ, cfg đang thử, cũ, cfg đang thử
  & $py -X utf8 scripts\hw_test_lit.py h6 --distance 1.00    # hiệu chuẩn bo mạch, ghi calibration.json
  & $py -X utf8 scripts\hw_test_lit.py report                # bảng báo cáo theo mục 6 của đặc tả
  & $py -X utf8 scripts\hw_test_lit.py --cfg wave_bp h1      # cùng các bài đó cho wave_bp.cfg
  & $py -X utf8 scripts\hw_test_lit.py --cfg wave_bp report  # bảng báo cáo của wave_bp.cfg
  ```

  Bài H5 so sánh A/B với chirp cũ: kịch bản dựng chirp cũ trong bộ nhớ từ cfg đang thử (thay dòng `profileCfg`
  bằng `profileCfg 0 60 7 3 24 0 0 166 1 128 6250 0 0 158`); không có file cfg nào của chirp cũ.
  Bài H2 đo vòng thu của chính kịch bản này. Muốn xem số khung mất của một buổi thu bằng Recorder thì chạy
  `h2 --replay <thư mục buổi đo>`. Không qua H2 thì chưa thu người (đặc tả).

## Chuẩn bị phần cứng (đã kiểm chứng)

- Radar chạy firmware **xWR68xx MMW Demo** (demo gốc; có lệnh `lvdsStreamCfg`). Firmware vital-signs của TI
  **không** xuất ADC ra LVDS.
- Công tắc bo đỏ (AOP Rev G): **S1.1, S1.3, S1.4, S2.1, S3 = OFF** (Functional mode, UART ra COM CP2105).
- DCA1000: SW3 = DC_JACK5V_IN (nguồn 5 V/3 A), SW2.5 = SW_CONFIG, SW2.6 = phía không có chữ (GND).
- PC: IP `192.168.33.30/24` trên card Ethernet; mạng Ethernet phải là **Private** và cho phép UDP từ
  `192.168.33.180` vào cổng 4096/4098 (DCA1000 trả lời từ cổng nguồn 1024, profile Public chặn).
  Sau khi rút/cắm cáp mạng Windows có thể đưa về Public: `Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private` (Admin).

## Config Verify: radar có thật sự chạy cfg đã gửi không? (`apps\config_check\CfgVerify.bat`)

Bằng chứng lấy từ firmware và từ code của TI, không lấy từ phép tính của radarpipe. Chỉ cần radar cắm USB
(COM4/COM5), không cần DCA1000. Đóng Recorder, Data Recorder và các tool TI trước khi chạy.

**Bảng "Lệnh PC gửi ↔ phản hồi của mạch"** (tab đầu tiên): nút *Gửi cfg xuống mạch* gửi cfg bằng đúng code của
Recorder (`RadarCLI.send_config`) và hiện từng lệnh, số byte, câu trả lời của mạch trên COM4 và thời gian. Ô *Gửi lệnh*
gửi một lệnh tay (`version`, `queryDemoStatus`, ...). Mạch trả lời mọi lệnh: `Done` (nhận), `not recognized`
(sai tên lệnh), `Error: Invalid usage` (sai số tham số). Giá trị vật lý được kiểm tra khi `sensorStart` cấu hình
phần RF: nút *Thử tham số sai* gửi frame 0,5 ms (ngắn hơn 12 chirp) và tần số 50 GHz; cả hai được nhận từng dòng
nhưng `sensorStart` trả `Error -1`, tức là mạch có đọc và kiểm tra con số (đã đo 14/12/2026). Ở 200 frame/s, sau
`sensorStart` CLI không trả lời nữa vì firmware bận xử lý (~7 ms/frame); dòng ADC vẫn chạy.

1. **Phân tích cfg**: tính từ các con số trong cfg: frame rate (`frameCfg`, trường thứ 5 = chu kỳ ms),
   thời gian chirp, tốc độ dữ liệu LVDS, và kiểm tra giới hạn chip / SDK (`scripts/cfg_limits.py`).
2. **So với code TI**: chạy chính hàm `UARTParser.sendCfg` của TI Industrial Visualizer
   (`C:\ti\radar_toolbox_*\...\common\gui_parser.py`, đọc lúc chạy, không chép) trên cùng file cfg, rồi so từng byte
   với những gì `RadarCLI.send_config` của radarpipe ghi ra. Với v2, wave_bp và base_line, hai bên giống hệt nhau.
3. **Gửi cfg + đo trên radar**: gửi bằng `RadarCLI.send_config` (đúng code Recorder dùng), ghi lại câu trả lời
   của firmware cho từng lệnh, rồi đọc header frame mà MMW Demo 03.06 ghi ra COM5 (921600 baud) mỗi frame,
   kể cả khi `guiMonitor` tắt hết. Header có `frameNumber` (đếm ngắt frame-start của RF) và `timeCpuCycles`
   (bộ đếm chu kỳ của R4F 200 MHz). Chu kỳ frame vì thế đo bằng **đồng hồ của chip**. PASS khi lệch khỏi cfg
   không quá 0,5 %.
4. **TI Industrial Visualizer**: mở tool của TI (xWR6843, x843 Out of Box Demo, "Start without Send
   Configuration") để đọc radar mà chương trình vừa cấu hình.

Kết quả lưu ở `verify\<ngày_giờ>_<cfg>\`: `report.txt`, `cli_transcript.txt`, `commands_sent.cfg`, `frames.csv`
và `uart_data.bin` (dữ liệu thô của COM5).

```
apps\config_check\CfgVerify.bat --no-window --cfg configs\wave_bp.cfg --seconds 30
```

## Reset khi radar / DCA1000 không chạy

```powershell
& $py -X utf8 -m radarpipe reset --check          # tắt tiến trình chiếm cổng, reset FPGA + radar, kiểm tra
& $py -X utf8 -m radarpipe reset --admin --check  # như trên; nếu mạng Public thì bật UAC chạy scripts\reset_admin.ps1
```
Sửa vĩnh viễn lỗi "mạng về Public sau mỗi lần cắm lại" (chạy **một lần**, cần Admin; `-Undo` để hoàn tác):
`powershell -ExecutionPolicy Bypass -File scripts\make_unidentified_private.ps1`

## Cài đặt / chạy

```powershell
cd D:\MMWAVE\blood_pressure_source\trial_v1
$env:PYTHONPATH = "src"                       # hoặc: pip install -e .
$py = "D:\miniconda\envs\ncs2\python.exe"

& $py -X utf8 -m radarpipe check --reset-test                     # kiểm tra toàn bộ kết nối
& $py -X utf8 -m radarpipe record --cfg configs\base_line.cfg --frames 12000   # 60 s ở 200 khung/giây, khoảng 590 MB
& $py -X utf8 -m radarpipe process recordings\<tên> --pipeline vitals --range-min 0.3 --range-max 1.2
& $py -X utf8 -m radarpipe process recordings\<tên> --pipeline pointcloud
& $py -X utf8 -m radarpipe export recordings\<tên> --adc-csv adc.csv
```

Hai pipeline `pointcloud` và `vitals` vẫn xử lý bản ghi đã có (`radarpipe process <bản ghi> --pipeline ...`);
bản ghi nào cũng mang `config_used.cfg` của chính nó. Hai file cfg trước đây dùng để thu riêng cho hai pipeline này
(3 TX, 96 chirp/frame, 10 fps và 1 TX, 16 chirp/frame, 20 fps) đã bị xóa ngày 07/10/2026; bộ test dựng hai cấu
hình đó trong bộ nhớ (`tests/synthetic.py`). Chưa có bản thu nào bằng `base_line.cfg` hay `wave_bp.cfg`, nên chưa
có kết quả của hai pipeline này trên dữ liệu của hai cấu hình đó.

Đo nhịp thở/tim: ngồi yên, ngực hướng vào radar, cách 0.4–0.5 m, thu **60 s** (với `base_line.cfg` hay
`wave_bp.cfg`, đều 200 khung/giây: `--frames 12000`). Pipeline `vitals` mặc định chỉ tìm ngực trong 0.30–0.70 m (từ 06/10/2026; trước đó
0.3–1.5 m); ngồi xa hơn thì chạy `process` với `--range-max`.

## Pipeline và hình của từng bước

| # | pointcloud | vitals |
|---|---|---|
| 1 | ADC thô: I/Q một chirp, phân bố giá trị (kiểm tra bão hoà) | như bên trái |
| 2 | Range FFT: range profile | như bên trái |
| 3 | Range–time map | như bên trái |
| 4 | Loại nhiễu tĩnh (trừ trung bình theo từng TX) | Chọn bin ngực (biến thiên theo thời gian lớn nhất) |
| 5 | Range–Doppler map | Tín hiệu phức I/Q + pha trước/sau unwrap |
| 6 | CFAR 2D + số điểm mỗi frame | Dịch chuyển ngực (mm) |
| 7 | Range–azimuth map (mảng ảo AOP) | Thành phần thở / tim sau lọc |
| 8 | Point cloud (nhìn trên, nhìn ngang) | Phổ + nhịp thở/tim + độ tin cậy |

Kết quả số: `points.csv` (pointcloud) hoặc `vitals.csv` (vitals), cùng `summary.json`.

## Thêm một bước mới

Viết hàm xử lý thuần trong `dsp/`, một hàm vẽ trong `viz/plots.py`, rồi khai báo một `Stage` và chèn vào
danh sách pipeline trong `pipeline/stages.py`:

```python
def _my_step(ctx) -> dict:                 # chỉ đọc ctx, trả về khoá mới
    return {"my_output": my_dsp_function(ctx["range_cube"])}

MY_STAGE = Stage("my_step", "Mô tả", _my_step, plots.my_step, lambda c: {"scalar": ...})
VITALS = [*VITALS, MY_STAGE]               # hoặc tạo pipeline mới trong PIPELINES
```

## Định dạng bản ghi

`recordings/<ngày_giờ>/` gồm `adc_data.bin` (luồng int16 LVDS như mmWave Studio / `readDCA1000`),
`config_used.cfg` (lệnh đã gửi, nguồn duy nhất cho mọi tham số) và `meta.json` (thống kê thu).
Bản ghi cũ trong `D:\MMWAVE\sdk_explore\raw_data` dùng cùng định dạng và xử lý được trực tiếp.

Thứ tự I/Q: demo đặt `adcbufCfg ... SampleSwap=1` (Q trước I); bộ giải mã tự đọc tham số này.

## Kiểm thử

```powershell
& $py -X utf8 -m unittest discover -s tests -t .
```

Test sinh tín hiệu FMCW giả lập (khoảng cách, vận tốc, góc, nhịp thở 15/phút, nhịp tim 72/phút), mã hoá đúng
định dạng DCA1000, rồi chạy trọn hai pipeline và so với đáp án.

## Giới hạn hiện tại

- Dấu trái/phải, lên/xuống của góc chưa hiệu chuẩn bằng vật chuẩn (corner reflector).
- Chưa bù pha Doppler cho TDM-MIMO khi tính góc của vật chạy nhanh.
- Chưa có loại đoạn nhiễu do cử động (motion gating) và ước lượng nhịp bằng tự tương quan.
- Huyết áp: xem mục dưới — code đã có, nhưng **mọi thuật toán đều cần số đo cuff để hiệu chuẩn / huấn luyện**.

## Kiến trúc và mẫu thiết kế

| Mẫu | Ở đâu | Mở rộng bằng cách |
|---|---|---|
| **Pipeline / Stage** (dữ liệu, không kế thừa) | `pipeline/stage.py`, `stages.py`, `pipeline/bp/` | viết 1 hàm `run(ctx) -> dict` + 1 hàm vẽ, chèn `Stage(...)` vào danh sách |
| **Registry** thuật toán | `pipeline.bp.ALGORITHMS` (mỗi `Algorithm` tự mang tham số mặc định) | thêm 1 `Algorithm(...)`; CLI, `bp-eval`, live tự thấy |
| **Strategy + Registry** ước lượng HA | `bp/estimators.py`, `@estimator("kind")` | thêm 1 hàm cho loại model mới; ESTIMATE/live không đổi |
| **Command registry** | `cli.py`, `@command(name, help, arguments)` | thêm 1 hàm lệnh; import nặng nằm trong lệnh nên `--help` tức thì |
| **Protocol** nguồn frame | `live/stream.FrameSource` (radar, replay, test double) | viết lớp có `config/queue/start/stop/finished` |
| **Memoisation** | `dsp/filters._butter` (thiết kế lọc), `pipeline/bp/front._channels_of` (range FFT theo file) | — |

Hiệu năng: range/Doppler FFT dùng `scipy.fft` đa luồng; giải mã + FFT theo khối 2000 frame (60 s × 500 Hz
không cần 1.5 GB RAM); chạy nhiều thuật toán trên cùng bản ghi chỉ giải mã 1 lần; WaveBP train trên GPU
(môi trường `radar-gpu`, torch CUDA — không đụng `ncs2`/OpenVINO).

Một chỗ cho mỗi việc: lọc/resample/đạo hàm ở `dsp/filters.py`; nhịp thở + tim ở
`dsp/vitals.breathing_and_heart` (pipeline vitals và live dùng chung); tín hiệu vị trí cơ thể ở
`dsp/slowtime.site_signal`; công suất chuyển động ở `dsp/slowtime.moving_power` (định vị offline và live). DSP tổng quát (kênh ảo, khử DC, pha → dịch chuyển, tính tuần hoàn) nằm ở `dsp/slowtime.py`; `bp/signal.py` chỉ re-export và giữ phần riêng của BP (Site, VMD, phổ tích phân). `live` không còn phụ thuộc gói `bp` cho DSP.

## Live 3D (thời gian thực)

```powershell
& $py -X utf8 -m radarpipe live --cfg configs\base_line.cfg                 # radar trực tiếp
& $py -X utf8 -m radarpipe live --cfg configs\base_line.cfg --save          # ... và lưu thành bản ghi
& $py -X utf8 -m radarpipe live --replay recordings\<tên>                   # phát lại bản ghi (không cần radar)
& $py -X utf8 -m radarpipe live --replay recordings\<tên> --headless        # in ra console mỗi giây
```

**Kiểm tra thiết bị:** `live --cfg` chạy `radarpipe check` trước (USB DCA1000, COM radar, Ethernet, DCA1000
trả lời). Có FAIL thì dừng, không mở cửa sổ (`--no-check` để bỏ qua). Khi đang chạy mà không có frame
quá 2 s (rút cáp, tắt nguồn) thì giao diện hiện **NO DATA**, xoá người/vitals/BP thay vì đứng hình ảnh cũ.

Cửa sổ PyQt5 + pyqtgraph (OpenGL): hộp phòng (`--room x0,x1,y0,y1,z0,z1`), radar ở gốc, vùng nhìn ±60°,
bảng bên phải: Presence (EMPTY / PRESENT in place / PRESENT walking), **Movement** (nhãn STILL / SLIGHT / MODERATE /
STRONG + mm/s), khoảng cách (bề mặt gần nhất và tâm cơ thể), góc, trái/phải, nhịp thở, nhịp tim, huyết áp. Dưới khung
3D: đồ thị **mức chuyển động 1 phút gần nhất** (trục log, có các đường ngưỡng) và công suất chuyển động theo range.
Khi Movement từ MODERATE trở lên, giao diện nhắc rằng vital signs và BP cần cơ thể yên. Tầm nhìn: ADC complex 1x dùng **cả N bin** → 0–11.5 m với `base_line.cfg` (256 bin; 0–11.3 m với `wave_bp.cfg`, cũng 256 bin; chirp cũ của các buổi đo 05/10/2026 có 128 bin: 0–5.6 m, trước đây cắt còn 2.8 m); `--range-max` mặc định 4 m.

Phát hiện + theo dõi người (`live/tracking.py`, ý tưởng từ TI people tracking, mmCounter, tổng quan clutter UWB):

| Bước | Cách làm | Vì sao |
|---|---|---|
| Nền | EMA ~1 s mỗi (kênh, bin), khởi tạo = **trung bình 1 s đầu** (không phát hiện trong lúc học) | người rời chỗ thì chỗ cũ mờ trong ~1 s; không có "bóng ma" chỗ khởi động |
| Điểm | CA-CFAR theo range trên \|x − nền\|², + ngưỡng trên trung vị `--snr-db`; đỉnh mạnh (≥ 15 dB trên ngưỡng) dùng thêm SO-CFAR để bàn tay trước ngực không bị ngực che; bỏ bin mà công suất hiện tại < nền (người vừa rời đi) | phản ứng ngay khi di chuyển, tách được tay và ngực |
| Khoảng cách | nội suy parabol quanh đỉnh (bin 4,5 cm với `base_line.cfg`, 4,4 cm với `wave_bp.cfg` và chirp cũ → ~1 cm); báo cả **bề mặt gần nhất** (đỉnh gần nhất trong 10 dB so với đỉnh mạnh nhất của cụm) lẫn tâm cơ thể; `--range-min` mặc định 0,05 m | lại gần 10–20 cm vẫn đọc đúng |
| Mức chuyển động | vận tốc RMS của bề mặt cơ thể (mm/s) trong 1 s gần nhất, từ pha của các bin quanh người; nếu cả người di chuyển > 0,25 m/s thì lấy tốc độ track. Mức: STILL < 6, SLIGHT < 20, MODERATE < 80, STRONG ≥ 80 mm/s (`tracking.MOTION_LEVELS`) | không phụ thuộc khoảng cách hay độ phản xạ; đo trên bản ghi thật: ngồi thở 2–4, cựa quậy 10–60, gõ phím 25–65 mm/s |
| Góc | thô từ cặp anten cùng TX, rồi tinh chỉnh bằng cả 12 phần tử ảo (`dsp/angle.array_direction`) | sai số nhiễu giảm một nửa trên dữ liệu giả lập |
| Cụm | DBSCAN (eps 0.5 m) | một người = nhiều bin |
| Track | Kalman vận tốc hằng (x, y), gating Mahalanobis, xác nhận 5/8 lần cập nhật, tốc độ ≤ 3 m/s, mất detection thì giảm tốc (không trôi) | bám người đi, lọc multipath chớp tắt |
| Xoá | mất detection > 1.2 s (hoặc nửa tuổi track nếu trẻ); người ngồi yên được giữ nếu bin có nhịp thở 0.1–0.6 Hz và track đã có ≥ 20 detection | rời đi thì biến mất nhanh, ngồi yên thì không mất |
| Sự kiện | công suất 9 cm đầu tăng > 6 dB = **chạm/che radar**; đa số phản xạ mạnh trải > 1 m cùng đổi = **radar bị xoay** → học lại nền | không còn bóng ma khắp phòng sau khi đụng radar |

Người chính (vitals/BP) = track có nhiều detection nhất từ khi sinh.
Code: `live/stream.py` (DCA1000 liên tục, ghép frame từ offset UDP / replay), `live/engine.py` (xử lý),
`live/viewer.py` (giao diện). Cần `pyqtgraph==0.13.3` + `PyOpenGL` (pyqtgraph 0.14 kéo numpy 2, làm hỏng OpenVINO).

Huyết áp trong live: nếu có `models/wavebp_erlangen.pt` thì tự chạy WaveBP mỗi 5 s trên 30 s gần nhất, hiện
SBP/DBP, trung vị các lần gần đây và dạng sóng HA dự đoán. `--cuff 120/80` = hiệu chuẩn 1 điểm bằng một lần
đo cuff lúc bắt đầu (khuyên dùng: model quần thể không cá nhân hoá được). Hình người là **minh hoạ** đặt tại vị
trí ngực đo được (đứng/ngồi suy từ độ cao so với sàn `--room ... z0`), radar không đo tư thế.

Giới hạn: radar thấy *chỗ đang chuyển động* (ngực, tay), không thấy hình dáng người; người đứng yên được
giữ nhờ nhịp thở, vật đứng yên thì không. Mặt trước/sau của bo mạch cho cùng một góc. Multipath qua vật
tĩnh mạnh có thể thoáng hiện "2 people" trong < 1 s.

## Hiệu chuẩn góc và khoảng cách (nên làm một lần sau khi ghim radar)

Hình học anten trong code khớp cấu hình của TI, nhưng mỗi bo có lệch pha riêng ở từng anten và một độ trễ cố
định theo range. Trên bo này, hai bản ghi chĩa thẳng vào người đều đọc azimuth −10° … −17° thay vì 0°: lệch hệ
thống, thuật toán không tự khử được. Quy trình giống `compRangeBiasAndRxChanPhase` của TI:

```powershell
# ngồi yên, ngực đúng giữa mặt anten, đo khoảng cách anten -> ngực bằng thước laser (ví dụ 0,45 m)
& $py -X utf8 -m radarpipe calibrate --cfg configs\base_line.cfg --distance 0.45
& $py -X utf8 -m radarpipe calibrate --clear        # bỏ hiệu chuẩn
```

Hiệu chuẩn thuộc về profile chirp lúc đo; với `base_line.cfg` và với `wave_bp.cfg` đều chưa làm tính đến
07/10/2026 (bài H6 trong `docs/SPEC_bp_3tx_200fps_lit.md`, mục tiêu là gương phản xạ góc).

Ghi `calibration.json` (bù pha 12 phần tử + độ lệch range); mọi lệnh sau đó tự nạp. Chỉ lưu khi mục tiêu đủ mạnh
(≥ 15 dB) và là một mặt phản xạ rõ (coherence ≥ 0,8). Dấu trái/phải và trên/dưới vẫn cần xác nhận bằng một lần
đứng lệch hẳn sang một bên.

## Hồ sơ TFDA (Đài Loan) và các biện pháp kiểm soát rủi ro

Phân loại dự kiến: **E.1130 非侵入式血壓測量系統, Class II**; mức rủi ro phần mềm **Moderate** (IEC 62304 Class B).
Hồ sơ phần mềm theo 醫療器材軟體確效指引 nằm ở `docs/tfda/` (bắt đầu từ `docs/tfda/README.md`). Trạng thái: phần
mềm **chưa đăng ký được**, chức năng huyết áp ở trạng thái `investigational`; các việc còn thiếu (thử nghiệm lâm
sàng ISO 81060-2, hệ thống chất lượng QSD / ISO 13485, IEC 60601-1 / -1-2, NCC LP0002...) ở `docs/tfda/15_gap_analysis.md`.

| Kiểm soát trong phần mềm | Lệnh / nơi cài đặt |
|---|---|
| BP chỉ hiện khi cơ thể yên, đúng vị trí cơ thể, còn tín hiệu, model chưa bị sửa | `live/engine._bp_invalid`, `integrity.py` |
| Toàn vẹn model (SHA-256 trong `models/manifest.json`; file bị sửa thì từ chối chạy) | `radarpipe model-register <file> --note ...` |
| Nhật ký kiểm toán chuỗi băm (`logs/audit-YYYYMMDD.jsonl`) | `radarpipe audit-verify <log>`; `live --subject <mã>`, `--no-audit` |
| Chỉ nhận gói UDP đúng định dạng từ DCA1000; model nạp ở chế độ chỉ đọc trọng số | `io/dca1000.read_data_packet`, `bp/estimators.load_model` |
| Thông báo "INVESTIGATIONAL - not for diagnosis" + phiên bản trên mọi màn hình | `labeling.py` |

| Công cụ kiểm định | Lệnh |
|---|---|
| Sinh lại SRS, phân tích nguy cơ, ma trận truy vết, kết quả test, SBOM (chạy cả bộ test) | `radarpipe dossier --out docs/tfda` |
| Chấm bản ghi thật theo số đo của người vận hành (khoảng cách, góc, mức chuyển động, nhịp tim/thở) | `radarpipe bench sheet.csv --out report.md` |
| Kiểm tra tập dữ liệu lâm sàng theo ISO 81060-2 rồi tính tiêu chí 1 và 2 | `radarpipe bp-validate pairs.csv` |

## Model huấn luyện trên dữ liệu công khai

| Script | Dữ liệu | Kết quả trên người chưa thấy (đánh giá chéo theo người) |
|---|---|---|
| `scripts/train_trccbp_public.py` | TRCCBP (31 người, UWB, cuff) | SBP MAE 11.0 vs 10.9 của "đoán trung bình" → **không học được gì về cá nhân** |
| `scripts/train_wavebp.py` | Erlangen phase 1 (30 người, 24 GHz, HA liên tục; I/Q six-port khử lệch bằng ellipse fit từ 2026-09-30, model hiện tại train trước đó → nên train lại `--fresh`) | chưa hiệu chuẩn: SBP MAE 16.8 vs 16.0 "đoán trung bình", DBP 11.2 vs 11.8; + offset từ cuff: 12.0 / 8.2 vs **11.2 / 8.3 khi chỉ lặp lại số cuff (B0)**; bám thay đổi trong người: SBP r −0.11, DBP r +0.30 → chưa hơn baseline |

Dataset tải về `D:\mmwave_blood_pressure\datasets` (`download.sh`, tải tiếp được khi đứt).

**Resume khi train WaveBP** (máy ngủ, tắt nhầm, lỗi): chạy lại *đúng lệnh cũ*, nó tiếp tục từ chỗ dừng.

```
models/wavebp_run/
  run.json      cấu hình của lần chạy (fold, epoch, stride...) — khác cấu hình thì bị từ chối, --fresh để làm lại
  fold<i>.ckpt  trạng thái train sau MỖI epoch: trọng số, Adam, lịch LR, RNG (lưu kiểu ghi-tạm-rồi-đổi-tên)
  fold<i>.npz   fold đã xong: dự đoán trên người test → lần sau bỏ qua cả fold
  final.ckpt    model cuối trên toàn bộ người
```
Loss thành NaN/Inf thì dừng ngay và báo (checkpoint cuối vẫn dùng được).

## Radar đang chĩa vào ngực hay cổ tay?

`bp/site_type.py`: 5 quy tắc vật lý (khoảng cách, biên độ nhịp thở, biên độ tim, tỉ số thở/tim, thời gian
lên dốc của nhịp), mỗi quy tắc cho điểm có dấu (+ ngực / − cổ tay), cộng lại → CHEST / WRIST / unknown kèm
độ tin cậy và bằng chứng. Chạy trong phần đầu chung của mọi pipeline BP (hình `site_type.png`) và trong app
live ("Radar is looking at"). Mỗi thuật toán khai báo vị trí của paper gốc (`bp-list` cột thứ 2); chạy sai
vị trí → cảnh báo, live tạm dừng HA. Thử trên bản ghi thật: ngực 98 % / 96 %; cổ tay giả lập 99 %.

| Vị trí | Thuật toán |
|---|---|
| ngực | bp-wavebp, bp-rfbp, bp-trccbp, bp-dualstage, bp-timing |
| cổ tay | bp-morphology (Vysotskaya, Singh, mmBP) |
| cả hai (PTT) | bp-ptt |

Code BP: `pipeline/bp/` (front.py, estimate.py, registry.py, ptt.py, morphology.py, timing.py, networks.py);

## Huyết áp (bp-*)

Tổng hợp từ 19 bài trong `D:\mmwave_blood_pressure\papers`. Quy trình chung:

```
ADC 200 Hz (base_line.cfg) -> range FFT -> 12 kênh ảo (3 TX x 4 RX)
  -> định vị người (năng lượng chuyển động theo range + hướng từ mảng ảo 12 phần tử)
  -> chọn bin cơ thể (tuần hoàn nhất trong dải nhịp tim, PolyPulse/airBP)
  -> gộp 12 kênh (eigenvector) -> khử DC bằng circle-fit (Taubin) -> dịch chuyển (mm)
  -> [nhánh riêng của từng thuật toán] -> đặc trưng / đầu vào mạng
  -> ESTIMATE: chỉ ra SBP/DBP khi có mô hình đã hiệu chuẩn cho đúng người đó
```

| Thuật toán | Paper | fs tối thiểu | Nhánh riêng | Mô hình |
|---|---|---|---|---|
| `bp-ptt` | PolyPulse 2026, Singh 2023 | 200 Hz | SCG ngực (đạo hàm bậc 2) + chân sóng mạch cổ tay (tiếp tuyến), tìm AO broad/refined (chỉ xét cửa sổ có đỉnh nằm trong và PTT ổn định) | mặc định DBP = a·PTT + b (PolyPulse); tuỳ chọn ln PTT, 1/PTT, 1/PTT², Poon-Zhang 1 điểm |
| `bp-morphology` | Vysotskaya 2023, Singh 2023, mmBP 2022 | 100 Hz | 0.75–5 Hz, tách nhịp chân-chân, SQI template r ≥ 0.8 | SUT, DT, SW/DW, diện tích nửa đỉnh, HR |
| `bp-timing` | CardiacDuration 2025 | 100 Hz | vận tốc 8–30 Hz → phổ tích phân 5–30 Hz → S1/S2 | thời gian tâm thu/tâm trương, PW25, HR |
| `bp-trccbp` | TRCCBP 2023 | 20 Hz | VMD K=7, nhịp đơn r > 0.6, pad 30 mẫu | CNN-GRU-attention |
| `bp-rfbp` | RF-BP 2024 | 100 Hz | cổng tĩnh ACF > 0.6, AMPD, SQI khoảng cách + PCA ≥ 0.8, cửa sổ ±4 s | CNN đa tỉ lệ + channel attention |
| `bp-dualstage` | DualStageBP 2025 | 100 Hz | 0.5–15 Hz, 150 Hz, cửa sổ 2 s + đạo hàm bậc 2 | ResNet + cross-fusion + Transformer |

Mô hình hồi quy: độ dốc học từ **thay đổi trong cùng một người** của các người khác, hệ số chặn lấy
từ lần đo cuff hiệu chuẩn của chính người đó. Mạng DL: huấn luyện leave-one-subject-out, cộng offset
hiệu chuẩn. Đánh giá (`bp/evaluate.py`): ISO 81060-2 tiêu chí 1 và 2, BHS, IEEE 1708, PTE (+ cờ đạt 0.85),
tracking r, và luôn so với baseline **B0** (lấy lại giá trị cuff hiệu chuẩn), **B1** (trung bình quần thể),
**B2** (hiệu chuẩn + HR); skill tính trên **cùng các lần đo** mà cả hai đều có. `bp_change`: chỉ các lần đo
lệch ≥ 10 mmHg so với trung bình hiệu chuẩn (sai số + tỉ lệ đoán đúng chiều tăng/giảm). Dưới 90 % độ phủ thì
các tiêu chí ghi "không áp dụng". Thuật toán chỉ có ý nghĩa khi thắng B0 và B2 sau khi huyết áp thay đổi.

Công thức của từng bài báo và nơi chúng nằm trong code: tab "Key formulas" của tài liệu
https://claude.ai/code/artifact/0385bd07-9d97-48c1-8ac2-58b96c86a477

### Quy trình thu dữ liệu để có số huyết áp

1. Máy đo huyết áp bắp tay đã được kiểm định. Mỗi lần đo cuff = một bản ghi radar 30–60 s:
   `radarpipe record --cfg configs\base_line.cfg --frames 12000` (60 s, 200 Hz, khoảng 590 MB).
   Cho `bp-ptt` đặt radar dưới cổ tay, nghiêng về ngực (bố trí PolyPulse); file cfg 500 khung/giây trước đây dùng
   cho bố trí này đã bị xóa ngày 07/10/2026, `bp-ptt` cần tối thiểu 200 Hz (bảng trên).
2. Ghi bảng `sessions.csv`:
   ```
   recording,subject,sbp,dbp,role,condition
   recordings/20261001_101500,S01,118,76,cal,rest
   recordings/20261001_102000,S01,131,83,test,handgrip
   ```
   `cal` = dùng để hiệu chuẩn (2 lần lúc nghỉ), `test` = chỉ để kiểm tra (sau gắng sức, hôm sau...).
   Nên ≥ 10 người, mỗi người ≥ 8 lần test, huyết áp thay đổi ≥ 20 mmHg.
3. `radarpipe bp-eval sessions.csv --algorithm bp-morphology` → `results/evaluation/<alg>/`
   (report.json, predictions.csv, evaluation.png).
4. `radarpipe bp-fit sessions.csv --algorithm bp-morphology --subject S01 --out models/S01.json`,
   rồi `radarpipe process <rec> --pipeline bp-morphology --bp-model models/S01.json`.

`radarpipe bp-list` liệt kê thuật toán. Thêm thuật toán mới: viết hàm vào `bp/`, khai báo các Stage
sau `FRONT` và kết thúc bằng `ESTIMATE` trong một module mới của `pipeline/bp/`, rồi `register(Algorithm(...))`.

### Giới hạn đã biết

- Radar demo treo khi mỗi frame < 4 vòng chirp; 200 Hz và 500 Hz với 4 vòng đã chạy được (0 byte mất) với
  chirp cũ 166 MHz/µs (4.9 MB/s và 12 MB/s; hai file cfg 200 và 500 khung/giây của chirp cũ đã bị xóa ngày
  07/10/2026). `base_line.cfg` và `wave_bp.cfg` (đều 9.8 MB/s) chưa chạy trên phần cứng tính đến 07/10/2026.
- Góc: hướng lấy từ cặp anten cùng TX (không phụ thuộc lệch pha TX chưa hiệu chuẩn); **phía +az là
  trái hay phải của bo mạch chưa xác nhận** — ngồi lệch hẳn một bên, ghi 10 s để xác định.
- Điểm mốc PTT có độ lệch cố định (~20 ms trên tín hiệu giả lập); hiệu chuẩn theo người loại bỏ được,
  thay đổi PTT được giữ đúng (test `TransitTrackingTest`).
- HSMM/U-Net của CardiacDuration cần ECG để huấn luyện; ở đây thay bằng quy tắc S1/S2 không giám sát.
- WaveBP (sóng huyết áp liên tục) và airBP (masked autoencoder) cần thiết bị đo huyết áp liên tục
  (CNAP/Finapres) — chưa triển khai.

## Radar BP Recorder (thu dữ liệu theo kế hoạch buổi đo)

Ứng dụng cửa sổ chạy một kế hoạch buổi đo: cột trái là các bước, radar ghi nền liên tục, tới bước
đo Omron thì bấm Space hai lần (số Omron ghi ra giấy, nhập sau khi kết thúc); mọi mốc gắn theo số khung radar. **Không ước lượng và không hiện
huyết áp.** Mã ở `src/radarpipe/recorder/` (plan, store, process, engine, system, explorer, app,
strings). Giao diện tiếng Anh; thêm `--lang vi` để dùng tiếng Việt.

```powershell
.\tools\RadarBPRecorder.bat                                   # hoặc bấm đúp file này (radar chạy cấu hình raw-ADC v2)
.\tools\RadarBPRecorder.bat --lang vi --h10 on                # tiếng Việt, nối đai Polar H10 khi mở cửa sổ
.\tools\RadarBPRecorder.bat --cfg configs\wave_bp.cfg         # radar chạy cấu hình WaveBP (slope 66.5 MHz/µs)
.\tools\RadarBPRecorder.bat --replay recordings\sessions\<tên>  # xem lại một buổi đo (theo config_used.cfg của buổi đó)
.\tools\RadarBPRecorder.bat --plan plan.csv --folder "{date}_{subject}_lan{n}"
.\apps\bp_5min\RadarBP5min.bat                                       # bản 5 phút: Omron 1 → radar 5 phút → Omron 2 (English; `--lang vi`: tiếng Việt)
.\apps\bp_9points\RadarB1.bat                                           # đợt 2, Protocol B1: 9 vị trí radar thứ tự ngẫu nhiên (English; `--lang vi`: tiếng Việt)
.\tools\RadarBPReview.bat                                     # xem lại buổi đo trên một trục thời gian, nhập / sửa số Omron
```

- **Đo Omron (từ 29/10/2026):** Space lần 1 = lúc bấm START trên Omron (`cuff_start`), Space lần 2 = lúc
  Omron hiện số (`cuff_end`); ghi số ra giấy, bước Omron kết thúc ngay. Nếu bước sau là bước radar thì radar
  **tự bắt đầu ghi đúng 5 giây sau Space lần 2** (`plan.CUFF_GUARD_S`, bằng `CUFF_GUARD_S` của
  `train_RF-BP/make_labels.py`; trên màn hình đếm 5-4-3-2-1), không cần bấm Space. Omron báo lỗi thì bấm R
  (đo lại) trước Space lần 2. Khi buổi đo kết thúc, trang "Nhập số Omron đã ghi trên giấy" hiện mỗi lần đo một
  dòng SYS / DIA / PR; bấm "Lưu số Omron". `bp_readings.csv` có dòng của mỗi lần đo ngay từ Space lần 2 (số để
  trống), lúc lưu thì điền số và cột `entered` (giờ nhập); khung của hai lần Space không đổi. Đóng cửa sổ khi còn
  lần đo chưa có số thì chương trình hỏi lại; số nhập sau được trong RadarBPReview. Cột `note` có `radar_hr=..`
  (nhịp tim radar lúc Omron có số). `meta.json`: `operator`, `omron_entry`, `omron_guard_s`. Cách cũ (gõ số ngay
  ở Space lần 2, radar chờ Space): `--omron-now`.
- **Bản 5 phút** (`apps\bp_5min\RadarBP5min.bat` = `--builtin 5min`, protocol `omron_radar5min_v1`): kiểm tra vị trí
  → Omron 1 → radar 5 phút → Omron 2. Không có bước nghỉ trước Omron 1. Ô "Người thu dữ liệu" ở trang thiết lập
  (nhớ tên lần trước; `--operator`) được ghi vào `session.json` và `meta.json`.
  Lưu ý cho `make_labels.py`: điểm giữa đoạn radar 5 phút cách thời điểm số đo của Omron 1 khoảng 175 s và của
  Omron 2 khoảng 170 s + thời gian chờ trước khi bấm START lần 2; `MAX_GAP_S` = 180 s, nên bấm START cho Omron 2
  trong vòng 10 giây sau khi radar dừng, nếu không đoạn radar chỉ còn nhãn một phía (tier B).
- **Protocol B1, đợt 2** (`apps\bp_9points\RadarB1.bat` = `--builtin b1 --out recordings/b1`, protocol
  `b1_nine_positions_v1`, báo cáo 23/11/2026): 9 vị trí radar X = 47.5 / 50 / 52.5 cm × Y = −5 / 0 / +5 cm
  (`plan.B1_POINTS`, Y dương = bên phải người được đo). Bấm Start là bốc thứ tự ngẫu nhiên của 9 vị trí
  (`plan.b1_order(seed)`; `meta.json` → `b1`: `seed`, `order`, `points_cm`). Không có bước nghỉ, không có kiểm tra
  vị trí. Mỗi vị trí: bước "Omron k" hiện lưới 9 điểm (đỏ: vị trí cần thu, xám: đã thu, trắng: chưa thu) → đặt radar
  lên điểm đỏ → Omron như bản 5 phút (Space, Space, radar tự chạy 5 s sau) → "Radar k · P<i>" 4 phút
  (`plan.B1_RADAR_S`). Sau vị trí thứ 9 là Omron 10: tổng 10 lần đo Omron, 19 bước. Danh sách kế hoạch bên trái chỉ
  hiện vị trí khi tới lượt (P? trước đó). Thời gian dời radar nằm giữa radar k và Omron k+1: dời nhanh (dưới ~40 s)
  để nhãn "sau" của đoạn radar k còn trong `MAX_GAP_S` = 180 s của `make_labels.py`.
- **RadarBPReview** (`radarpipe review`, `recorder/review.py`, `recorder/timeline.py`): danh sách buổi đo (buổi
  còn thiếu số Omron tô cam), thông tin người được đo / người thu / cấu hình / khung mất / H10, bảng các lần đo
  Omron (START, có số, thời điểm số đo = lúc có số − max(Space→Space, 40 s)/2 như `make_labels.py`, SYS / DIA /
  PR sửa được, độ trễ Omron → radar và radar → Omron), các đoạn radar kèm QC. Bên phải một trục thời gian (giây
  từ khung radar 0): dịch chuyển ngực; nhịp tim radar (cửa sổ 20 s mỗi 5 s), nhịp tim Polar H10 (đã trừ độ trễ
  báo nhịp 2,3 s) và PR Omron; SYS / DIA Omron tại thời điểm số đo; nhịp thở radar. Vùng cam = lần đo Omron,
  xám = 5 s chờ, xanh = đoạn radar. Phần radar tính một lần từ `adc_data.bin` rồi giữ ở
  `<buổi đo>/derived/review/timeline.npz`. Sửa số ở đây thì QC nhịp tim (`qc_segments.csv`) không tính lại.

- **Trước khi đo:** "Kiểm tra thiết bị" (USB, COM radar, Ethernet Private, DCA1000, và 3 giây khung
  radar thật: phải đủ khung, 0 byte thiếu). "Đặt mạng Private" chạy lệnh
  `Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private` qua hộp thoại UAC,
  dùng sau mỗi lần cắm lại cáp. "Reset thiết bị" = `radarpipe reset` rồi kiểm tra lại.
  "Boost 100%" cấm nạp driver Network Boost của Lenovo (`sc config FBNetFilter start= disabled`,
  rồi `sc stop`) và thử lại luồng dữ liệu. "Tắt gộp gói UDP" chạy `netsh int udp set global uro=disabled`.
  Ba nút này nằm ở hàng "Windows (quyền Admin)" và đều hỏi quyền qua hộp thoại UAC.
- **Kiểm tra vị trí (bước 1 "Position" của các kế hoạch có sẵn):** sau khi bấm F5, radar chạy và màn
  hình hiện ba con số đo trực tiếp: khoảng cách tới ngực (phải trong 40–50 cm), góc ngang và góc dọc
  của ngực so với hướng thẳng trước radar (mỗi góc phải trong ±3°). Số xanh là đạt, đỏ là chưa. Cả ba
  xanh liên tục 3 giây thì nút "Begin (Space)" mới bấm được và kế hoạch đo mới bắt đầu (bước Nghỉ).
  Radar ngừng gửi dữ liệu quá 1,5 giây thì màn hình về "chưa thấy ngực" và Space không qua được;
  đang tạm dừng (Pause) thì Space và Skip không có tác dụng.
  Giới hạn đổi bằng `--distance-cm 40 50` (tính bằng cm, trong 30–70 cm, hai số cách nhau ít nhất 2 cm)
  và `--angle-deg 3` (0,5–90°); số không hợp lệ thì chương trình báo và không mở. `--no-position` bỏ bước này. Kế hoạch đọc
  từ `--plan` chỉ có bước này khi tệp có dòng kiểu `position`; `quick_test_demo` không có bước này.
  - Góc chỉ được tính khi bo radar đã có **mốc 0**. Bo chưa có mốc thì hai số góc hiện màu vàng: đặt
    radar vuông góc với ngực (kiểm bằng thước), bấm "Set as straight ahead" và xác nhận; hướng đang đo
    được lưu làm 0° vào `calibration.json` và dùng cho các buổi sau (tệp này mọi lệnh `radarpipe`
    chạy từ thư mục này đều nạp; bấm lần nữa thì mốc cũ bị thay, không giữ bản cũ). Nút này bấm được
    bất cứ lúc nào đang thấy ngực; đã bấm mà chưa kịp lấy mốc trước khi rời bước này thì bỏ, không lấy
    ở bước sau. Phần mềm không tự biết radar đã vuông góc thật hay chưa lúc đặt mốc.
  - Góc là hướng của phần ngực đang chuyển động, tính trên 5 giây gần nhất. Chạy lại đúng đoạn mã này
    trên phiên 20261005_Manh_lan1 (chirp cũ; mốc 0 đặt ở giây thứ 10 của từng đoạn, 6 đoạn): sau khi đặt
    mốc, số góc vẫn dao động (độ lệch chuẩn 1,5–3,9° ở các đoạn ngồi yên), hai góc cùng nằm trong ±3°
    6–70 % thời gian tùy đoạn, cả ba số xanh 0–47 %; nút Begin bấm được sau 6–96 giây ở 4 đoạn, không
    lần nào ở 2 đoạn (một đoạn người ngồi ở 55 cm, một đoạn người đổi chỗ sau khi đặt mốc). Chưa thử
    trên radar thật, và chưa có phiên nào thu bằng `base_line.cfg` hay `wave_bp.cfg`.
  - "Skip" ở bước này: nếu cả ba số đang đạt thì giống Space; nếu chưa đạt thì hỏi lại "vẫn bắt đầu
    đo?" kèm lý do, đồng ý thì `events.csv` ghi `position_override`.
    Qua bước bình thường thì ghi `position_ok`. `meta.json` có mục `position` (số đo lúc bắt đầu, đạt
    hay không), `session.json` có `position_limits`. Radar đã ghi nền từ bước này.
  - Khoảng cách đọc ở một đỉnh chuyển động trong 0,30–0,70 m (ngực chỉ được tìm trong khoảng này): đỉnh
    mạnh nhất trong ±18 cm quanh ô ngực đang theo dõi; khi người đã rời vùng đó thì lấy đỉnh mạnh gần
    radar nhất. Nội suy trong ô cự ly (4,5 cm với `base_line.cfg`, 4,4 cm với `wave_bp.cfg`), tính trên 2 giây
    gần nhất, nên số đổi theo trong khoảng 2 giây
    sau khi người dịch chỗ. Số hiện ra làm tròn 0,1 cm và được so với giới hạn đúng như số hiện ra.
    Không có gì chuyển động mạnh hơn nền 10 dB (không có người) thì màn hình báo "chưa thấy ngực" và
    nút đặt mốc 0 không bấm được.
  - Cảnh báo "khoảng cách" không bật trong bước này. Sau bước này nó so tâm ô ngực đang theo dõi với
    tâm ô ngực lúc qua bước (lệch quá 5 cm thì báo); không có bước này thì so với số gõ tay.
- **Màn hình thu chỉ có con số** (mức ADC, khung mất, range bin, chuyển động ngực, nhịp). Hình của
  từng bước xử lý nằm ở cửa sổ **Pipeline explorer (F7)**, 7 bước: Raw ADC, Range FFT, Target
  selection, Phase / I-Q, Chest displacement, Vital signs, BP estimation (bước 7 không ước lượng,
  chỉ liệt kê số Omron). Chỉ bước đang mở mới được tính và vẽ; đóng cửa sổ thì không tốn CPU.
  Ngực được theo dõi ở bước kiểm tra vị trí, bước thu radar và bước đo Omron (ở bước nghỉ các ô số
  hiện "--"). Chữ giải thích trong cửa sổ này lấy số từ cfg của buổi đang xem (số mẫu, cm mỗi ô, bước sóng).
- **Kết thúc buổi đo:** nút "End session (F8)" có ở mọi bước. Khi hết kế hoạch, màn hình hiện
  "End and save the session" và "Keep recording"; nếu không bấm gì thì sau 30 giây radar tự dừng
  và buổi đo tự lưu (dòng `auto_end` trong `events.csv`).
- **Có người hoặc vật khác trong vùng đo** (`process.Processor._watch`): người đo là vật chuyển
  động mạnh *gần nhất* trong 0,30–0,70 m (`process.GATE_M`, ghi vào `meta.json` ở mục
  `chest_gate_m`; trước 06/10/2026 là 0,2–1,5 m) và được giữ nguyên chừng nào còn ở đó. Một vật khác chuyển
  động ngoài ±18 cm quanh ngực, mạnh từ −6 dB so với người đo trở lên, và không "cùng nhịp" với
  người đo (tương quan dưới 0,7; ảnh phản xạ của chính người đo thì cùng nhịp) bị báo sau 1 giây:
  dải đỏ trên màn hình trong các bước thu radar, ô "Others in range", và hai dòng
  `intruder_start` / `intruder_end` kèm số khung trong `events.csv` (ghi cả ở bước đo Omron).
  Chỉ cảnh báo và đánh dấu, không lọc hay bỏ dữ liệu. Ngưỡng mới chỉnh trên một buổi thật
  (20261005_Manh_lan1) không có nhãn đúng/sai, cần thử thêm bằng cách cho người đi vào vùng đo.
- **Phím:** F5 bắt đầu · Space làm việc của bước · Enter lưu số Omron (chỉ với `--omron-now`) · R đo lại · → bỏ qua ·
  ← lùi lại · P tạm dừng · F6 ghi chú · F7 pipeline explorer · F8 kết thúc · Ctrl+O mở bản ghi.
  Ba nút Lùi lại / Tạm dừng / Bỏ qua có sẵn dưới mọi bước.
- **Thư mục buổi đo** `recordings\sessions\<tên theo mẫu>`: `adc_data.bin`, `config_used.cfg`,
  `meta.json` (ba file này là một bản ghi radarpipe thường), `frame_clock.csv`, `frame_times.f64`,
  `session.json`, `plan.csv`, `steps.csv`, `events.csv`, `bp_readings.csv`, và `h10/` khi có đai Polar
  H10. Mẫu tên: `{date}` `{time}` `{subject}` `{n}` (lần thứ mấy, tự tăng).
- **Đồng hồ khung radar** (giống Data Recorder, từ 29/10/2026): `frame_clock.csv` ghi cho mỗi khung đồng
  hồ PC (`time.perf_counter()`) lúc gói UDP đầu tiên của khung tới; `meta.json` mục `frame_clock` là
  đường khớp (giờ PC của khung 0, chu kỳ khung đo bằng đồng hồ PC). `frame_times.f64` vẫn được ghi cho
  các chương trình đọc cũ, nhưng đó là `time.time()` lúc ghi đĩa (bước 15,6 ms trên Windows), đừng dùng
  để đồng bộ với thiết bị khác. Buổi đo thu trước ngày này không có `frame_clock.csv`.
- **Đai Polar H10** (giống Data Recorder): hàng "Polar H10 belt" ở trang thiết lập có nút
  "Connect + check H10" (nối Bluetooth, rồi kiểm tra 10 giây gói nhịp tim) và "Disconnect H10". Đang nối
  thì buổi đo có `h10/` (gói nhịp tim của đai, cùng đồng hồ PC với `frame_clock.csv`); vài giây sau khi
  kết thúc thì có thêm `h10/hr.csv` và `h10/sync.json`. Thanh trên cùng hiện nhịp tim **của đai**, không
  phải radar đo. Buổi đo không chờ đai và không bị từ chối vì đai; các dòng về đai nằm trong
  `events.csv` (loại `h10`), `meta.json` mục `h10`. `--h10 on|off|last` (mặc định `last`: như lúc đóng
  cửa sổ lần trước). Chưa thử với đai thật trong BP Recorder.
- **Đọc bằng Python:** `from radarpipe.recorder import load_session; s = load_session(path)` rồi
  `s.readings`, `s.events`, `s.steps`, `s.adc(start, stop)` (ADC `[frame, chirp, rx, sample]`).
- **Nếu bài thử luồng dữ liệu trượt mà vẫn nhận được một phần khung** (đo ngày 05/10/2026, lệnh
  `radarpipe record` cũ cũng mất như vậy): mỗi giây đồng hồ chương trình nhận được đúng 1 MiB dữ
  liệu radar (1 048 190, 1 039 394, 1 056 986 byte ở các giây liên tiếp) rồi bị chặn tới giây sau,
  trong khi radar gửi 4,9 MB/giây (chirp cũ của ngày 05/10/2026; `base_line.cfg` và `wave_bp.cfg` gửi
  9,8 MB/giây). Tầng IP của Windows nhận đủ gói, socket UDP chỉ được một phần tư
  và không có lỗi UDP nào được đếm, tức là một bộ lọc ở giữa bỏ gói. Bộ lọc duy nhất như vậy đang
  chạy là `FBNetFilter`, driver của **Lenovo Vantage > Legion Edge > Network Boost** (đang bật, danh
  sách ưu tiên: Edge, LINE, TeamViewer, Steam). Cách sửa: tắt Network Boost trong Lenovo Vantage,
  hoặc bấm "Boost 100%". Đã loại trừ: tắt gộp gói UDP (URO) không đổi gì; bộ lọc của
  ExpressVPN nằm dưới tầng IP nên không phải chỗ mất gói. Bản ghi có byte thiếu không dùng được.

Ghi công và giấy phép: xem `NOTICE`.
