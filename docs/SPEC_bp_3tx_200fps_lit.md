# SPEC: Cấu hình radar chuẩn theo tài liệu (`bp_3tx_200fps_lit.cfg`)

06/10/2026 · Dành cho agent sửa code `trial_v1` · Người quyết định: Bui Duc Nhan

Người dùng đã chốt dùng profile chirp mà phần lớn bài báo đo BP bằng radar ở ngực đều dùng: slope 65 MHz/µs, 256 mẫu ở 5 Msps. Khoảng cách radar–ngực cũng đã chốt là 40–50 cm (danh định 45 cm). Đây là quyết định đã chốt, không mở lại.

Việc của bạn là áp cấu hình này vào code và tài liệu, rồi kiểm chứng trên phần cứng. Toàn bộ giá trị tham số nằm ở §2 và phụ lục §8.

## 0. Việc cần làm

1. Tạo `configs/bp_3tx_200fps_lit.cfg` với nội dung **chép nguyên văn** từ §2.
2. Đổi cfg mặc định sang file mới ở các chỗ nêu trong §4.1.
3. Sửa các chỗ còn giả định 4.4 cm/bin hoặc cổng 0.2–1.5 m (§4.2).
4. Thêm unit test kiểm các giá trị suy ra ở §3 (§5, T1–T3).
5. Chạy kiểm thử phần cứng (§5, H1–H6) và báo cáo theo mẫu ở §6.
6. Cập nhật tài liệu (§4.3).

Những việc **không được làm** nằm ở §7.

## 1. Thay đổi so với `bp_3tx_200fps.cfg` cũ

Chỉ dòng `profileCfg` thay đổi. Các lệnh khác giữ nguyên.

| profileCfg field | Ý nghĩa | Cũ | Mới |
|---|---|---|---|
| 1 | profileId | 0 | 0 |
| 2 | startFreq (GHz) | 60 | 60 |
| 3 | idleTime (µs) | 7 | **10** |
| 4 | adcStartTime (µs) | 3 | **6** |
| 5 | rampEndTime (µs) | 24 | **60** |
| 6 | txOutPower back-off | 0 | 0 |
| 7 | txPhaseShifter | 0 | 0 |
| 8 | freqSlope (MHz/µs) | 166 | **65** |
| 9 | txStartTime (µs) | 1 | 1 |
| 10 | numAdcSamples | 128 | **256** |
| 11 | digOutSampleRate (ksps) | 6250 | **5000** |
| 12 | hpfCornerFreq1 (0 = 175 kHz) | 0 | 0 |
| 13 | hpfCornerFreq2 (0 = 350 kHz) | 0 | 0 |
| 14 | rxGain (158 = 30 dB) | 158 | 158 |

Hệ quả của thay đổi:

| Đại lượng | Cũ | Mới |
|---|---|---|
| Cửa sổ ADC | 20.48 µs | 51.2 µs |
| Băng thông được lấy mẫu | 3.40 GHz | 3.33 GHz |
| Độ phân giải cự ly | 4.41 cm/bin | 4.50 cm/bin |
| Cự ly tối đa | 5.6 m | 11.5 m |
| Tâm băng lấy mẫu / λ | 62.20 GHz / 4.820 mm | 62.05 GHz / 4.831 mm |
| IF của ngực ở 0.40 / 0.45 / 0.50 m | 443 / 498 / 554 kHz | 173 / 195 / 217 kHz |
| Chu kỳ chirp / duty | 31 µs / 7.4 % | 70 µs / 16.8 % |
| Dữ liệu | 24 KB/frame, 4.9 MB/s | 48 KB/frame, 9.8 MB/s |

**Hai điểm cần chú ý:**

- **IF của ngực nay nằm dưới góc HPF2 (350 kHz),** nên tín hiệu ngực bị suy giảm nhiều hơn cfg cũ. Mức mất SNR thực tế **chưa đo**. Con số ≈ 2.6 dB trong bảng 3.5 chỉ là ước tính. Bài H5 sẽ đo con số thật.
- **Dữ liệu gấp đôi.** Phiên `Nhan_lan1` đã mất khoảng 80 % frame ngay với cfg cũ. Vì vậy bài H2 (mất frame) là điều kiện bắt buộc trước khi thu dữ liệu thật.

### 1.1 Quyết định 07/10/2026: giữ băng quét 3.9 GHz, không đẩy lên 4.0 GHz

Người quyết định: Bui Duc Nhan. Cfg ở §2 giữ nguyên: băng quét 3.9 GHz (60.0–63.9 GHz), băng được lấy mẫu 3.33 GHz, độ phân giải cự ly 4.50 cm/bin. Không đổi giá trị nào.

Chip cho phép quét tối đa 4.0 GHz (60–64 GHz). Ba cách đưa băng quét lên sát 4.0 GHz đã được tính (với dốc thực sau khi chip làm tròn mã dốc):

| Cách | Đổi trong `profileCfg` | Băng quét | Băng được lấy mẫu | Độ phân giải cự ly |
|---|---|---|---|---|
| Hiện tại (giữ) | – | 3.900 GHz (hết ở 63.900 GHz) | 3.328 GHz | 4.504 cm/bin |
| A: kéo dài dốc | rampEndTime 60 → 61.5 µs | 3.997 GHz (hết ở 63.997 GHz) | 3.328 GHz | 4.504 cm/bin |
| B: tăng dốc | freqSlope 65 → 66.63 MHz/µs | 3.998 GHz (hết ở 63.998 GHz) | 3.411 GHz | 4.394 cm/bin (nhỏ đi 2.4 %) |
| C: tăng dốc và rút ngắn dốc | freqSlope 65 → 68.6 MHz/µs, rampEndTime 60 → 58.3 µs | 3.998 GHz (hết ở 63.998 GHz) | 3.511 GHz | 4.269 cm/bin (nhỏ đi 5.2 %) |

Lý do không đẩy lên 4.0 GHz:

- **Cách A không làm dữ liệu tốt hơn.** ADC vẫn chỉ lấy mẫu 51.2 µs, nên băng được lấy mẫu, độ phân giải cự ly và kích thước dữ liệu giữ nguyên; radar chỉ quét thêm 1.5 µs mà không lấy mẫu.
- **Cách B và C chỉ làm ô cự ly nhỏ đi tối đa khoảng 5 %** (2.4 % và 5.2 %), nhưng phải rời dốc 65 MHz/µs (giá trị chung của các bài báo, bảng 3.1) và chạy sát mép 64 GHz: sweep dừng cách 64 GHz dưới 3 MHz, trong khi cfg hiện tại cách 100 MHz (cfg cũ cách 16 MHz).
- Băng **được lấy mẫu** không thể đạt 4.0 GHz với bất kỳ cách nào: ADC phải bỏ đoạn đầu dốc (adcStartTime) và một đoạn cuối dốc.

### 1.2 Quyết định 07/10/2026 (chiều): hai cấu hình radar, `configs/base_line.cfg` và `configs/wave_bp.cfg`

Người quyết định: Bui Duc Nhan. Hai cấu hình được định nghĩa trong `reports/baseline_configuration.txt` và
`reports/waveBP_configuration.txt`. Mục này thay tên file ở §2, §4.1 và §7; mục 1.1 vẫn đúng cho cấu hình baseline.

- **Baseline** = `configs/base_line.cfg`, là **mặc định** của dự án: đúng các dòng lệnh ở §2 (dốc 65 MHz/µs, giá trị
  chung của các bài báo, slide 3.1–3.9 của `reports/radar_parameter_tables`). Tên file cũ `bp_3tx_200fps_lit.cfg`
  không còn.
- **WaveBP** = `configs/wave_bp.cfg`: baseline với đúng một giá trị cfg chỉnh theo WaveBP (slide 4.1): dốc chirp
  65 → 66.5 MHz/µs, dòng lệnh `profileCfg 0 60 10 6 60 0 0 66.5 1 256 5000 0 0 158`. Dùng bằng
  `--cfg configs\wave_bp.cfg`.
- Các file `bp_3tx_200fps.cfg`, `bp_3tx_200fps_lit.cfg`, `bp_3tx_500fps.cfg`, `pointcloud_3tx_10fps.cfg`,
  `vitals_1tx_20fps.cfg` bị gỡ khỏi `configs/` ngày 07/10/2026. Trong khoảng 16:00–16:30 cùng ngày, `base_line.cfg`
  từng mang dốc 66.5 và là file duy nhất; trạng thái đó đã được sửa lại như trên.

| Đại lượng | `base_line.cfg` (baseline, dốc 65) | `wave_bp.cfg` (WaveBP, dốc 66.5) |
|---|---|---|
| Băng quét | 3.90 GHz (60.00–63.90 GHz) | 3.99 GHz (60.00–63.99 GHz); WaveBP: 4 GHz |
| Băng được lấy mẫu | 3.328 GHz (60.39–63.72 GHz) | 3.405 GHz (60.40–63.80 GHz) |
| Độ phân giải cự ly | 4.504 cm/bin | 4.403 cm/bin |
| Cự ly tối đa | 11.53 m | 11.27 m |
| Tâm băng lấy mẫu / λ | 62.054 GHz / 4.831 mm | 62.101 GHz / 4.827 mm |
| IF của ngực ở 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 177 / 200 / 222 kHz |
| Mã dốc chip nhận (làm tròn) | 1795 (lẻ) = 64.997 MHz/µs; sweep dừng cách 64 GHz 100 MHz | 1836 (chẵn) = 66.481 MHz/µs; sweep dừng cách 64 GHz 11 MHz |
| Bin của ngực ở 0.40 / 0.45 / 0.50 m, cổng 0.30–0.70 m | 9 / 10 / 11, bin 7–15 | 9 / 10 / 11, bin 7–15 |
| `config_sha256` của phiên thu | 9935c165… | 3e88fcf8… |
| sha256 của file cfg | e5605a5b…0950 | 38fd1fc4…96af |

Giống nhau ở cả hai: 256 mẫu ở 5 Msps, idle 10 µs, ADC start 6 µs, ramp end 60 µs, cửa sổ ADC 51.2 µs, 12 chirp/frame,
200 Hz, 49 152 byte/frame, 9.8 MB/s, RX gain 30 dB, HPF 175 / 350 kHz.

Hệ quả với phần còn lại của đặc tả này:

- Bảng §3 đúng cho `base_line.cfg`. Bài T1–T3 (`tests/test_cfg_lit.py`) kiểm cả hai file.
- H1–H6 chạy cho từng cấu hình: `scripts/hw_test_lit.py h1 …` (baseline) và `scripts/hw_test_lit.py --cfg wave_bp h1 …`;
  kết quả nằm riêng ở `results/cfg_lit/base_line/` và `results/cfg_lit/wave_bp/`. Chưa bài nào được chạy.
- Bài H5 (A/B với chirp cũ 166 MHz/µs) dựng chirp cũ trong bộ nhớ, vì file cfg cũ không còn. Phiên thu ngày 05/10/2026
  vẫn replay bằng `config_used.cfg` nằm trong thư mục phiên.
- Phiên thu bằng hai cấu hình mang `config_sha256` khác nhau, nên theo §4.4 không được train chung nếu không bật cờ.
- Phần xử lý tín hiệu và mô hình của cấu hình WaveBP (mục 4.2 và "MODEL AND TRAINING" trong
  `reports/waveBP_configuration.txt`) nằm trong code, không nằm trong cfg, và chưa được cài (tính đến 07/10/2026).

## 2. Nội dung file `configs/bp_3tx_200fps_lit.cfg` (chép nguyên văn)

```
% Raw-ADC configuration for pulse-wave / blood-pressure work, literature-standard chirp (2026-10-06).
% Based on bp_3tx_200fps.cfg; only profileCfg changed, to the values most chest-radar BP papers share:
%   profileCfg: idle 10 us, ADC start 6 us, ramp end 60 us, slope 65 MHz/us, 256 samples at 5 Msps
%               -> 51.2 us ADC window, 3.33 GHz sampled bandwidth (4.5 cm/bin), max range 11.5 m,
%               sampled band 60.39-63.72 GHz (centre 62.05 GHz, lambda 4.83 mm, 2.60 rad/mm)
%               chest at 0.40-0.50 m -> IF 173-217 kHz; HPF1 175 kHz, HPF2 350 kHz, RX gain 30 dB
%   chirpCfg  : TX1, TX3, TX2 (TDM-MIMO)  -> 12 virtual channels (unchanged)
%   frameCfg  : 4 loops, period 5 ms      -> 200 Hz slow-time sampling (unchanged)
%   guiMonitor: all off                   -> no UART output at 200 Hz (unchanged)
% Data: 256 samples x 4 RX x 12 chirps x 4 bytes = 48 KB/frame, 9.8 MB/s, ~590 MB per minute.
% The demo hangs after sensorStart with fewer than 4 loops; loops must be a multiple of 4.
% numFrames (field 4 of frameCfg) is overwritten by `radarpipe record --frames`.
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 7 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
lowPower 0 0
profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 4
chirpCfg 2 2 0 0 0 0 0 2
frameCfg 0 2 4 0 5 1 0
guiMonitor -1 0 0 0 0 0 0
cfarCfg -1 0 2 8 4 3 0 15.0 0
cfarCfg -1 1 0 4 2 3 1 15.0 0
multiObjBeamForming -1 1 0.5
calibDcRangeSig -1 0 -5 8 256
clutterRemoval -1 0
compRangeBiasAndRxChanPhase 0.0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0
measureRangeBiasAndRxChanPhase 0 1. 0.2
aoaFovCfg -1 -90 90 -90 90
cfarFovCfg -1 0 0.25 4.5
cfarFovCfg -1 1 -20.16 20.16
extendedMaxVelocity -1 0
CQRxSatMonitor 0 3 4 63 0
CQSigImgMonitor 0 127 4
analogMonitor 0 0
lvdsStreamCfg -1 0 1 0
bpmCfg -1 0 0 0
calibData 0 0 0
sensorStart
```

## 3. Giá trị suy ra mà `RadarConfig.from_file(...)` phải cho ra

| Thuộc tính | Giá trị đúng | Dung sai |
|---|---|---|
| `num_samples`, `sample_rate_hz` | 256, 5.0e6 | chính xác |
| `range_resolution_m` | 0.04504 | ±1e-5 |
| `num_range_bins` | 256 (complex 1x) | chính xác |
| `center_freq_hz` | 62.054e9 | ±1e6 |
| `wavelength_m` | 4.831e-3 | ±1e-6 |
| `chirp_period_s` | 70e-6 | chính xác |
| `chirps_per_frame`, `tx_order` | 12, (1, 3, 2) | chính xác |
| `frame_rate_hz` | 200 | chính xác |
| `active_duty_cycle` | 0.168 | ±1e-3 |
| `bytes_per_frame` | 49152 | chính xác |
| `range_bin(0.40)`, `range_bin(0.45)`, `range_bin(0.50)` | 9, 10, 11 | chính xác |

`summary()` phải in ra khoảng: `256 samples x 4 RX x 12 chirps (TX 1/3/2 x 4 loops), 48 KB/frame, 200 fps, 4.5 cm/bin, ..., duty 16.8%`.

## 4. Những chỗ phải sửa

### 4.1 Đổi cfg mặc định sang file mới

Danh sách dưới đây tìm được bằng grep ngày 06/10. Hãy grep lại `bp_3tx_200fps.cfg` để không sót chỗ nào.

- `src/radarpipe/cli.py`: dòng 614 và 769 (`default=Path("configs/bp_3tx_200fps.cfg")`), docstring dòng 7, dòng 210 và 277.
- `src/radarpipe/live/__init__.py`: dòng 3.
- `src/radarpipe/calibration.py`: docstring dòng 10.
- Cfg mặc định của Recorder (`recorder/app.py`, lấy từ `args.cfg`) và `RadarBPRecorder.bat`.
- `scripts/reset_admin.ps1`: dòng 64.

**Không sửa, không xóa `bp_3tx_200fps.cfg` cũ.** Phiên cũ được replay bằng `config_used.cfg` lưu trong chính thư mục phiên. File cũ được giữ để làm phép so sánh A/B ở bài H5.

### 4.2 Giá trị đang viết cứng theo bin hoặc theo cổng cũ

Mọi khoảng cách phải tính **bằng mét rồi đổi sang bin qua `config.range_bin()` / `config.bin_gate()`**. Không viết cứng số bin.

| File:dòng | Hiện tại | Sửa thành |
|---|---|---|
| `recorder/process.py:116` | `gate_m=(0.2, 1.5)` | `(0.30, 0.70)`. Ghi giá trị này vào `meta.json` của phiên. Lần trước quy tắc tự động đã chọn 22–150 cm trong khi ngực ở 40–53 cm |
| `pipeline/stages.py:174` | `range_min_m 0.3, range_max_m 1.5` | `0.30, 0.70` |
| `dsp/detection.py:20` | `min_range_bin = 8` | `min_range_m = 0.35`, đổi sang bin bằng `config.range_bin()` |
| `recorder/process.py:65` | `GUARD_BINS = 4` | `GUARD_M = 0.18`, đổi sang bin theo cfg |
| `recorder/explorer.py:36` | chữ "4.4 cm" viết cứng | tính từ `config.range_resolution_m` |
| `live/tracking.py:60, 205` | chú thích "4.4 cm" | sửa chú thích cho khớp cfg mới |

Sau khi sửa, grep thêm các chuỗi `4.4`, `0.044`, `128`, `6250`, `166`, `24 KB`, `4.9 MB`. Mọi chỗ còn giả định cfg cũ phải được sửa hoặc ghi lý do giữ lại vào báo cáo.

### 4.3 Tài liệu

- `docs/blueprint/01_radar_spec_and_parameter_register.md`: cập nhật mọi dòng bị đổi theo phụ lục §8. Gán trạng thái `paper` kèm nguồn trích (cột "Literature common value"). HPF2/SNR để trạng thái `unvalidated` cho đến khi có kết quả H5.
- `02_hardware_matrix.md`: ADC là **12-bit** (lưu trong word 16-bit), không phải 16-bit.
- `docs/tfda/16_measurement_setup.md`: khoảng cách 40–50 cm, danh định 45 cm, đo bằng laser. Tư thế, độ cao và các điều kiện khác lấy theo bảng 3.7.
- `README.md`: lệnh ví dụ dùng cfg mới.

### 4.4 Dữ liệu và huấn luyện

- `config_sha256` trong `meta.json` của mỗi phiên là thứ để biết phiên đó thu bằng cfg nào.
- Code tạo nhãn và train (`make_labels.py`, `train_quick.py`) phải báo số phiên theo từng `config_sha256`. **Mặc định không trộn** phiên cfg cũ (128 mẫu) với phiên cfg mới. Chỉ được trộn khi có cờ rõ ràng do người dùng bật.
- Kiểm tra `radar_cfg_sha256` trong `quick_test_demo` giữ nguyên mức chặt. Mô hình train trên dữ liệu cfg cũ sẽ từ chối chạy trên phiên cfg mới; đó là hành vi đúng.

## 5. Kiểm thử

### Không cần phần cứng (`tests/test_cfg_lit.py`)

- **T1 – Đọc cfg:** mọi giá trị trong bảng §3 đúng trong dung sai.
- **T2 – Ràng buộc:**
  - số loop ≥ 4 và chia hết cho 4;
  - ADC start + cửa sổ ≤ ramp end (57.2 ≤ 60 µs);
  - tần số cuối sweep ≤ 64 GHz (63.9);
  - IF ở 0.70 m < 0.9 × fs (304 kHz < 4.5 MHz);
  - duty < 0.5;
  - tốc độ dữ liệu < 50 % dung lượng DCA1000 (78.6 / 325 Mbit/s).
- **T3 – Giải mã:** tạo một `adc_data.bin` giả, 256 mẫu × 4 RX × 12 chirp × 3 frame, với giá trị biết trước. Bộ giải mã phải trả đúng mảng `[frame, chirp, rx, sample]`, đúng thứ tự TX1→TX3→TX2 và đúng I/Q (`adcbufCfg` sampleSwap = 1).

### Trên phần cứng (ghi rõ **live**)

- **H1 – Khởi động:** `sensorStart` chạy được 5 lần liên tiếp, không bị treo.
- **H2 – Mất frame:**
  - thu 3 lần × 60 s, mỗi lần phải được 12 000 frame;
  - đạt khi mất ≤ 0.1 % mỗi lần;
  - báo số gói mất từ DCA1000 và tốc độ ghi đĩa.
  - **Không đạt H2 thì dừng, không thu người.**
- **H3 – Cự ly:**
  - đặt tấm kim loại phẳng hoặc gương phản xạ góc ở 0.45 m, đo bằng laser;
  - đỉnh phải ở bin 10 (±1);
  - cự ly tinh sau khi trừ range bias lệch ≤ 1 cm.
- **H4 – Bão hòa:**
  - người ngồi ở 0.40 m (vị trí gần nhất), rxGain 158 (30 dB);
  - không có mẫu nào chạm mã giới hạn của ADC; báo đỉnh theo dBFS;
  - lặp lại với rxGain 168 (40 dB, như cfg vital-signs của TI) **chỉ để báo cáo**, không đổi mặc định.
- **H5 – A/B với cfg cũ:**
  - cùng người, cùng chỗ ngồi 45 cm, ngồi nghỉ;
  - xen kẽ cũ → mới → cũ → mới, mỗi lần 60 s;
  - báo SNR của bin ngực (dB), HR radar so với PR của Omron, và bin ngực tự chọn có nằm trong 0.40–0.50 m không;
  - đây là phép đo thật cho cái giá của HPF.
- **H6 – Hiệu chuẩn bo mạch:**
  - chạy lại `radarpipe calibrate --cfg configs/bp_3tx_200fps_lit.cfg --distance <khoảng cách đo bằng laser>` với gương phản xạ góc;
  - kết quả hiệu chuẩn cũ gắn với profile cũ nên không dùng lại được;
  - lưu file hiệu chuẩn mới, ghi tên file vào báo cáo.

## 6. Mẫu báo cáo

```
cfg: configs/bp_3tx_200fps_lit.cfg  sha256=<...>
summary(): <dòng summary>
File đã sửa: <danh sách, kèm git diff --stat>
| Test | Live/Replay | Kết quả (số) | Đạt? |
| T1..T3 | – | ... | |
| H1 | live | 5/5 lần khởi động | |
| H2 | live | frame nhận / 12000, % mất, gói mất ×3 lần | |
| H3 | live | bin đỉnh, cự ly laser vs radar | |
| H4 | live | đỉnh dBFS ở 30 dB và 40 dB, số mẫu bão hòa | |
| H5 | live | SNR ngực cũ vs mới (dB), HR vs PR, bin ngực | |
| H6 | live | file hiệu chuẩn, range bias, pha 12 kênh | |
Chỗ còn giả định cfg cũ mà chưa sửa: <file:dòng, lý do>
```

## 7. Không được làm

- Không đổi bất kỳ giá trị nào trong cfg ở §2. Nếu kết quả cho thấy nên đổi (ví dụ RX gain 40 dB), hãy ghi đề xuất vào báo cáo và để người dùng quyết.
- Không sửa, không xóa `bp_3tx_200fps.cfg` cũ.
- Không đổi cfg giữa chừng một đợt thu dữ liệu.
- Không nới lỏng kiểm tra cfg hash trong `quick_test_demo`.
- Không trộn phiên cfg cũ và cfg mới khi train nếu không có cờ rõ ràng.
- `bp_3tx_500fps.cfg` và các cfg khác nằm ngoài phạm vi đợt này.

## 8. Phụ lục: bảng tham số đầy đủ (đã chốt)

Bảng 1 là phần cứng cố định. Các bảng 3.1–3.9 là tham số cấu hình được. Nội dung giống bộ slide `reports/radar_parameter_tables.pptx`.

### 1. Fixed Radar Hardware Parameter

| Parameter | Value |
|---|---|
| Chip / board | TI IWR6843AOP, IWR6843AOPEVM Rev G, silicon ES 2.0 |
| Frequency band | 60–64 GHz |
| Max continuous bandwidth | 4 GHz |
| Max chirp slope | 250 MHz/µs |
| Wavelength (≈ 62 GHz sampled-band centre) | ≈ 4.8 mm (≈ 2.6 rad phase per mm of motion) |
| Antennas | 3 TX, 4 RX, antenna-on-package |
| Antenna field of view | 120° azimuth × 120° elevation |
| TX output power | 10 dBm |
| TX phase shifter | 6-bit per TX channel |
| Virtual array | 12 elements on a 4 × 4 grid, 4 cells empty (L-shape) |
| Angular resolution | ≈ 29° (computed from the array, not measured) |
| ADC resolution | 12-bit (stored in 16-bit words) |
| Max ADC sampling rate | 12.5 Msps complex 1x, 25 Msps real |
| Max IF bandwidth | 10 MHz |
| High-pass filter options | HPF1: 175 / 235 / 350 / 700 kHz; HPF2: 350 / 700 / 1400 / 2800 kHz |
| Raw data capture | DCA1000EVM: LVDS up to 600 Mbps, Gigabit Ethernet; ≈ 325 Mbps at 25 µs packet delay |
| Firmware | xWR68xx MMW Demo 03.06.00.00 (mmWave SDK 3.6 LTS) |
| Firmware constraint | Chirp loops per frame ≥ 4 and a multiple of 4 |

### 3.1 Chirp Waveform and Bandwidth (profileCfg)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| Start frequency | 60 GHz (sweep 60.0–63.9 GHz; sampled band 60.39–63.72 GHz) | 77 GHz band (13/19 papers); 60 GHz (6/19); 60.25 GHz in TI's IWR6843AOP vital-signs config | Fixed by our chip's band; the 3.9 GHz sweep stays inside 60–64 GHz |
| Chirp slope | 65 MHz/µs | 65 MHz/µs (median of 7; MMECG, RFcardi-CFT, radarODE; TI vital-signs config) | Matches |
| Idle time | 10 µs | 10 µs (3/5; range 5–10) | Matches |
| ADC start time | 6 µs | 6 µs (RFcardi-CFT, radarODE, TI vital-signs config; range 2–6) | Matches |
| Ramp end time | 60 µs | 60 µs (3/4; range 35–60) | Matches; covers ADC start + window (57.2 µs) |
| ADC window | 51.2 µs | 32–51 µs (5 papers); 50 µs in TI's vital-signs config | Matches |
| Sampled bandwidth | 3.33 GHz | 3.3–4.0 GHz (10/11) | Matches |
| Range resolution | 4.5 cm | 3.75–4.5 cm | Matches |
| Max range | 11.5 m | — | Well beyond the 0.4–0.5 m working distance |

### 3.2 ADC Sampling (profileCfg, adcCfg)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| ADC samples per chirp | 256 | 256 (5/7 papers; others 128) | Matches |
| ADC sampling rate | 5 Msps (complex 1x) | 5 Msps (median of 7; range 2–8) | Matches; well below the chip's 12.5 Msps complex limit |
| ADC window (samples ÷ rate) | 51.2 µs | 32–51 µs (5 papers) | Matches; with the 65 MHz/µs slope gives 3.33 GHz |
| ADC format | Complex 1x, 16-bit words (12-bit ADC) | 16-bit complex (11_Extensive, 10_Comprehensive) | Matches |
| Data per chirp | 4 KB (256 samples × 4 RX × 4 bytes) | — | Twice the previous 128-sample setting |

### 3.3 Antennas and MIMO (channelCfg, chirpCfg, bpmCfg)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| RX antennas enabled | 4 (channelCfg 15) | 4 RX (16/19 papers on TI chips) | Matches |
| TX antennas enabled | 3 (channelCfg 7) | 3 TX (11/19) | Matches |
| TX scheme | TDM, one TX per chirp: TX1 → TX3 → TX2 | TDM with all 3 TX (6 papers, most common) | Matches; WaveBP fired 2 TX at once, TI's vital-signs config uses 1 TX |
| BPM-MIMO | Off (bpmCfg -1 0 0 0) | Off (TDM in all TI papers that report it) | Matches |
| Virtual channels | 12 (3 TX × 4 RX) | 12 (11/19) | Matches |
| TX output power | 10 dBm (chip limit), back-off 0 dB | 12–13 dBm (RFcardi-CFT, Pardi, PolyPulse) | Chip is 2 dB lower; full power used |
| TX phase shifter | 0 (no TX beam steering) | Not used in the papers | Available if more power on the chest is needed later |

### 3.4 Frame Timing (frameCfg)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| Chirps per loop | 3 (chirp 0 → 2, one per TX) | One chirp per TX in TDM (6 papers) | Matches |
| Chirp loops per frame | 4 | 4 loops (ArrayPulse); 1–2 in others | Firmware demo needs ≥ 4 and a multiple of 4; averaging gives +6 dB |
| Chirps per frame | 12 | 12 (ArrayPulse, Pardi) | Matches |
| Frame period | 5 ms | 5 ms (ArrayPulse, MMECG, RFcardi-CFT, Yu) | Matches |
| Frame rate | 200 Hz | 200 Hz (8/18 papers); 13/18 within 100–250 Hz | Matches the mode; TI's 20 Hz vital-signs config is for heart/breathing rate only |
| Active chirp time per frame | 840 µs (12 × 70 µs) | 420–480 µs (RFcardi-CFT, ArrayPulse) | 16.8% duty cycle, well inside the 5 ms frame |
| Number of frames | 0 (run continuously) | — | Recording length set by the capture software |
| Frame trigger | Software | Not reported | Hardware trigger only if synchronising with ECG/PPG later |
| Frame trigger delay | 0 | — | — |

### 3.5 Receiver Front End (profileCfg, lowPower)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| RX gain | 30 dB (rxGain 158) | 30 dB (2/3 papers reporting: 10_Comprehensive, radarODE); 40 dB in TI's IWR6843AOP vital-signs config; 50 dB in mmBP (wrist) | Matches the paper mode; also try 40 dB in the no-saturation check |
| HPF1 corner | 175 kHz (lowest option) | Not reported in papers; 175 kHz in TI's IWR6843AOP vital-signs config | Matches TI's reference for our board |
| HPF2 corner | 350 kHz (lowest option) | Not reported in papers; 350 kHz in TI's IWR6843AOP vital-signs config | Chest sits at 173–217 kHz at 40–50 cm, below this corner; estimated cost ≈ 2.6 dB vs a steeper chirp (estimate, not measured; see H5) |
| ADC mode | Regular (lowPower 0 0) | Regular (TI default) | — |
| Saturation / image-band monitors | Off (analogMonitor 0 0) | Not reported | Saturation checked offline on the raw ADC |

### 3.6 Data Capture and Format (lvdsStreamCfg, adcbufCfg)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| Data output | Raw ADC over LVDS to DCA1000 (lvdsStreamCfg -1 0 1 0) | Raw ADC via DCA1000 (9/19 papers) | Matches |
| LVDS header | Off | TI SDK 3.6 default | Keeps the file a plain sample stream |
| DFE output mode | Frame-based chirps (dfeDataOutputMode 1) | TI SDK 3.6 default | — |
| ADC buffer layout | Complex, I/Q swapped, non-interleaved, 1 chirp per transfer (adcbufCfg -1 0 1 1 1) | TI SDK 3.6 default; complex format described in 10_Comprehensive | Must match the adc_data.bin decoder; do not change during collection |
| UART output | All off (guiMonitor -1 0 0 0 0 0 0) | Not applicable (papers use raw ADC) | Required to run at 200 Hz |
| DCA1000 packet delay | 25 µs (≈ 325 Mbps capacity) | TI DCA1000 guide (5–50 µs options) | — |
| Data per frame | 48 KB (256 samples × 4 RX × 12 chirps × 4 bytes) | — | Twice the previous setting |
| Data rate | 9.8 MB/s (78.6 Mbit/s) | — | 24% of DCA1000 capacity; ≈ 14 GB per 24-min session |

### 3.7 Placement and Recording (not in cfg)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| Posture | Seated, back supported, legs uncrossed | Seated (WaveBP, PolyPulse, RF-BP, Kumar) | Matches |
| Distance radar–chest | 40–50 cm, measured with a laser | 50 cm most repeated (4 papers); 30–55 cm shared range | Matches |
| Orientation | Perpendicular to the sternum (0°) | 0° (WaveBP tested to ±45°) | Matches |
| Radar height | At sternum level | Chest level (WaveBP, Lu) | Matches |
| Clothing | Everyday light clothing, no metal zip over the chest | Daily attire (WaveBP) | Matches |
| Cuff arm | Away from the radar beam | Not reported | Avoids cuff inflation in the beam |
| Surroundings | No moving objects or other people within 2 m of the beam | Single subject, static room | Matches |
| Radar segment length | 60 s | 40 s (RF-BP) to 3–5 min (WaveBP trials) | Within range |

### 3.8 On-chip Demo Processing (no effect on raw ADC)

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| CFAR detection (cfarCfg ×2) | TI demo defaults | Not applicable | Only for the demo's point cloud |
| Multi-object beamforming (multiObjBeamForming) | -1 1 0.5 | Not applicable | Only for the demo's point cloud |
| DC range-signature calibration (calibDcRangeSig) | Off (-1 0 -5 8 256) | Not applicable | Only for the demo's point cloud |
| Static clutter removal (clutterRemoval) | Off | Not applicable | Done offline in radarpipe |
| Angle / CFAR field of view (aoaFovCfg, cfarFovCfg ×2) | Full field of view | Not applicable | Only for the demo's point cloud |
| Extended max velocity (extendedMaxVelocity) | Off | Not applicable | Only for the demo's point cloud |
| Channel phase compensation (compRangeBiasAndRxChanPhase) | Identity (no compensation) | Not applicable | Phase calibration applied offline after board calibration |

### 3.9 Calibration and Control

| Parameter | Our value | Literature common value | Note |
|---|---|---|---|
| Channel phase / range-bias measurement (measureRangeBiasAndRxChanPhase) | Off (0 1. 0.2) | Not reported | Run once with a corner reflector at 1 m (1 1.0 0.2) to calibrate the 12 channels before collection |
| RF calibration storage (calibData) | 0 0 0 (no save / restore) | Not reported | Chip self-calibrates at every start |
| Sensor control (sensorStop, flushCfg, sensorStart) | Standard sequence | TI demo default | — |

