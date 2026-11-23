# SPEC: Thông số WaveBP đầy đủ và các điểm phải sửa trong bản cài của ta

06/10/2026 · Dành cho agent sửa code WaveBP · Người quyết định: Bui Duc Nhan

**Nguồn:** Hu et al., *Contactless Arterial Blood Pressure Waveform Monitoring with mmWave Radar*, Proc. ACM IMWUT 8(4), Article 178, 2024 (doi 10.1145/3699781). Mọi giá trị dưới đây lấy từ bài báo, có ghi số mục (Sec.), hình (Fig.) hoặc bảng (Table). Riêng thông số chip IWR1443 lấy từ trang sản phẩm của TI.

**Hai mục đích:**

- trả lời GS Huang về cấu hình và quy trình của WaveBP;
- giúp agent sửa bản cài WaveBP của ta cho khớp bài báo, và ghi rõ chỗ nào chưa thể khớp.

**Cột "Our value"** trong phụ lục là radar IWR6843AOPEVM chạy `configs/bp_3tx_200fps_lit.cfg` (xem `SPEC_radar_cfg_lit.md`).

## 0. Việc cần làm

1. Đọc §1 và sửa các mục ghi **"Sửa"** trong cả hai bản cài:
   - `trial_v1/src/radarpipe/bp/wavebp.py` và `wavebp_inputs.py`
   - `train_mmWaveBP/mmwave_bp/methods/wavebp.py`
   - Giữ hai bản giống nhau.
2. Các mục ghi **"Cần dữ liệu"** thì chưa làm được bằng code. Ghi chúng vào danh sách lệch (§3) và không tự tìm cách thay thế.
3. Chạy kiểm thử ở §3 và báo cáo.

## 1. Bản cài hiện tại lệch bài báo ở đâu

| # | Mục | Bài báo (WaveBP) | Bản cài hiện tại | Việc làm |
|---|---|---|---|---|
| 1 | Dữ liệu train | Radar FMCW 77 GHz của họ, 43 người, nhãn CNAP liên tục từng nhịp | Bộ Erlangen 24 GHz CW | **Cần dữ liệu** (§2) |
| 2 | Đầu vào | I/Q phức của Range-FFT, Nb = 4 bin, đã beamforming: `[2, 4, 1024]` (Sec. 5.1, Fig. 7) | Độ dịch chuyển (mm) + đạo hàm bậc 2, Nb = 1 | **Sửa:** lấy I/Q Range-FFT của 4 bin từ raw ADC của ta |
| 3 | Chọn bin | CFAR rồi bin có năng lượng phản xạ lớn nhất; lấy 4 bin liền kề (Sec. 5.1) | Không có (1 kênh) | **Sửa:** tìm bin ngực trong cổng 0.30–0.70 m, lấy 4 bin [b−1 … b+2]. Bài không nói 4 bin đặt thế nào quanh bin lớn nhất, nên ghi lựa chọn này vào `model_card.json` |
| 4 | Tốc độ | Ghi 500 Hz, hạ xuống 125 Hz (Sec. 6) | 125 Hz | **Sửa:** ta ghi 200 Hz, resample polyphase về 125 Hz |
| 5 | Cửa sổ | 1024 frame = 8.19 s; bước trượt khi train 128 frame (Sec. 6) | 1024; bước tùy script | **Sửa:** bước train mặc định = 128 |
| 6 | Lọc thông dải | Không nêu | 0.5–15 Hz | **Sửa:** tắt mặc định; để thành tùy chọn ghi rõ "không có trong bài" |
| 7 | Chuẩn hóa | Không nêu | z-score riêng từng kênh | **Sửa:** với I/Q, chia I và Q cho **cùng một** hệ số (SD của biên độ phức), để giữ pha. Ghi là lựa chọn của ta |
| 8 | Lớp I/Q đầu | conv 1×1, 2 → 16, + norm + LeakyReLU (Fig. 7a) | Chỉ conv 1×1 | **Sửa:** thêm InstanceNorm + LeakyReLU(0.3) |
| 9 | Up-conv | Conv chuyển vị (1×11), stride 2, + norm + LeakyReLU (Fig. 7a) | `ConvTranspose1d` kernel 2 | **Sửa:** kernel 11, stride 2, padding và output_padding sao cho độ dài gấp đôi đúng |
| 10 | Transformer | Conv lên 256 kênh, 12 lớp, 8 head (Sec. 6) | 4 lớp, d = 128 | **Sửa:** mặc định 12 / 256 / 8. Giữ bản nhỏ làm tùy chọn `--small` cho máy CPU |
| 11 | Loss | α·L2 + β·Lc + γ·L_KD; α = 1, β = 100, γ = 50 (Eq. 13). L2 = ‖ŷ − y‖² | MSE trung bình + 100·(1 − r) | **Giữ** 1 − r (bài in r, nhưng tối thiểu r là sai). Bài không nói L2 lấy tổng hay trung bình: giữ trung bình, log riêng hai thành phần loss mỗi epoch |
| 12 | BeamDA | Mỗi mẫu: 4 góc ngẫu nhiên trong −60° … 60° (bước 10°) + 1 anten không beamforming; loss lấy trung bình trên các bản (Sec. 5.3, Algorithm 1) | Chưa có | **Sửa:** cài theo Algorithm 1 trên hàng phần tử ngang của mảng ảo IWR6843AOP. Dùng khoảng cách d_c thật của bo, và pha từng kênh từ phép hiệu chuẩn bo |
| 13 | Beamforming lúc test | Beamforming hướng vào tim theo ref. [16] của bài (Ha et al., MobiCom 2020), chọn góc làm mạnh dải nhịp tim (Sec. 5.3.1) | Chưa có | **Sửa:** quét −60° … 60°, chọn góc có năng lượng dải nhịp tim lớn nhất |
| 14 | CMKT (teacher ECG/PPG) | Teacher pretrain trên MIMIC-II, fine-tune trên dữ liệu có ECG + PPG đồng bộ; γ = 50 (Sec. 5.4) | Chưa có | **Cần dữ liệu** (§2) |
| 15 | Epoch / batch | 25 epoch, batch 64 (Sec. 6) | 12 epoch, batch 32 | **Sửa:** 25 / 64 |
| 16 | Learning rate | Adam; Type I 2e-4, Type II 5e-5; cosine giảm về 1/20 (Sec. 6) | 2e-4, cosine về 1/20 | Đúng |
| 17 | Type I | 5 expert theo nhóm AHA; lúc test cần biết nhóm BP của người đó (Sec. 5.2.3) | Đúng | Đúng. Khi báo cáo phải ghi "có cho biết nhóm BP" |
| 18 | Type II | 1 expert = trung bình trọng số 5 expert, fine-tune trên ≈ 20 phút sóng ABP của người dùng (Sec. 5.2.3) | Chưa có (đang dùng "offset calibrated") | **Cần dữ liệu** (sóng ABP của từng người) |
| 19 | Đánh giá | Type I: LOSO; Type II: 70 % / 30 % trial trong cùng người (Sec. 7.1) | LOSO | Đúng. **Thêm baseline:** trung bình SBP/DBP của nhóm AHA trong tập train. Type I được biết nhóm BP nên phải so với baseline này |

## 2. Điều kiện dữ liệu để WaveBP đúng nghĩa (không phải việc code)

- **Nhãn huyết áp liên tục từng nhịp.** Bài dùng CNAP Monitor 100D. Nếu chỉ có Omron, ta không có sóng ABP để train loss dạng sóng (mục 1, 11, 18). Khi đó WaveBP không còn là WaveBP.
- **ECG + PPG đồng bộ khi thu,** để làm CMKT (mục 14).
- **Một ECG nối trigger phần cứng với radar,** để căn thời gian theo từng nhịp với thiết bị tham chiếu (bài dùng ADS1299EEGFE).
- **Thiếu bất kỳ điều kiện nào ở trên:** mô hình phải gọi là **"biến thể WaveBP"**, kèm danh sách phần thiếu. Có cần mua hay mượn thiết bị hay không là quyết định của người dùng và GS, agent không tự quyết.

## 3. Kiểm thử và báo cáo

- **Kích thước:** đầu vào `[B, 2, 4, 1024]` → đầu ra `[B, 1024]` cho cả Type I và bản trung bình expert. In số tham số của bản 12 / 256 / 8.
- **Up-conv:** độ dài sau mỗi tầng decoder bằng đúng độ dài tầng encoder tương ứng (1024 → … → 1024).
- **BeamDA:**
  - tạo tín hiệu giả là sóng phẳng đến từ θ₀ = 20° trên 4 kênh;
  - beamforming tại 20° phải cho công suất lớn nhất trong lưới −60° … 60°;
  - mỗi mẫu train sinh đúng 5 bản: 4 góc + 1 anten.
- **Đường dữ liệu:**
  - replay một phiên thu bằng `bp_3tx_200fps_lit.cfg`;
  - phải ra tensor ở 125 Hz;
  - 4 bin phải nằm trong 0.30–0.70 m;
  - mảng ra có dạng `[n, 4 kênh, 2, 4 bin, 1024]` trước BeamDA.
- **`model_card.json`:** thêm trường `deviations`, liệt kê mọi mục ở §1 còn chưa khớp bài báo.
- **Báo cáo:** bảng §1 kèm cột "Trạng thái sau khi sửa" (khớp / lệch + lý do), cùng `git diff --stat`.

## 4. Không được làm

- Không gọi kết quả là "WaveBP" khi còn lệch mục 1, 2, 12, 13 hoặc 14.
- Không nội suy số Omron thành "sóng" để train loss dạng sóng. Omron cho mỗi lần đo một cặp số, không cho dạng sóng.
- Không báo kết quả Type I mà thiếu baseline trung bình theo nhóm AHA.
- Không đổi cấu hình radar (`bp_3tx_200fps_lit.cfg`) để giống WaveBP. Cấu hình radar đã chốt theo đồng thuận nhiều bài báo, không theo riêng WaveBP.

## 5. Phụ lục: bảng thông số WaveBP (giống các slide bảng trong `reports/wavebp_parameter_tables.pptx`; số hiệu 3.x theo bộ slide mới)

### 1. WaveBP Radar Hardware Parameter

| Parameter | WaveBP (IWR1443BOOST) | Ours (IWR6843AOPEVM) | Note |
|---|---|---|---|
| Chip / board | TI IWR1443 on IWR1443BOOST | TI IWR6843AOP on IWR6843AOPEVM Rev G | Same vendor |
| Frequency band | 76–81 GHz (paper: "77 GHz") | 60–64 GHz | Different band |
| Max continuous bandwidth | 4 GHz | 4 GHz | Same |
| Wavelength | ≈ 3.8–3.9 mm (≈ 3.2–3.3 rad phase per mm of motion) | ≈ 4.8 mm (≈ 2.6 rad phase per mm) | Same chest motion gives ≈ 20 % less phase on ours |
| Antennas | 3 TX, 4 RX, PCB patch antennas on the board | 3 TX, 4 RX, antenna-on-package | — |
| TX output power | 12 dBm per TX | 10 dBm per TX | Ours 2 dB lower |
| Virtual array (3 TX in TDM) | 12 elements, 8 in azimuth | 12 elements on a 4 × 4 grid (L-shape) | — |
| Angular resolution | ≈ 14° with 3 TX in TDM; ≈ 29° as WaveBP used it (4 channels) | ≈ 29° | Same as WaveBP actually used |
| Max ADC sampling rate | 37.5 Msps | 12.5 Msps complex, 25 Msps real | Both far above what BP needs |
| High-pass filter options | HPF1 175–700 kHz, HPF2 350–2800 kHz (all TI chips) | Same | Same |
| Raw data capture | DCA1000EVM | DCA1000EVM | Same |
| Firmware / capture software | Not reported | xWR68xx MMW Demo 03.06 + radarpipe | — |

### 2.1 WaveBP Chirp Waveform and ADC Sampling

| Parameter | WaveBP value | Our value | Note |
|---|---|---|---|
| Start frequency | 77 GHz | 60 GHz | Set by each chip's band |
| Sweep bandwidth | 4 GHz | 3.9 GHz sweep, 3.33 GHz sampled | — |
| Range resolution | ≈ 4 cm (c / 2B, Sec. 2.1) | 4.5 cm | Similar |
| Chirp slope | Not reported | 65 MHz/µs | Cannot be copied from the paper |
| Idle / ADC start / ramp end time | Not reported | 10 / 6 / 60 µs | — |
| ADC samples per chirp | 256 | 256 | Same |
| ADC sampling rate | Not reported | 5 Msps (complex 1x) | — |
| ADC window | Not reported | 51.2 µs | — |

### 2.2 WaveBP Antennas, TX Scheme and Frame Timing

| Parameter | WaveBP value | Our value | Note |
|---|---|---|---|
| RX antennas enabled | 4 | 4 | Same |
| TX antennas enabled | 2, transmitting at the same time | 3, one per chirp (TDM: TX1 → TX3 → TX2) | WaveBP: more power; ours: angle information |
| Channels into processing | Nc = 4 (one per RX) | 12 virtual channels | — |
| Chirps per frame | 1 | 12 (3 TX × 4 loops) | Ours averages 4 chirps per TX |
| Frame period / rate | 2 ms / 500 Hz | 5 ms / 200 Hz | — |
| Rate fed to the model | 125 Hz (downsampled from 500 Hz to match MIMIC-II) | 200 Hz recorded; resample to the method's rate | 200 Hz → 125 Hz is possible |
| Duty cycle | Not reported | 16.8 % | — |

### 2.3 WaveBP Receiver Front End and Data Capture

| Parameter | WaveBP value | Our value | Note |
|---|---|---|---|
| RX gain | Not reported | 30 dB | — |
| HPF1 / HPF2 corner | Not reported | 175 / 350 kHz | — |
| Data output | Raw ADC through DCA1000EVM | Raw ADC over LVDS through DCA1000EVM | Same |
| ADC format | Not reported; complex Range-FFT values used | Complex 1x, 16-bit words | — |
| Board phase / range calibration | Not reported | Corner reflector, before collection | — |
| Radar–reference synchronisation | Hardware trigger: an extra ECG on the radar (ADS1299EEGFE); delay fixed by aligning R peaks of the two ECGs | Software timestamps | WaveBP needs beat-level alignment |

### 2.4 WaveBP Placement and Recording

| Parameter | WaveBP value | Our value | Note |
|---|---|---|---|
| Posture | Seated in a chair, back supported, legs uncrossed | Seated, back supported, legs uncrossed | Same |
| Distance radar–chest | ≈ 30 cm (tested at 30, 50, 70 cm) | 40–50 cm (45 cm nominal) | Inside WaveBP's tested range |
| Orientation | 0° (tested −45° to 45°) | 0° | Same |
| Radar position | In front of the chest | At sternum level, perpendicular | Same |
| Clothing | Daily attire | Everyday light clothing, no metal zip | Same |
| Trial length | 3–5 min per trial; 10 min break between sessions | 60 s radar segments | — |
| Instructions | Breathe normally, avoid large motions; BP screen hidden from the subject | Sit still | — |
| Environment | Office (also tested in a corridor) | Static room, no movement within 2 m | — |

### 3.3 WaveBP Ground Truth and Dataset

| Parameter | WaveBP value | Our value | Note |
|---|---|---|---|
| BP reference | CNAP Monitor 100D: continuous ABP waveform | Omron upper-arm cuff, before and after each segment | WaveBP labels every beat; we label segments |
| Extra sensors | ECG + PPG through BIOPAC MP160 (training only) | None | Needed for the teacher (CMKT) |
| Subjects | 43 (20 F, 23 M): 4 hypotension, 24 normal, 3 elevated, 10 stage 1, 2 stage 2 | Pilot sessions only | — |
| Trials | > 400 on different days | — | — |
| Samples | > 50,000 single-beat waveforms; BP 41–156 mmHg | — | — |
| Excluded data | Large body motion; samples with device instability | — | — |

### 3.5 WaveBP Signal Processing Pipeline

| Parameter | WaveBP value | Note |
|---|---|---|
| Range processing | Range-FFT of each chirp; complex values kept (amplitude and phase) | No phase unwrapping or displacement |
| Chest localisation | CFAR finds the body region, then the bin with the largest reflection energy | Sec. 5.1 |
| Range bins kept | Nb = 4 adjacent bins | Sec. 6 |
| Input tensor | Nc × 2 × Nb × Nf = 4 RX × I/Q × 4 bins × 1024 frames | Before BeamDA |
| Slow-time rate | 500 Hz recorded, downsampled to 125 Hz | Matches the MIMIC-II teacher |
| Window length | 1024 frames = 8.19 s | Paper: "8 seconds" |
| Training window step | 128 frames (1.02 s) | Sec. 6 |
| Spatial combining at test | Beamforming toward the heart (Ha et al., MobiCom 2020, ref. [16]) → model input 2 × 4 × 1024 | Sec. 5.3 |
| Band-pass filter / normalisation | Not reported | — |

### 3.7 WaveBP mmFormer Architecture

| Parameter | WaveBP value | Note |
|---|---|---|
| First layer | I/Q conv: 2 → 16 channels, kernel (1, 1), norm, LeakyReLU | Fuses I and Q |
| Other kernels | (1, 11) | — |
| Encoder | U-Net conv, stride-2 down-conv and attention shortcut with 16, 32, 64, 128 channels | Fig. 7a |
| Bottleneck | Conv to 256 channels + Transformer, 12 layers, 8 heads | — |
| Decoder | Stride-2 up-conv (1 × 11) and U-Net conv with 128, 64, 32, 16 channels | — |
| Attention shortcut | Q, K, V convs; C = softmax(QKᵀ / √D) over the Nb bins; FC Nb → 1 | Eq. 5 |
| Norm / activation | InstanceNorm; LeakyReLU, slope 0.3 | — |
| Type I regressor | 5 experts (AHA: hypotension, normal, elevated, stage 1, stage 2), each conv 64 → 32 → 16 → 1 | Needs the coarse BP category at test |
| Type II regressor | 1 expert = average of the 5, fine-tuned on ≈ 20 min of the user's ABP waveform | — |
| Output | ABP waveform, 1024 points; SBP / DBP = max / min of each beat | — |
| Compute | 14.8 ms per 8-s input; 2192 MB GPU memory (RTX 3090) | — |

### 3.9 WaveBP Training Hyperparameters

| Parameter | WaveBP value | Note |
|---|---|---|
| BeamDA | 4 random angles in −60° … 60° (10° step) + 1 antenna without beamforming; loss averaged, same label | Training only |
| Teacher (CMKT) | ECG + PPG → ABP, mmFormer without attention shortcuts; pretrained on cleaned MIMIC-II (942 patients), batch 128, lr 1e-4, 10 epochs | Training only |
| Teacher fine-tuning | Only the first 1 × 1 conv, first U-Net encoder and decoder layers, Transformer norm layers; rest frozen | — |
| Distilled feature | Feature-extractor output; L_KD = ‖O_mmW − O_E/P‖² | — |
| Loss | α·L2 + β·Lc + γ·L_KD; α = 1, β = 100, γ = 50 | Lc printed as Pearson r; must be minimised as 1 − r |
| Optimiser | Adam | — |
| Initial learning rate | Teacher 1e-3, Type I 2e-4, Type II 5e-5 | — |
| Schedule | Cosine decay to 1/20 over 25 epochs | — |
| Batch size | 64 | — |
| Framework | PyTorch 1.11.0, one RTX 3090 | — |

### 3.10 WaveBP Evaluation and Results

| Parameter | WaveBP value | Note |
|---|---|---|
| Type I protocol | Leave-one-subject-out, 43 subjects; the test subject's BP category is given | Category comes from a cuff |
| Type II protocol | Per subject: random 70 % of trials train, 30 % test (≈ 866 / 435 samples) | Same subject in train and test |
| Metrics | Point: ME, STD, MAE over all waveform points; waveform PCC; SBP / DBP: ME, STD, PCC | Table 3 |
| Type I results | Point −0.14 ± 7.48 (MAE 5.70); SBP −1.80 ± 7.02; DBP 0.12 ± 5.40; PCC 0.903 | mmHg, ME ± SD |
| Type II results | Point −0.62 ± 6.54 (MAE 4.99); SBP −1.54 ± 6.80; DBP −0.50 ± 5.47; PCC 0.935 | mmHg, ME ± SD |
| Contact teacher (ECG/PPG) | SBP −1.73 ± 6.93; DBP 0.26 ± 4.64 | Upper bound for the radar |
| Ablation (MAE, PCC) | Base 12.25, 0.523 → shortcuts 10.48, 0.861 → Type I 7.77, 0.870 → CMKT 7.17, 0.881 → BeamDA 5.70, 0.903 → Type II 4.99, 0.935 | Table 8 |
| Robustness | Distance 30–70 cm, orientation ±45°, corridor, person walking at 1 m, exercise, eating | MAE change ≤ 0.5–0.7 mmHg |
| Baselines | Not reported (e.g. predicting each category's mean BP) | Needed to judge the result |

## 6. Cơ chế, dữ liệu và mô hình (giống slide 3.1, 3.2, 3.4, 3.6, 3.8)

**Cơ chế (Sec. 3):**

- Tim co bóp làm thành ngực rung d(t). Pha radar đo được rung động này: φ(t) = 4π·d(t)/λ. Gia tốc của pha giống tín hiệu SCG (Fig. 4).
- Theo mô hình Windkessel (Eq. 3), dòng máu I(t) biến thành áp suất P(t) qua R1, R2, C. Ba thông số này khác nhau giữa các người, nên mô hình cần cá nhân hóa (Type I/II).
- DBP liên hệ với PTT (Eq. 4). PTT lấy từ ECG + PPG, nên ECG + PPG chỉ dùng làm teacher lúc train.
- Mạng học trực tiếp từ I/Q radar 8 s ra sóng ABP. Không tính PTT, không dùng đặc trưng thủ công. SBP/DBP là max/min của từng nhịp trên sóng dự đoán.

**Dạng dữ liệu, từng bước:**

```
raw ADC      1 chirp/frame, 500 Hz, 4 RX x 256 samples          [4, 256, frames]
Range-FFT    over 256 samples, complex                          [4, bins, frames]
CFAR + max   body region -> max-energy bin, keep Nb = 4 bins    [4, 4, frames] complex
I/Q + rate   split I/Q, 500 -> 125 Hz                           [4, 2, 4, time]
window       Nf = 1024 (8.19 s), train step 128 (1.02 s)        X: [4, 2, 4, 1024]
combine RX   train: BeamDA 4 random angles + 1 raw antenna      5 x [2, 4, 1024]
             test : beamform toward the heart                   1 x [2, 4, 1024]
label        CNAP ABP, aligned by ECG R peaks, same window      y: [1024]
model        [B, 2, 4, 1024] -> mmFormer -> [B, 1024]
```

**Mô hình (Fig. 7):**

```
I/Q conv 1x1 (2->16) -> enc 16@1024 -> 32@512 -> 64@256 -> 128@128   (conv 1x11, stride-2 down)
   each level -> spatial attention over 4 bins (softmax(QK^T/sqrt(D)), FC 4->1) -> shortcut to decoder
bottleneck conv -> 256@64 + Transformer 12 layers x 8 heads
dec 128@128 -> 64@256 -> 32@512 -> 16@1024   (stride-2 up-conv 1x11 + concat shortcut)
features [B,16,1024] -> Type I: gate by BP category -> 1 of 5 experts (conv 64->32->16->1) -> y_hat [B,1024]
                      Type II: 1 expert = mean of 5, fine-tuned on ~20 min of the user's ABP
```

Số bước thời gian (1024 → 64) suy ra từ stride 2 trong Fig. 7a; bài không ghi trực tiếp.

**Train (Sec. 5.3, 5.4):** loss = 1·‖ŷ − y‖² + 100·Lc + 50·‖O_mmW − O_E/P‖². Teacher là mạng ECG/PPG → ABP cùng thiết kế nhưng bỏ shortcut attention, pretrain trên MIMIC-II.
