# Tổng kết dự án đo huyết áp bằng radar (cập nhật 2026-10-05, bản 2)

Bản 2 viết lại theo tài liệu "Cách suy nghĩ cho dự án mmWave BP" (05/10/2026): tên baseline
B1 / B2, ba mức kết luận, tách sai số mức nền và dao động.

## 1. Mục tiêu

Một mô hình dùng chung cho mọi người: ra **SBP và DBP** cho người mô hình chưa từng gặp, lúc
dùng chỉ cần radar. Mức cần đạt: sai lệch trung bình <= 5 và độ lệch chuẩn <= 8 mmHg trên
người chưa thấy (kiểu ISO 81060-2, khoảng 85 người, huyết áp trải rộng). Máy Omron chỉ làm
đáp án khi thu dữ liệu và khi chấm sai số.

**Hiện trạng, theo ba mức kết luận:**

| Câu hỏi | Mức | Căn cứ |
|---|---|---|
| Mô hình chung trên radar 60 GHz này | **chưa thử** | chưa có bản ghi nào kèm số Omron |
| Mô hình chung trên radar khác (4 mô hình) | **chưa có bằng chứng** | không thắng B1; khoảng 30 người nên chỉ loại trừ được hiệu quả lớn |

Phép thử rẻ nhất để biết: thu khoảng 30 người có huyết áp trải rộng, rồi xem radar có thắng
B2 (chỉ tuổi / giới / BMI / nhịp tim) trên người lạ không.

## 2. Thiết bị

| Hạng mục | Giá trị |
|---|---|
| Radar | TI IWR6843AOP + DCA1000EVM (thu dữ liệu thô) |
| Loại | FMCW, 3 phát x 4 thu = 12 kênh ảo |
| Tần số | 60,0-63,98 GHz; tâm băng lấy mẫu 62,2 GHz; bước sóng 4,82 mm |
| Độ phân giải khoảng cách | 4,4 cm |
| Tốc độ khung | 200 khung/giây (có sẵn cấu hình 500) |
| Độ phân giải góc | khoảng 29 độ (suy ra, chưa đo) |
| Hình học đo | ngồi, ngực, 0,4-0,6 m |
| Chưa làm | hiệu chỉnh góc và cự ly của bo mạch |

Sổ tham số: [01_radar_spec_and_parameter_register.md](01_radar_spec_and_parameter_register.md).
So sánh phần cứng: [02_hardware_matrix.md](02_hardware_matrix.md).

## 3. Mô hình tư duy và baseline

Huyết áp của người i tại lần đo j = **mức nền** của người đó + **dao động** theo thời gian.
Mô hình chung phải đoán được cả hai; phần khó là mức nền. Mỗi kết quả báo riêng:
độ lệch chuẩn của sai số mức nền giữa các người (ISO tiêu chí 2: <= 6,95 khi sai lệch trung
bình bằng 0) và độ lệch chuẩn của sai số dao động trong cùng một người.

| Baseline | Định nghĩa | Trên Zenodo 110 người, để riêng từng người (đã tính lại 05/10) |
|---|---|---|
| B1 | hằng số (trung bình tập train); "nhập 120/80" cũng là B1 | SBP SD 16,8; DBP SD 10,1 mmHg |
| B2 | ridge trên tuổi, giới, BMI, nhịp tim; không dùng radar | SBP SD 15,2; DBP SD 8,5 mmHg |

Radar chỉ có giá trị khi thắng B1 và B2 trên người chưa thấy, với khoảng tin cậy (lấy mẫu lại
theo người) không chứa 0. Trên bộ này, 120/80 cho SBP -3,8 +- 16,7 và DBP +3,1 +- 10,0;
22 / 110 người có huyết áp >= 140/90 đều sẽ thấy 120/80.

## 4. Về "tần số"

| Tên | Đơn vị | Thống nhất thế nào |
|---|---|---|
| Tần số sóng mang | GHz | đổi pha thành độ dịch chuyển (mm) = pha x bước sóng / 4 pi |
| Tốc độ lấy mẫu | Hz | nội suy về cùng một tốc độ |
| Dải tín hiệu sinh lý | Hz | giống nhau ở mọi radar (thở 0,1-0,5; tim 0,8-3; hình dạng mạch tới khoảng 15) |

Cùng 1 mm chuyển động cho pha: 24 GHz 1,0 rad; 60 GHz 2,6 rad; 77 GHz 3,2 rad; 120 GHz 5,1 rad.
Không khử được bằng công thức: radar CW so với FMCW, nằm so với ngồi, khoảng cách, búp sóng.

## 5. Dữ liệu công khai

| Bộ dữ liệu | Radar | Người | Huyết áp tham chiếu | Dùng cho |
|---|---|---|---|---|
| Erlangen | 24 GHz CW, 2000 Hz, nằm | 30 | liên tục | thử mô hình huyết áp trên radar khác |
| Zenodo | 60 GHz FMCW, 10 Hz | 110 | 1 lần đo mỗi người (SBP 89-183) | B1, B2; kiểm nhịp tim; tính cỡ mẫu |
| TRCCBP | UWB, 20 khung/giây, ngồi | 31 | vòng bít | kiểm code chấm điểm |

Không có bộ công khai nào khớp thiết bị ở cả bốn mặt (tần số, loại radar, tốc độ lấy mẫu, có
huyết áp tham chiếu).

## 6. Kết quả đã đo: mô hình chung trên radar khác

Dữ liệu: Erlangen (replay dữ liệu công khai, không phải radar của ta). Cách chia: theo người.
Chế độ: không hiệu chuẩn. Sai số tuyệt đối trung bình SBP / DBP (mmHg).

| Mô hình | Mô hình | B1 | Mô hình - B1, khoảng 95 % theo người (SBP) | SD mức nền / dao động (SBP) |
|---|---|---|---|---|
| mmRBP (30 người, 3 fold) | 16,4 / 12,4 | 16,0 / 11,8 | +0,8 [-0,4; +2,1] | 16,9 / 11,7 |
| RF-BP, ngưỡng của bài báo (29 người, 5 fold) | 18,0 / 14,9 | 16,3 / 12,6 | +2,8 [+0,9; +5,0] | 18,8 / 13,2 |
| RF-BP, tắt ngưỡng "tĩnh" (30 người, 5 fold) | 20,8 / 16,2 | 17,4 / 13,5 | +3,5 [+1,5; +5,4] | 21,2 / 13,9 |
| Kiến trúc WaveBP (10 người giữ lại) | 19,2 / 13,6 | 17,9 / 13,9 | chưa tính | chưa tính |

Số dương nghĩa là mô hình kém B1. Độ dốc sai số theo giá trị tham chiếu xấp xỉ -1 (RF-BP:
-0,95), tức mô hình trả gần như cùng một số cho mọi người. Nguồn:
`train_mmWaveBP/runs/{mmrbp_erlangen, rfbp_erlangen, rfbp_erlangen_nogate}/report.json`.

**Nhịp tim** (Zenodo 60 GHz có ECG, 55 người không dùng để chỉnh, lúc nghỉ): bộ ước lượng mới
đúng trong +-5 nhịp/phút ở 62 % cửa sổ khi ngồi và 74 % khi nằm (bộ cũ: 32 % và 50 %). Trên
radar của ta: chưa có tham chiếu, chưa thử.

## 7. Rà soát 15 bài báo

Điểm bằng chứng: 5 = chứng minh rõ cho người lạ, không hiệu chuẩn; 0 = không có.

| Bài | Radar, vị trí | Vì sao con số không chuyển sang ta | Điểm |
|---|---|---|---|
| airBP | 60 GHz, cổ tay 12 cm | chỉ chạy ở cổ tay; có tuổi/giới/chiều cao/cân nặng làm đầu vào | 2 |
| RF-BP | UWB 7,3 GHz, ngực, ngồi | cách chia không kiểm chứng được; số tự mâu thuẫn; không tái lập được | 1,5 |
| TRCCBP | UWB, ngực, ngồi | con số chính là trên người đã thấy | 1 |
| WaveBP | 77 GHz, ngực | biết trước nhóm huyết áp; cần sóng huyết áp liên tục, ECG, PPG | 1 |
| mmBP | 77 GHz, cổ tay | cổ tay; cách chia mâu thuẫn với hình trong bài | 1 |
| Radar-iPPG | 24 GHz, lưng | cần camera và 10 % dữ liệu có nhãn của người được test | 1 |
| DualStageBP, CardiacDuration, mmRBP, Singh | nhiều loại | lẫn người giữa train và test, hoặc cần cảm biến khác | 0,5 |
| Vysotskaya, PolyPulse, Zhu, ArrayPulse, Shetty | nhiều loại | dùng số đo của chính người đó, hoặc không có huyết áp | 0 |

Con số trong bài báo không phải mục tiêu, cũng không phải bằng chứng cho radar của ta.

## 8. Mô hình bắt đầu (Model A)

Khung xử lý tín hiệu của radar này + bố trí đo kiểu RF-BP (ngồi, ngực, nhãn Omron) + mỗi lần
đo một dòng vài con số + **ridge chung cho mọi người**, chấm theo người, so với B1 và B2.
Mỗi kết quả báo hai bản: chỉ radar, và radar + tuổi / giới / chiều cao / cân nặng.

Ghép thêm mỗi lần một bộ phận, chỉ giữ nếu thắng bậc trước trên người chưa thấy: chọn ô theo
độ đều của nhịp tim; dải lọc rộng và đạo hàm của nhịp; thời gian tâm thu / tâm trương. Mạng
sâu chỉ dùng khi mô hình nhỏ đã cho thấy tín hiệu và có từ khoảng 100 người.

Chi tiết: [03_baseline_decision.md](03_baseline_decision.md).

## 9. Điều đã biết về phép đo trên radar này (1 bản ghi, 1 người)

- **Phép thử xáo pha:** "hình dạng nhịp" trung bình hiện chưa phân biệt được với tín hiệu đã
  bị xáo pha (bản ghi `20260928_184032`, đoạn 20-40 s).
- **Ngưỡng "tĩnh" của RF-BP** (tự tương quan > 0,6): bản ghi đó cho 0,29 và 0,24, tức bị loại
  cả hai nửa; nửa có cử động 11 mm lại được điểm cao hơn nửa yên. Ngưỡng này đo độ đều của
  nhịp thở, không đo độ yên.

## 10. Thứ tự công việc

1. **Kiểm chứng phép đo trên chính người dùng, chưa đụng tới huyết áp:** nhịp tim radar so với
   PR của Omron; độ lặp lại của đặc trưng giữa các lần nghỉ; phép thử xáo pha; vật rung nếu có.
2. **Thu nhiều người, huyết áp trải rộng:** mỗi người 2 lần đo lúc nghỉ ở 2 ngày khác nhau;
   tuyển cả người tăng huyết áp, người lớn tuổi, người huyết áp thấp.
3. **Mô hình nhỏ trước**, ghép từng bộ phận.
4. **Cổng ở khoảng 25-30 người:** nếu radar không giảm được sai số mức nền so với B2 thì báo
   ngay và đề xuất nguồn thông tin mạnh hơn (thời gian truyền mạch ngực -> cổ tay tách bằng
   khoảng cách; ăng-ten búp hẹp).

Phần mềm thu: đặc tả "Radar BP Recorder" (chưa viết code). Hiện có sẵn lệnh
`radarpipe collect --subject S01 --device "Omron"`: Omron -> radar 60 giây -> Omron, nhập
`SBP/DBP/PR`, lưu cả nhịp tim radar trừ PR và số của mô hình trừ số Omron; `radarpipe bp-error`
tổng kết.

## 11. Cần chốt với thầy

1. Có cho nhập tuổi, giới, chiều cao, cân nặng không?
2. Số người thu được.
3. 200 hay 500 khung/giây (không đổi được sau người đầu tiên).
4. Có mượn cảm biến mạch / ECG cho riêng bước kiểm chứng không.
5. Cách khoá tập test cuối: 20 % số người ngay từ đầu, hay để riêng cả đợt thu thứ hai. Với
   khoảng 30 người, 20 % là 6 người, quá ít để kết luận; xem mục 4 của
   [03_baseline_decision.md](03_baseline_decision.md).

## 12. Tình trạng phần mềm

| Thành phần | Tình trạng |
|---|---|
| `trial_v1` (radarpipe 0.3.6) | 88/88 kiểm thử đạt. Live chạy trên radar thật; số huyết áp là của mô hình chưa có kỹ năng và được gắn nhãn EXPERIMENTAL |
| `train_mmWaveBP` | 6 phương pháp; chấm theo người, không hiệu chuẩn; báo cáo in thêm sai số mức nền / dao động và khoảng tin cậy so với B1 |
| Tìm bài báo tự động | `D:\mmwave_blood_pressure\papers\paper_watch.py`, thứ Hai hàng tuần |
| Chưa làm trên thiết bị | chạy `radarpipe collect`; kiểm nhịp tim sau khi giới hạn dải 48-120 nhịp/phút |
