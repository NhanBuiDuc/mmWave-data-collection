# Kế hoạch thu thập mmWave Blood Pressure Dataset — 85 người

## Tổng quan kế hoạch

| Chỉ số              | Giá trị                          |
| ------------------- | -------------------------------- |
| Người tham gia      | **85**                           |
| Thời gian mỗi người | **70 phút**, một buổi            |
| Nam / Nữ            | **57 / 28**                      |
| Nhóm tuyển A/B/C    | **40 / 25 / 20** (Dễ / Trung bình / Khó) |
| Tuổi chính          | **18–39** (nguồn tuyển: trường đại học) |
| Tư thế              | **3** — Ngồi, đứng, nằm          |
| Khoảng cách radar   | **3** — 30 / 50 / 100 cm (4 phút mỗi đoạn) |

**Mục tiêu:** Dataset phát triển AI đo huyết áp từ radar 60 GHz, bao phủ nhiều độ tuổi, giới tính và mức huyết áp, có thể train và đánh giá offline.

## Kế hoạch tuyển 85 người

Dùng 4 bảng chính để in ra và theo dõi trong quá trình tuyển người. Mục tiêu là biết ngay đang cần tìm kiểu người nào, đã có bao nhiêu và khi nào phải ngừng nhận nhóm phổ biến.

Trong kế hoạch này:

- Mỗi người chỉ chiếm 1 suất trong tổng 85 người.
- Mỗi người được xếp vào đúng 1 nhóm tuyển chính: Dễ, Trung bình hoặc Khó.
- Một người có thể đồng thời đáp ứng nhiều điều kiện SBP/DBP, được ghi nhận trong bảng kiểm tra phụ (Bảng 3).
- 85 người là mục tiêu dữ liệu hoàn chỉnh và hợp lệ, không nhất thiết là 85 người đầu tiên đăng ký.

### Bảng 1 — Phân bổ 85 suất tuyển người

**40 dễ · 25 vừa · 20 khó**

| Nhóm           | Mục tiêu | Đã nhận | Còn thiếu | Nguồn tìm kiếm                                         |
| -------------- | -------- | ------- | --------- | ------------------------------------------------------ |
| A — Dễ         | 40       |         |           | Sinh viên đại học, thạc sĩ                             |
| B — Trung bình | 25       |         |           | Sinh viên có BP tăng, nghiên cứu sinh, nhân viên trường |
| C — Khó        | 20       |         |           | Tuyển chuyên biệt, phối hợp cơ sở y tế                 |
| **Tổng**       | **85**   |         |           |                                                        |

*Phân bổ quản lý tuyển mẫu đề xuất, không phải tỷ lệ bắt buộc của TFDA.*

> **Quy tắc:** Khi nhóm A đủ 40 người, chuyển ứng viên tương tự vào danh sách dự phòng, thay vì để họ chiếm suất của nhóm B và C.

### Bảng 2 — Cần tìm những người có đặc điểm nào?

| Ưu tiên        | Điều kiện phân loại một người                                                              | Ví dụ BP                            | Cách tìm                                         |
| -------------- | ------------------------------------------------------------------------------------------ | ----------------------------------- | ------------------------------------------------ |
| A — Dễ         | Tuổi 18–29, SBP 101–139 **và** DBP 61–84                                                   | 120/75                              | Sinh viên thông thường                           |
| B — Trung bình | Tuổi ≥30 có BP thường; **hoặc** bất kỳ tuổi nào có SBP 140–159 hay DBP 85–99, nhưng chưa thuộc C | 135/80 ở tuổi 35; 145/90 ở tuổi 24 | Nhân viên, học viên lớn tuổi, người có BP tăng   |
| C — Khó        | SBP ≤100, SBP ≥160, DBP ≤60 **hoặc** DBP ≥100; cũng ưu tiên người ≥40 có BP tăng           | 98/58; 165/105                      | Sàng lọc có mục tiêu, liên hệ phòng khám/đơn vị y tế |

**Thứ tự xếp nhóm:** xét C trước, nếu không thì B, cuối cùng mới A. Như vậy không đếm trùng suất.

Ví dụ:

- Người 45 tuổi, BP 165/105 → nhóm **C**, chỉ chiếm một suất.
- Người 45 tuổi, BP 125/80 → nhóm **B**.

*Các mức độ khó phản ánh khả năng tuyển tại trường, không phải mức độ nặng bệnh lý chính thức.*

### Bảng 3 — Các ngưỡng huyết áp cần chủ động săn

Đây là bảng quan trọng nhất để biết còn thiếu ca nào, kể cả khi đã tuyển đủ số người của nhóm B hoặc C.

Theo ISO 81060-2:2018, nghiên cứu theo phương pháp tham chiếu nghe mạch yêu cầu ít nhất 85 người và 255 cặp đo BP hợp lệ. Các tỷ lệ BP được tính trên lần đo tham chiếu, không phải số người.

| Điều kiện               | Mốc người để săn\* | Đã có người | Còn thiếu | Số readings ISO tối thiểu |
| ----------------------- | ------------------ | ----------- | --------- | ------------------------- |
| SBP ≤100                | 5                  |             |           | 13                        |
| SBP ≥160                | 5                  |             |           | 13                        |
| DBP ≤60                 | 5                  |             |           | 13                        |
| DBP ≥100                | 5                  |             |           | 13                        |
| SBP ≥140 (bao gồm ≥160) | 17                 |             |           | 51                        |
| DBP ≥85 (bao gồm ≥100)  | 17                 |             |           | 51                        |

\*Các mốc 5 và 17 người chỉ là quy đổi lý tưởng khi mỗi người cung cấp đúng 3 readings đạt ngưỡng. Chúng không phải yêu cầu theo đầu người của ISO và có thể thiếu nếu readings dao động.

Ví dụ người 45 tuổi, BP 165/105 sẽ:

- Chiếm 1 suất nhóm C.
- Được ghi vào cả SBP ≥140, SBP ≥160, DBP ≥85 và DBP ≥100.
- Không bị tính thành 4 người.

> Nếu nhóm C đã đủ 20 nhưng vẫn thiếu người DBP ≥100, vẫn phải ưu tiên tìm người phù hợp với ngưỡng đó. Có thể điều chỉnh số suất A/B/C; không nên coi ba quota nhóm là điều kiện quan trọng hơn sáu ngưỡng huyết áp.

Vì radar không tiếp xúc không nằm trực tiếp trong phạm vi thiết bị cuff của ISO 81060-2, cần xác nhận tiêu chí thẩm định thực tế với TFDA/CDE.

> Nguồn: ISO 81060-2:2018 — *Non-invasive sphygmomanometers — Part 2: Clinical investigation of automated measurement type* (standards.iteh.ai).

### Bảng 4 — Chỉ tiêu tuổi và giới tính

Vì nguồn tuyển chính là trường đại học, kế hoạch không áp đặt người từ 40 tuổi trở lên.

| Chỉ tiêu   | Mục tiêu | Đã nhận | Còn thiếu |
| ---------- | -------- | ------- | --------- |
| Nam        | 57       |         |           |
| Nữ         | 28       |         |           |
| Tuổi 18–24 | 30       |         |           |
| Tuổi 25–29 | 40       |         |           |
| Tuổi 30–39 | 15       |         |           |

Tuổi và giới tính là hai cách phân loại của cùng 85 người. Theo ISO 81060-2, ít nhất 30% người tham gia phải thuộc mỗi giới (57/28 → 67.1% / 32.9%), nhưng không bắt buộc có người ≥40 tuổi trong nghiên cứu người lớn thông thường.

Nếu tuyển được người trên 39 tuổi, có thể chấp nhận rồi điều chỉnh quota tuổi; không cần loại người đó chỉ vì bảng đang tập trung vào 18–39.

## Data Collection Protocol — 70 min per participant

Exact sequence for each posture:

**Stairs (5 min) → Omron #1 → Radar 50 cm → Omron #2 → Radar 100 cm → Omron #3 → Radar 30 cm → Omron #4**

- Each radar segment: 4 min
- Each Omron reading: 1 min
- Radar distance adjustment: 30 s each
- Repeat for Sitting → Standing → Supine

### Collection schedule

| Time        | Activity                    | Distance | Omron |
| ----------- | --------------------------- | -------- | ----- |
| 00:00–04:00 | Equipment setup             | 50 cm    | —     |
| 04:00–09:00 | Stairs #1                   | —        | —     |
| 09:00–10:00 | Sitting — post-exercise BP  | 50 cm    | #1    |
| 10:00–14:00 | Sitting — radar             | 50 cm    | —     |
| 14:00–15:00 | Sitting — BP                | —        | #2    |
| 15:00–15:30 | Adjust radar                | 100 cm   | —     |
| 15:30–19:30 | Sitting — radar             | 100 cm   | —     |
| 19:30–20:30 | Sitting — BP                | —        | #3    |
| 20:30–21:00 | Adjust radar                | 30 cm    | —     |
| 21:00–25:00 | Sitting — radar             | 30 cm    | —     |
| 25:00–26:00 | Sitting — BP                | —        | #4    |
| 26:00–31:00 | Stairs #2                   | —        | —     |
| 31:00–32:00 | Standing — post-exercise BP | 50 cm    | #1    |
| 32:00–36:00 | Standing — radar            | 50 cm    | —     |
| 36:00–37:00 | Standing — BP               | —        | #2    |
| 37:00–37:30 | Adjust radar                | 100 cm   | —     |
| 37:30–41:30 | Standing — radar            | 100 cm   | —     |
| 41:30–42:30 | Standing — BP               | —        | #3    |
| 42:30–43:00 | Adjust radar                | 30 cm    | —     |
| 43:00–47:00 | Standing — radar            | 30 cm    | —     |
| 47:00–48:00 | Standing — BP               | —        | #4    |
| 48:00–53:00 | Stairs #3                   | —        | —     |
| 53:00–54:00 | Supine — post-exercise BP   | 50 cm    | #1    |
| 54:00–58:00 | Supine — radar              | 50 cm    | —     |
| 58:00–59:00 | Supine — BP                 | —        | #2    |
| 59:00–59:30 | Adjust radar                | 100 cm   | —     |
| 59:30–63:30 | Supine — radar              | 100 cm   | —     |
| 63:30–64:30 | Supine — BP                 | —        | #3    |
| 64:30–65:00 | Adjust radar                | 30 cm    | —     |
| 65:00–69:00 | Supine — radar              | 30 cm    | —     |
| 69:00–70:00 | Supine — BP                 | —        | #4    |

### Summary

| Component                 | Per participant      | 85 participants |
| ------------------------- | -------------------- | --------------- |
| Setup                     | 4 min                | —               |
| Stairs                    | 15 min               | —               |
| Radar                     | 9 × 4 = 36 min       | 765 segments    |
| Omron                     | 3 × 4 = 12 readings  | 1,020 readings  |
| Distance adjustment       | 6 × 30 s = 3 min     | —               |
| Total time                | 70 min               |                 |
| Total radar data          | 36 min               | 51 hours        |

### Data coverage per participant

| Posture  | 30 cm | 50 cm | 100 cm |
| -------- | ----- | ----- | ------ |
| Sitting  | 4 min | 4 min | 4 min  |
| Standing | 4 min | 4 min | 4 min  |
| Supine   | 4 min | 4 min | 4 min  |

> **Assumptions:** The radar is moved back to 50 cm while the participant is on the stairs, and the move to the supine position is finished before the first Omron reading of that posture. If not, add time for repositioning.

> **What changed:** No Omron reading is taken during a 4-minute radar segment. Each posture has exactly 4 Omron readings, and each reading between two consecutive distances is shared by both segments (it is the "after" reading of one segment and the "before" reading of the next).

The 70-minute schedule has no slack time and assumes each Omron reading takes exactly 1 minute. The three stair bouts apply only to participants who are medically eligible; do not push anyone to exercise in order to fill a blood-pressure quota.

Consent and full screening should be finished before this window whenever possible. If an Omron reading or a posture change takes longer than planned, prioritise data validity and safety over keeping to the clock.

### Data check before the participant leaves

This check runs after 70:00 and is not included in the 70-minute schedule.

- [ ] 9 radar segments × 4 min (3 postures × 30 / 50 / 100 cm)
- [ ] Each segment labelled with posture and distance
- [ ] Raw ADC saved with timestamps
- [ ] 12 Omron readings (4 per posture) saved with timestamps
- [ ] Metadata complete, including which stair bouts were done or skipped

Reference BP for each posture must follow the chosen protocol and carry timestamps linked to the radar recording.

## Chia train và test sau khi thu thập

Với 85 người, nên báo cáo hai dạng đánh giá khác nhau:

| Đánh giá                 | Cách làm                                                                 |
| ------------------------ | ------------------------------------------------------------------------ |
| Personalized test        | Train/hiệu chuẩn trên phần đầu, test trên đoạn riêng của cùng người      |
| Subject-independent LOPO | Train 84 người, test một người chưa xuất hiện trong training, lặp 85 lần |
| Prospective pilot        | Sau khi khóa model, thử thêm 15 người mới                                |

Hai cách đầu dùng cho phát triển và kiểm tra nội bộ. Đoạn test của cùng người không thể được mô tả là kiểm định độc lập trên người chưa biết.

Hướng dẫn AI/ML của TFDA cũng phân biệt dữ liệu training và testing, yêu cầu tránh sử dụng dữ liệu training làm dữ liệu test trong đánh giá hiệu năng. Phạm vi áp dụng cụ thể với radar BP cần xác nhận.

> Nguồn: Taiwan Food and Drug Administration (www.fda.gov.tw).

## Chốt kế hoạch tuyển mẫu

| Thành phần          | Mục tiêu cuối                                          |
| ------------------- | ------------------------------------------------------ |
| Tổng số             | 85 người có dữ liệu hợp lệ                             |
| Nhóm tuyển          | A 40 / B 25 / C 20 (điều chỉnh được theo Bảng 3)       |
| Nam                 | 57                                                     |
| Nữ                  | 28                                                     |
| Tuổi                | 18–24: 30 · 25–29: 40 · 30–39: 15; nhận thêm >39 nếu có |
| Ngưỡng BP           | 6 ngưỡng ISO ở Bảng 3 (tính theo readings)             |
| Thời gian mỗi người | 70 phút (chưa có slack time)                           |
| Tư thế chính        | Ngồi, đứng, nằm                                        |
| Khoảng cách radar   | 30 / 50 / 100 cm, 9 đoạn × 4 phút mỗi người            |
| Omron               | 12 lần/người (4 lần mỗi tư thế, không đo trong lúc thu radar) |
| Radar               | TI IWR6843AOP, raw complex I/Q                         |
| Dữ liệu tham chiếu  | BP đo theo protocol, có timestamp                      |
| Phát triển model    | Personalized + LOPO                                    |
| Kiểm tra bổ sung    | 15 người mới sau khi khóa model                        |

Kế hoạch này tối ưu theo giới hạn tuyển 85 người, nhưng 85 là số người có dữ liệu hợp lệ, không phải chỉ 85 người đã đến phòng. Nếu có dữ liệu hỏng hoặc không đạt quota readings thì giới hạn 85 người có thể không đáp ứng được mục tiêu.

Ngoài ra, bảng hiện tại chưa phải hồ sơ TFDA hoàn chỉnh: việc chọn thiết bị tham chiếu, phương pháp ghép cặp đo, phạm vi tư thế được công bố, quy trình thẩm định độc lập và yêu cầu đạo đức nghiên cứu vẫn cần được khóa trước khi thu dữ liệu chính thức.
