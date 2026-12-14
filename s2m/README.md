# s2m — từ dữ liệu radar thô tới input của mô hình, thành một video MP4

Làm theo `05_README_Signal_to_Model.pdf` (hệ thống "5min" v8.2 đã triển khai). Lấy một đoạn đo của buổi B1 (9 điểm,
`recordings/b1`), xử lý từ `adc_data.bin` tới SBP/DBP. Kết quả là **một file MP4** dựng bằng Remotion, có giọng đọc
tiếng Anh và phụ đề, khoảng 6 phút, 1920×1080. Mỗi bước được kể theo thứ tự: làm gì, ra gì, nghĩa là gì; con số chỉ
nêu ở cuối khi cần. Một thẻ bên phải màn hình hiện ba ý này theo lời đọc.

- Phần 1, vật lý (9 bước, hình minh hoạ khái niệm cùng dữ liệu thật): chirp FMCW, mũi tên I/Q, range FFT, 12 anten
  và 200 frame/s, tìm ngực theo chuyển động, vòng tròn I/Q (fit tâm), góc → milimét, nhịp thở và nhịp tim, một nhịp
  tim và mô hình Windkessel.
- Phần 2, mô hình (3 bước): ảnh phổ khoảng cách × tần số, tensor đầu vào của 9 mạng (khối 3D), bên trong mạng và
  ensemble ra SBP/DBP.
- Tổng kết: những điều rút ra từ nghiên cứu 15 người.

```powershell
.\RadarS2M.bat                     # mở MP4 của lần chạy gần nhất
.\RadarS2M.bat run                 # chạy lại: Ha, điểm P5, đoạn 30 s bắt đầu 60 s sau khi bật radar, + cả 9 điểm, rồi dựng MP4
.\RadarS2M.bat run --session <session folder name> --point P2
.\RadarS2M.bat video               # chỉ dựng lại MP4 từ lần chạy gần nhất
```

Video ra ở `s2m/out/<buổi>_<điểm>/walkthrough.mp4`.

| File | Việc |
|---|---|
| `frontend.py` | Các bước A.2–A.10 của PDF, viết lại bằng numpy theo công thức: giải mã, range FFT 3 lưới, bù HPF, 9 reading, cửa sổ, multitaper, bin ngực, vùng cắt |
| `bridge.py` | Nạp code `fivemin` và trọng số v8.2 từ `D:\MMWAVE\hand-over\04- Deep Learning Models` (chỉ đọc), đọc buổi B1 |
| `pipeline.py` | Chạy từng bước, so `frontend.py` với front end đã triển khai, gắn hook vào 9 mạng (input + shape từng lớp), ghi `out/<buổi>_<điểm>/steps.npz`, `trace.json` |
| `remotion_data.py` | Xuất dữ liệu của một lần chạy cho Remotion: `remotion/public/run/data.json` + ảnh heatmap PNG |
| `narration.py` | Lời đọc tiếng Anh (các con số lấy từ `data.json`), mỗi câu một file MP3 qua `edge-tts` (giọng `en-US-AndrewNeural`, +15%), ghi `remotion/public/voice/voice.json` với thời điểm từng câu |
| `remotion/` | Dự án Remotion (React): `src/physics.tsx` mở đầu + phần 1, `src/models.tsx` phần 2 + tổng kết, `src/kit.tsx` khung cảnh, thẻ làm gì/ra gì/nghĩa là gì, phụ đề, biểu đồ; `src/Video.tsx` ghép thành composition `Walkthrough` |
| `videos.py`, `app/` | Bản cũ: 15 clip matplotlib riêng lẻ và trang xem trên trình duyệt (không còn dùng trong `RadarS2M.bat`) |

Xem thử hoặc sửa từng cảnh trong Remotion Studio: `cd s2m\remotion` rồi `npx remotion studio` (mỗi bước cũng là một
composition riêng trong thư mục "Steps").

Kiểm tra trên Ha P5 (6000 frame): `frontend.py` cho kết quả giống front end đã triển khai đến từng bit, sai khác tối đa
bằng 0 với lưới 512/1024/2048, m40, hf, sbp_c40 và beat token. A.11–A.13 (xr/xra/bsm, tách nhịp, ứng viên ngực) gọi
thẳng hàm đã triển khai.

Môi trường: `D:\miniconda\envs\radar-gpu` (đã cài thêm `pandas` cho code `fivemin`), chạy trên CPU; Node.js (đã thử
v22) cho Remotion.
