# Canteen Rush AI

Canteen Rush AI là trò chơi nhận diện từ khóa tiếng Việt bằng giọng nói. Người chơi nghe yêu cầu của khách rồi đọc tên món hoặc nói “Không có” nếu món không có trong thực đơn. Mô hình ONNX chạy trực tiếp trên trình duyệt bằng ONNX Runtime Web và WebAssembly; ứng dụng không cần backend để nhận diện.

## Tính năng

- Chơi game với điểm số, combo, thời gian chờ và giới hạn lỗi.
- Chế độ **Test AI** để xem xác suất dự đoán của từng lớp.
- Nhấn giữ nút push-to-talk hoặc phím **Space** để nói; thả ra để gửi âm thanh. Có thể chuyển sang VAD tự động.
- Xử lý âm thanh mono 16 kHz, cửa sổ 1,2 giây (19.200 mẫu).
- Chạy mô hình ONNX ngay trên thiết bị.

## Chạy website

Microphone chỉ hoạt động trên `localhost` hoặc trang HTTPS. Từ thư mục gốc của dự án, chạy máy chủ tĩnh:

```powershell
python -m http.server 8000
```

Mở <http://localhost:8000>, cấp quyền microphone, bật microphone rồi bắt đầu chơi. Trong chế độ push-to-talk, giữ nút **GIỮ ĐỂ NÓI** hoặc phím **Space** trong lúc nói và thả ra để gửi.

Website tải ONNX Runtime Web và Google Fonts từ CDN nên cần kết nối Internet để tải các tài nguyên này. Model và nhãn được phục vụ từ thư mục `public/model/`.

### Tùy chọn microphone

- Push-to-talk được bật mặc định. Đặt `pushToTalk: false` trong `js/config.js` hoặc thêm `?vad=auto` vào URL để dùng VAD tự động.
- Thêm `?fx=off` vào URL để tắt echo cancellation, noise suppression và auto gain control của trình duyệt khi cần kiểm thử.
- Trong game, lớp có xác suất cao nhất được đối chiếu trực tiếp với đơn; không đặt ngưỡng confidence để xác nhận hoặc tính lỗi. Lớp `unknown` được bỏ qua.

## Nhãn của model

Thứ tự lớp đầu ra phải khớp với `public/model/labels.json`:

```text
banh_mi, bun_cha, coca, com_tam, ga_ran, goi_cuon,
khong_co, mien_ga, nem_ran, pepsi, tra_da, unknown
```

`khong_co` là từ khóa từ chối món; `unknown` đại diện cho giọng nói không thuộc các lớp đã học. Khi thay model, hãy thay đồng thời `canteen_rush.onnx` và `labels.json` bằng các file được export cùng nhau.

## Cấu trúc dự án

```text
.
├── index.html                   # Giao diện và nội dung website
├── css/
│   └── style.css                # Giao diện responsive
├── js/
│   ├── app.js                   # Microphone, suy luận và logic game
│   └── config.js                # URL model, nhãn và tham số âm thanh
├── images/                      # Ảnh món ăn dùng trong game
├── public/
│   └── model/
│       ├── canteen_rush.onnx    # Model inference trên trình duyệt
│       └── labels.json          # Thứ tự nhãn tương ứng với output model
├── notebooks/
│   └── train.ipynb              # Notebook thử nghiệm
└── training/
    ├── config.py                # Cấu hình dữ liệu và huấn luyện
    ├── dataset.py               # Dataset và augmentation
    ├── generate_tts_data.py     # Sinh dữ liệu giọng nói tổng hợp
    ├── train.py                 # Chia dữ liệu, huấn luyện và export
    ├── utils.py                 # Tiền xử lý âm thanh và tiện ích ONNX
    ├── models/
    │   ├── audio_frontend.py    # Log-Mel và SpecAugment
    │   └── ds_cnn.py            # Kiến trúc DS-CNN
    └── scripts/
        └── validate_onnx.py     # So sánh output PyTorch và ONNX
```

## Huấn luyện model

### 1. Cài công cụ

Cần Python 3.10 trở lên và FFmpeg trong `PATH`. Tạo môi trường ảo và cài các thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r training\requirements.txt
```

FFmpeg được dùng để chuyển đổi file âm thanh. Nếu sinh dữ liệu TTS, cần kết nối Internet để gọi Edge TTS.

### 2. Chuẩn bị dữ liệu

Đặt các bản ghi âm theo thư mục tên lớp trong `training/raw_collected/`. Các định dạng được nhận: WAV, M4A, MP3, OGG, FLAC và AAC.

```text
training/
└── raw_collected/
    ├── banh_mi/
    │   ├── recording_01.wav
    │   └── recording_02.m4a
    ├── bun_cha/
    ├── ...
    └── unknown/
```

Tên mỗi thư mục lớp phải khớp với nhãn mong muốn trong model. Lớp `unknown` chứa âm thanh ngoài từ khóa mục tiêu.

Có thể tạo thêm dữ liệu tổng hợp bằng Edge TTS. Mặc định script tạo 30 mẫu cho mỗi lớp và lưu vào `training/raw_collected/`:

```powershell
python training\generate_tts_data.py --samples-per-class 30
```

Có thể truyền thư mục tiếng ồn thực tế để trộn vào các mẫu:

```powershell
python training\generate_tts_data.py `
  --samples-per-class 30 `
  --noise-dir training\noise
```

Script hỗ trợ thêm `--output-dir`, `--concurrency`, `--seed` và `--no-unknown`. Các file tiếng ồn trong `--noise-dir` có thể là WAV, FLAC hoặc OGG.

### 3. Huấn luyện và export

Từ thư mục gốc, chạy:

```powershell
python training\train.py
```

Lệnh này tự chia dữ liệu theo từng lớp thành train/validation (mặc định 80/20, seed 42), chuyển đổi sang WAV mono 16 kHz, huấn luyện DS-CNN và export model tốt nhất.

> **Lưu ý:** mỗi lần chạy `train.py`, bước chia dữ liệu sẽ xóa và tạo lại `training/raw_audio/`. Không đặt dữ liệu gốc duy nhất trong thư mục này; hãy giữ dữ liệu nguồn trong `training/raw_collected/`.

Model nhận waveform 19.200 mẫu. Frontend bên trong model tạo Log-Mel 64 bands (FFT 512, cửa sổ 400 mẫu, hop 160), chuẩn hóa đặc trưng rồi đưa qua DS-CNN. Dữ liệu train được cắt/đệm về đúng độ dài và augmentation gồm thay đổi gain, nhiễu Gaussian và SpecAugment.

Kết quả được lưu tại:

```text
training/outputs/
├── best_canteen.pth
├── best_val_metrics.json
├── best_confusion_matrix.csv
└── history.json
```

Các file deploy cho website được ghi vào `public/model/`:

```text
public/model/
├── canteen_rush.onnx
└── labels.json
```

### 4. Kiểm tra export ONNX

Sau khi đã huấn luyện và có dữ liệu validation, chạy:

```powershell
python -m training.scripts.validate_onnx
```

Script so sánh dự đoán từ checkpoint PyTorch và model ONNX trên cùng tập validation, sau đó báo prediction agreement và sai khác logits. Script cần các file trong `training/outputs/`, `training/raw_audio/val/` và `public/model/`.

## Triển khai GitHub Pages

Đây là website tĩnh, không cần build frontend:

1. Đảm bảo `index.html`, `css/`, `js/`, `images/` và `public/model/` nằm trong repository.
2. Trên GitHub, mở **Settings → Pages**.
3. Chọn **Deploy from a branch**, nhánh cần triển khai và thư mục `/ (root)`.
4. Truy cập website qua URL HTTPS do GitHub Pages cung cấp để sử dụng microphone.

## Cấu hình và xử lý sự cố

- **Không bật được microphone:** dùng `localhost` hoặc HTTPS, cấp quyền microphone cho trình duyệt và kiểm tra thiết bị đầu vào.
- **Model không tải:** kiểm tra đường dẫn `modelUrl` và `labelsUrl` trong `js/config.js`, đồng thời đảm bảo hai file trong `public/model/` được deploy.
- **Không có âm thanh khi chia dữ liệu:** cài FFmpeg và xác nhận lệnh `ffmpeg` chạy được trong terminal.
- **TTS thất bại:** kiểm tra Internet và giảm `--concurrency` nếu dịch vụ TTS trả lỗi.
- **Model nhận sai trong môi trường thực tế:** bổ sung dữ liệu từ nhiều người nói, thiết bị và mức ồn khác nhau; tránh chỉ dựa vào mẫu TTS.
