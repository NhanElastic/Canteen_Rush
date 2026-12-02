# Canteen Rush AI — Voice Keyword Spotting Game

Website tĩnh HTML/CSS/JavaScript, thiết kế Gaming, tối ưu mobile và GitHub Pages.

## Tính năng
- 5 phần nội dung: giới thiệu, trải nghiệm AI, hướng dẫn, AI sai khi nào, thành viên.
- Hai chế độ: Canteen Rush Game và Test AI.
- Microphone + Web Audio API, resampling về 16 kHz.
- Ring buffer 1.2 giây, RMS gate, suy luận mỗi 250 ms.
- ONNX Runtime Web chạy WASM trong trình duyệt.
- Hiển thị xác suất từng lớp và ngưỡng 72%.
- Game có điểm, combo, patience bar và 3 lượt vi phạm.

## Cấu trúc
```text
index.html
css/style.css
js/config.js
js/app.js
model/canteen_rush.onnx
model/labels.json
```

## Thêm model
Copy model đã export và labels vào `model/`:
- `model/canteen_rush.onnx`
- `model/labels.json`

Ví dụ `labels.json`:
```json
["com_tam", "bun_bo", "tra_sua", "khong_co", "nen_tieng_on"]
```
Thứ tự phải trùng chính xác thứ tự class trong output ONNX.

## Chú ý về preprocessing / tensor shape
Ứng dụng hiện có pipeline JavaScript tạo Log-Mel 64 bands từ waveform mono 16 kHz, 1.2 giây, với FFT 512, window 400, hop 160, chuẩn hóa từng mẫu. Input tensor mặc định là `[1, 1, 64, frames]`.

**Cần xác nhận tensor input của file ONNX thực tế** bằng `session.inputMetadata` hoặc Netron. Nếu ONNX đã bao gồm LogMelExtractor bên trong và nhận waveform, đổi `inputType` thành `"raw_audio"` trong `js/config.js` và kiểm tra input shape tương ứng. Nếu cách padding/center của LogMelExtractor trong PyTorch khác với preprocessing JS, cần đồng bộ để kết quả trên web khớp với Python.

## Chạy local
Microphone yêu cầu HTTPS hoặc localhost:
```bash
python3 -m http.server 8000
```
Mở `http://localhost:8000`.

## Deploy GitHub Pages
1. Đưa `index.html`, `css/`, `js/`, `model/` lên root branch `main`.
2. GitHub → Settings → Pages.
3. Build and deployment: Deploy from a branch.
4. Branch `main`, folder `/ (root)`, Save.
5. Mở URL GitHub Pages qua HTTPS.

## Thông tin nhóm cần cập nhật
- Thay tên Thành viên 2–5 ở section `#team`.
- Bổ sung poster/QR khi có.
- Có thể cập nhật số liệu V1/V2 sau khi đối chiếu bảng Google Sheets thực tế.

## Các điểm cần xác nhận trong tài liệu dự án
Tài liệu có mâu thuẫn giữa bảng class minh họa (liệt kê 6 nhãn: pho, com_tam, khong_co, nen_tieng_on, bun_cha, goi_cuon) và phần game/test plan (5 nhãn: com_tam, bun_bo, tra_sua, khong_co, nen_tieng_on). Ngoài ra phần mô tả bài toán ghi 5 lớp. Website lấy nhãn thật từ `labels.json`; game hiện dùng 5 nhãn ở phần game/test plan. Hãy đồng bộ với model thực tế trước khi demo.

Một điểm cần kiểm tra thêm: phần mô tả ghi inference dưới 50 ms nhưng website dùng lịch kiểm tra mỗi 250 ms; đây là hai thông số khác nhau (độ trễ suy luận và chu kỳ kiểm tra).
