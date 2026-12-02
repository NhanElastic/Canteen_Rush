Đặt model đã export vào thư mục này:
- canteen_rush.onnx
- labels.json

labels.json nên là mảng theo đúng thứ tự output của ONNX, ví dụ:
["com_tam", "bun_bo", "tra_sua", "khong_co", "nen_tieng_on"]

LƯU Ý QUAN TRỌNG:
Tài liệu dự án hiện có một số chỗ chưa thống nhất về danh sách class. Hãy dùng labels.json được export cùng checkpoint/model thực tế và bảo đảm thứ tự class khớp với output ONNX.
