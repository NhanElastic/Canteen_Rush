
/*
 * CANTEEN RUSH AI — MODEL CONFIG
 *
 * Model assets:
 *   public/model/canteen_rush.onnx
 *   public/model/labels.json
 *
 * ONNX input: raw waveform [1, 19200]
 * ONNX output: 12 logits
 */
window.CANTEEN_RUSH_CONFIG = {
  modelUrl: "public/model/canteen_rush.onnx",
  labelsUrl: "public/model/labels.json",

  sampleRate: 16000,
  windowSeconds: 1.2,
  windowSamples: 19200,

  inferenceEveryMs: 250,
  rmsThreshold: 0.012,

  // Ngưỡng khởi đầu để thử nghiệm; cần hiệu chỉnh bằng audio thực tế.
  confidenceThreshold: 0.60,

  nFft: 512,
  winLength: 400,
  hopLength: 160,
  melBands: 64,
  minFrequency: 80,
  maxFrequency: 7600,

  // Các món có thể xuất hiện trong menu.
  menuLabels: [
    "banh_mi",
    "bun_cha",
    "coca",
    "com_tam",
    "ga_ran",
    "goi_cuon",
    "mien_ga",
    "nem_ran",
    "pepsi",
    "tra_da",
  ],

  // Người chơi nói "Không có!" khi khách gọi món ngoài menu.
  rejectLabel: "khong_co",

  // Món ăn/câu nói không thuộc các lớp đã định nghĩa.
  unknownLabel: "unknown",

  // Model tự tính Log-Mel bên trong ONNX.
  // Không tính Log-Mel lần nữa ở JavaScript.
  inputType: "raw_audio"
};
