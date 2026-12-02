/*
 * CANTEEN RUSH AI — CONFIG (một nguồn duy nhất cho mọi tham số)
 *
 * Model assets:
 *   public/model/canteen_rush.onnx
 *   public/model/labels.json
 *
 * ONNX input: raw waveform [1, sampleRate * windowSeconds] = [1, 32000]
 * ONNX output: logits (số lớp bằng số nhãn trong labels.json)
 * Log-Mel nằm bên trong ONNX, không tính lại ở JavaScript.
 */
window.CANTEEN_RUSH_CONFIG = {
  modelUrl: "public/model/canteen_rush.onnx",
  labelsUrl: "public/model/labels.json",
  inputType: "raw_audio",

  sampleRate: 16000,
  windowSeconds: 1.2, // PHẢI bằng WINDOW_SEC trong training/config.py

  // Ngưỡng năng lượng để bắt đầu/kết thúc câu nói.
  // Chỉnh theo số hiện ở "rmsValue": cao hơn ồn nền ~3 lần, thấp hơn giọng nhỏ nhất.
  rmsThreshold: 0.008,

  // Ngưỡng khởi đầu; cần hiệu chỉnh bằng audio thực tế.
  confidenceThreshold: 0.60,
  // Nhận sai món chỉ bị trừ mạng khi model rất chắc chắn.
  wrongConfidence: 0.85,

  // Phát hiện câu nói (VAD), đơn vị giây.
  vad: {
    silenceDuration: 0.3,      // im lặng bao lâu thì coi là nói xong
    trailingSilence: 0.1,      // giữ lại một chút khoảng lặng ở cuối
    minSpeechDuration: 0.3,    // loại tiếng click, ho, gõ phím
    maxUtteranceDuration: 3.5,
    preRollSeconds: 0.2
  },

  // Dữ liệu train là thu thô nên mặc định tắt các bộ xử lý của trình duyệt.
  // Thử bật từng cái để so độ chính xác.
  micFx: {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false
  },

  // Người chơi nói "Không có!" khi khách gọi món ngoài menu.
  rejectLabel: "khong_co",
  // Câu nói không thuộc các lớp đã định nghĩa.
  unknownLabel: "unknown"
};