/*
 * CANTEEN RUSH AI — MODEL CONFIG
 *
 * Model assets expected:
 *   model/canteen_rush.onnx
 *   model/labels.json
 *
 * IMPORTANT:
 * The project brief contains an inconsistency in the illustrative class table.
 * This demo reads labels.json as the source of truth for model output order.
 * The game class IDs below follow the five gameplay labels described in sections 4–5.
 */
window.CANTEEN_RUSH_CONFIG = {
  modelUrl: "public/model/canteen_rush.onnx",
  labelsUrl: "public/model/labels.json",
  sampleRate: 16000,
  windowSeconds: 1.2,
  inferenceEveryMs: 250,
  rmsThreshold: 0.012,
  confidenceThreshold: 0.72,
  nFft: 512,
  winLength: 400,
  hopLength: 160,
  melBands: 64,
  minFrequency: 80,
  maxFrequency: 7600,

  // Gameplay labels described in the game design and test plan.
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
  rejectLabel: "khong_co",
  noiseLabel:   "unknown",

  // Change this if the exported ONNX model expects a different input tensor.
  // "logmel" creates [1, 1, 64, frames] from the 1.2s waveform.
  inputType: "raw_audio"
};
