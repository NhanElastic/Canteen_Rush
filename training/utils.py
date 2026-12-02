import json
import math
import random
import shutil
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
import subprocess

from training.config import (
    DATA_ROOT,
    EXPORT_DIR,
    NUM_SAMPLES,
    RAW_COLLECTED_DIR,
    SAMPLE_RATE,
    SEED,
    VALID_EXTS,
)

def convert_to_wav_16k(src: Path, dst: Path):
    """Chuyển mọi định dạng (wav, m4a, mp3, ogg, flac, aac) về WAV 16 kHz mono."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
        check=True,
    )

def split_audio_dataset(
    source_dir: Path = RAW_COLLECTED_DIR,
    output_dir: Path = DATA_ROOT,
    train_ratio: float = 0.8,
    seed: int = SEED,
):
    if not source_dir.exists():
        print(f"Không tìm thấy '{source_dir}'. Hãy đặt các thư mục lớp vào đây trước.")
        return

    if output_dir.exists():
        shutil.rmtree(output_dir)

    random.seed(seed)
    class_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])

    if not class_dirs:
        print(f"Không tìm thấy thư mục lớp trong '{source_dir}'.")
        return

    total_train, total_val = 0, 0
    print(f"{'Lớp (Class)':<18} | {'Tổng':>5} | {'Train (80%)':>11} | {'Val (20%)':>9}")
    print("-" * 54)

    for class_dir in class_dirs:
        class_name = class_dir.name
        files = sorted(
            [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS]
        )

        if not files:
            print(f"{class_name:<18} | {'0':>5} | {'0':>11} | {'0':>9}  (Trống)")
            continue

        random.shuffle(files)
        split_index = int(len(files) * train_ratio)
        if split_index == len(files) and len(files) > 1:
            split_index -= 1

        train_files = files[:split_index]
        val_files = files[split_index:]

        for subset_name, subset_files in [("train", train_files), ("val", val_files)]:
            subset_dir = output_dir / subset_name / class_name
            subset_dir.mkdir(parents=True, exist_ok=True)
            for i, src_file in enumerate(subset_files, start=1):
                safe_name = f"{class_name}_{i:03d}.wav"
                try:
                    convert_to_wav_16k(src_file, subset_dir / safe_name)
                except subprocess.CalledProcessError:
                    print(f"Bỏ qua file lỗi: {src_file}")
                    
        total_train += len(train_files)
        total_val += len(val_files)
        print(f"{class_name:<18} | {len(files):>5} | {len(train_files):>11} | {len(val_files):>9}")

    print("-" * 54)
    print(f"{'Tổng cộng (Total)':<18} | {total_train + total_val:>5} | {total_train:>11} | {total_val:>9}")

def load_and_trim_audio(file_path: Path, is_unknown: bool = False) -> np.ndarray | None:
    wav, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    if len(wav) < 1600:
        return None

    if not is_unknown:
        _, (start, end) = librosa.effects.trim(wav, top_db=35)
        pad = int(0.1 * SAMPLE_RATE)
        start = max(0, start - pad)
        end = min(len(wav), end + pad)
        if end - start >= 1600:
            wav = wav[start:end]

    return wav.astype(np.float32)

def _noise_fill(peak: float, is_train: bool) -> np.ndarray:
    rel = random.uniform(0.005, 0.03) if is_train else 0.015
    return (np.random.randn(NUM_SAMPLES) * peak * rel).astype(np.float32)

def fit_to_window(wav: np.ndarray, is_unknown: bool = False, is_train: bool = False) -> np.ndarray:
    if len(wav) >= NUM_SAMPLES:
        slack = len(wav) - NUM_SAMPLES
        if is_unknown:
            start = random.randint(0, slack) if is_train else 0
        else:
            # Lệch về cuối: phần quyết định của cụm nằm ở cuối
            start = random.randint(slack // 2, slack) if is_train else slack // 2
        return wav[start:start + NUM_SAMPLES].copy()

    peak = float(np.abs(wav).max()) + 1e-6
    out = _noise_fill(peak, is_train)
    max_offset = NUM_SAMPLES - len(wav)
    offset = random.randint(0, max_offset) if is_train else max_offset // 2
    out[offset:offset + len(wav)] = wav
    return out

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def export_onnx(model: nn.Module, class_names: list[str]):
    model.to("cpu").eval()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = EXPORT_DIR / "canteen_rush.onnx"
    labels_path = EXPORT_DIR / "labels.json"

    dummy_input = torch.randn(1, NUM_SAMPLES, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["waveform"],
        output_names=["logits"],
        dynamic_axes={"waveform": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Đã xuất ONNX ({size_mb:.2f} MB) -> {onnx_path}")
    print(f"Đã xuất nhãn -> {labels_path}")