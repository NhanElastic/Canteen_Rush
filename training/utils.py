import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
from scipy import signal

import subprocess
import soundfile as sf

from training.config import (
    DATA_ROOT,
    EXPORT_DIR,
    NUM_SAMPLES,
    RAW_COLLECTED_DIR,
    SAMPLE_RATE,
    SEED,
    VALID_EXTS,
)

def apply_highpass_filter(wav: np.ndarray, cutoff_hz: float = 120.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Lọc bỏ tiếng ù trầm (< 120 Hz) đồng bộ với BiquadFilterNode trên Web."""
    sos = signal.butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return signal.sosfilt(sos, wav).astype(np.float32)

def convert_to_wav_16k(src: Path, dst: Path):
    """Chuyển mọi định dạng (wav, m4a, mp3, ogg, flac, aac) về WAV 16 kHz mono."""
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src),
             "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError("Không tìm thấy ffmpeg. Hãy cài ffmpeg rồi chạy lại.")
    except subprocess.CalledProcessError:
        dst.unlink(missing_ok=True)  # xóa file dở dang do ffmpeg để lại
        raise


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

    total_all, total_train, total_val, total_bad = 0, 0, 0, 0
    print(f"{'Lớp (Class)':<18} | {'Tổng':>5} | {'Train (80%)':>11} | {'Val (20%)':>9} | {'Lỗi':>4}")
    print("-" * 60)

    for class_dir in class_dirs:
        class_name = class_dir.name
        files = sorted(
            [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS]
        )

        if not files:
            print(f"{class_name:<18} | {'0':>5} | {'0':>11} | {'0':>9} | {'0':>4}  (Trống)")
            continue

        random.shuffle(files)
        split_index = int(len(files) * train_ratio)
        if split_index == len(files) and len(files) > 1:
            split_index -= 1

        subsets = {"train": files[:split_index], "val": files[split_index:]}
        ok = {"train": 0, "val": 0}
        bad = 0

        for subset_name, subset_files in subsets.items():
            subset_dir = output_dir / subset_name / class_name
            subset_dir.mkdir(parents=True, exist_ok=True)
            for src_file in subset_files:
                # Đặt tên theo số file đã chuyển thành công, không bị hở số
                safe_name = f"{class_name}_{ok[subset_name] + 1:03d}.wav"
                try:
                    convert_to_wav_16k(src_file, subset_dir / safe_name)
                    ok[subset_name] += 1
                except subprocess.CalledProcessError:
                    bad += 1
                    print(f"Bỏ qua file lỗi: {src_file}")

        total_all += len(files)
        total_train += ok["train"]
        total_val += ok["val"]
        total_bad += bad
        print(f"{class_name:<18} | {len(files):>5} | {ok['train']:>11} | {ok['val']:>9} | {bad:>4}")

    print("-" * 60)
    print(f"{'Tổng cộng (Total)':<18} | {total_all:>5} | {total_train:>11} | {total_val:>9} | {total_bad:>4}")

def load_and_trim_audio(file_path, is_unknown=False):
    file_path = Path(file_path)
    try:
        try:
            wav, sr = sf.read(
                str(file_path),
                dtype="float32",
                always_2d=False,
            )
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE:
                wav = librosa.resample(
                    wav,
                    orig_sr=sr,
                    target_sr=SAMPLE_RATE,
                )

        except Exception:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v", "error",
                    "-i", str(file_path),
                    "-f", "f32le",
                    "-acodec", "pcm_f32le",
                    "-ac", "1",
                    "-ar", str(SAMPLE_RATE),
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            wav = np.frombuffer(
                result.stdout,
                dtype="<f4",
            ).copy()
        if len(wav) < 1600:
            return None
        if not is_unknown:
            wav, _ = librosa.effects.trim(
                wav,
                top_db=25,
            )
        if len(wav) < 1600:
            return None
        return wav.astype(np.float32)
    except Exception as e:
        print(f"[WARNING] Cannot load {file_path}: {e}")
        return None



def fit_to_window(
    wav: np.ndarray,
    is_unknown: bool = False,
    is_train: bool = False
) -> np.ndarray:

    wav = np.asarray(wav, dtype=np.float32)

    if len(wav) == 0:
        return np.zeros(NUM_SAMPLES, dtype=np.float32)

    if len(wav) >= NUM_SAMPLES:
        slack = len(wav) - NUM_SAMPLES

        if is_train:
            start = random.randint(0, slack)
        else:
            start = slack // 2

        return wav[start:start + NUM_SAMPLES].copy()

    out = np.zeros(NUM_SAMPLES, dtype=np.float32)

    max_offset = NUM_SAMPLES - len(wav)

    if is_train:
        offset = random.randint(0, max_offset)
    else:
        offset = max_offset // 2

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