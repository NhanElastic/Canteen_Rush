import argparse
import asyncio
import random
import subprocess
import tempfile
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf
from scipy import signal

# ==============================================================================
# CẤU HÌNH KHỚP VỚI training/config.py
# ==============================================================================
TRAINING_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = TRAINING_ROOT / "raw_collected"
SAMPLE_RATE = 16000

# Danh sách câu theo ảnh (tên key viết thường khớp training/config.py & labels.json)
# Mẹo: Nếu thấy TTS đọc "Coca"/"Pepsi" hơi cứng kiểu tiếng Anh, có thể thêm "Cô ca"/"Pép si".
CLASS_PHRASES: dict[str, list[str]] = {
    "banh_mi": [
        "Ổ bánh mì",
        "Một bánh mì",
        "Bánh mì thịt",
    ],
    "bun_cha": [
        "Bún chả nướng",
        "Một bún chả",
        "Phần bún chả",
        "Tô bún chả",
        "Bát bún chả",
    ],
    "coca": [
        "Lon coca",
        "Một coca",
        "Coca lạnh",
    ],
    "com_tam": [
        "Đĩa cơm tấm",
        "Một cơm tấm",
        "Phần cơm tấm",
    ],
    "goi_cuon": [
        "Phần gỏi cuốn",
        "Một gỏi cuốn",
        "Đĩa gỏi cuốn",
    ],
    "mien_ga": [
        "Tô miến gà",
        "Phần miến gà",
        "Một miến gà",
        "Bát miến gà",
    ],
    "pepsi": [
        "Lon pepsi",
        "Một pepsi",
        "Pepsi lạnh",
    ],
    "nem_ran": [
        "Đĩa nem rán",
        "Phần nem rán",
        "Một nem rán",
    ],
    "ga_ran": [
        "Phần gà rán",
        "Một gà rán",
        "Đĩa gà rán",
    ],
    "tra_da": [
        "Ly trà đá",
        "Một trà đá",
        "Cốc trà đá",
    ],
    "khong_co": [
        "Không có món này",
        "Không có món đó",
        "Không có bán",
        "Không có",
    ],
}

# Lớp unknown (có trong labels.json & OUTSIDE_MENU của js/app.js) giúp giảm nhận nhầm
UNKNOWN_PHRASES: list[str] = [
    "Phở bò",
    "Tô phở bò",
    "Cà phê sữa",
    "Ly cà phê sữa",
    "Bún riêu",
    "Tô bún riêu",
    "Hủ tiếu",
    "Bánh xèo",
    "Cho tính tiền",
    "Chờ một chút",
    "Nước suối",
    "Trà sữa trân châu",
    "Xin chào",
    "Cảm ơn bạn",
]

# Giọng neural tiếng Việt của Microsoft Edge
VOICES = [
    "vi-VN-HoaiMyNeural",   # Nữ
    "vi-VN-NamMinhNeural",  # Nam
]

RATES = ["-10%", "-5%", "+0%", "+8%", "+15%", "+22%"]
PITCHES = ["-10Hz", "-5Hz", "+0Hz", "+5Hz", "+10Hz"]

# Biên độ đích tương ứng kiểu đọc nhỏ / vừa / lớn
# Giữ mức tối thiểu >= 0.18 để không bị librosa.effects.trim(top_db=35) cắt nhầm
LOUDNESS_LEVELS = {
    "soft": (0.18, 0.34),
    "medium": (0.45, 0.68),
    "loud": (0.78, 0.96),
}


# ==============================================================================
# MÔ PHỎNG ĐIỀU KIỆN THU ÂM (THIẾT BỊ, KHOẢNG CÁCH, TIẾNG ỒN, ÂM LƯỢNG)
# ==============================================================================
def _bandpass(wav: np.ndarray, low_hz: float, high_hz: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    sos = signal.butter(4, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    return signal.sosfilt(sos, wav).astype(np.float32)


def _lowpass(wav: np.ndarray, cutoff_hz: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    sos = signal.butter(4, cutoff_hz, btype="lowpass", fs=sr, output="sos")
    return signal.sosfilt(sos, wav).astype(np.float32)


def _apply_device_profile(wav: np.ndarray, device: str, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng đặc tính mic điện thoại vs laptop."""
    if device == "phone":
        # Mic điện thoại: dải trung rõ, cắt trầm/bổng mạnh hơn, nén nhẹ
        wav = _bandpass(wav, rng.uniform(260, 340), rng.uniform(3400, 4000))
        wav = np.tanh(wav * rng.uniform(1.1, 1.5)).astype(np.float32)
    else:
        # Mic laptop: dải rộng hơn nhưng có nền ù nhẹ từ quạt/mạch
        wav = _bandpass(wav, rng.uniform(100, 160), rng.uniform(6200, 7200))
        t = np.arange(len(wav), dtype=np.float32) / SAMPLE_RATE
        hum_freq = rng.choice([50.0, 100.0, 150.0])
        hum = (np.sin(2.0 * np.pi * hum_freq * t) * rng.uniform(0.001, 0.004)).astype(np.float32)
        wav = wav + hum
    return wav


def _apply_distance(wav: np.ndarray, distance: str, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng ở gần (khô, rõ) vs ở xa (mất dải cao + vang phòng)."""
    if distance == "near":
        return wav

    # Ở xa: giảm dải cao + tạo impulse response vang phòng đơn giản
    wav = _lowpass(wav, rng.uniform(3200, 4500))
    rt_samples = int(SAMPLE_RATE * rng.uniform(0.14, 0.28))
    t = np.linspace(0.0, 1.0, rt_samples, dtype=np.float32)
    decay = np.exp(-t * rng.uniform(5.0, 9.0))
    ir = rng.standard_normal(rt_samples).astype(np.float32) * decay * rng.uniform(0.18, 0.35)
    ir[0] = 1.0  # âm trực tiếp

    # Thêm vài phản xạ sớm
    for delay_ms in (12, 27, 45):
        idx = int(SAMPLE_RATE * delay_ms / 1000)
        if idx < rt_samples:
            ir[idx] += rng.uniform(0.15, 0.35)

    reverb = signal.fftconvolve(wav, ir, mode="full")[: len(wav) + int(0.08 * SAMPLE_RATE)]
    peak = float(np.max(np.abs(reverb))) + 1e-6
    orig_peak = float(np.max(np.abs(wav))) + 1e-6
    return (reverb / peak * orig_peak).astype(np.float32)


def _generate_colored_noise(length: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Tạo nhiễu nền (white / pink / brown) mô phỏng tiếng ồn phòng/căng-tin."""
    white = rng.standard_normal(length).astype(np.float32)
    if kind == "white":
        return white

    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
    freqs[0] = 1.0
    exponent = 0.5 if kind == "pink" else 1.0  # pink: 1/sqrt(f), brown: 1/f
    colored = np.fft.irfft(fft / (freqs ** exponent), n=length).astype(np.float32)
    return colored


def _mix_environment_noise(
    wav: np.ndarray,
    env: str,
    rng: np.random.Generator,
    real_noise_pool: list[np.ndarray],
) -> np.ndarray:
    """Trộn tiếng ồn theo môi trường yên tĩnh vs nhiều tiếng ồn."""
    snr_db = rng.uniform(28.0, 38.0) if env == "quiet" else rng.uniform(8.0, 18.0)

    if env == "noisy" and real_noise_pool and rng.random() < 0.7:
        bg = real_noise_pool[int(rng.integers(0, len(real_noise_pool)))]
        if len(bg) < len(wav):
            reps = int(np.ceil(len(wav) / len(bg)))
            bg = np.tile(bg, reps)
        start = int(rng.integers(0, max(1, len(bg) - len(wav) + 1)))
        noise = bg[start : start + len(wav)].copy()
    else:
        noise_kind = "white" if env == "quiet" else str(rng.choice(["pink", "brown", "white"]))
        noise = _generate_colored_noise(len(wav), noise_kind, rng)

    peak = float(np.max(np.abs(wav))) + 1e-6
    active = wav[np.abs(wav) > 0.03 * peak]
    sig_rms = float(np.sqrt(np.mean(active ** 2))) if len(active) > 0 else float(np.sqrt(np.mean(wav ** 2)))
    noi_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8

    scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
    return (wav + noise * scale).astype(np.float32)


def _apply_loudness_and_padding(wav: np.ndarray, loudness: str, rng: np.random.Generator) -> np.ndarray:
    """Chuẩn hóa theo kiểu đọc nhỏ/vừa/lớn và thêm khoảng lặng đầu/cuối tự nhiên."""
    peak = float(np.max(np.abs(wav))) + 1e-6
    lo, hi = LOUDNESS_LEVELS[loudness]
    target_peak = float(rng.uniform(lo, hi))
    wav = (wav / peak) * target_peak

    # Thêm 50-180ms khoảng lặng hai đầu cho giống file thu âm thực tế
    pre = np.zeros(int(SAMPLE_RATE * rng.uniform(0.05, 0.18)), dtype=np.float32)
    post = np.zeros(int(SAMPLE_RATE * rng.uniform(0.05, 0.18)), dtype=np.float32)
    wav = np.concatenate([pre, wav, post])
    return np.clip(wav, -0.99, 0.99).astype(np.float32)


def _load_real_noise_pool(noise_dir: Path | None) -> list[np.ndarray]:
    if not noise_dir or not noise_dir.exists():
        return []
    pool: list[np.ndarray] = []
    for p in sorted(noise_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".ogg"}:
            try:
                data, sr = sf.read(p, dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                if sr != SAMPLE_RATE:
                    num = int(round(len(data) * SAMPLE_RATE / sr))
                    data = signal.resample(data, num).astype(np.float32)
                if len(data) >= SAMPLE_RATE // 2:
                    pool.append(data)
            except Exception as exc:
                print(f"[Cảnh báo] Không đọc được noise file {p.name}: {exc}")
    return pool


# ==============================================================================
# GỌI EDGE-TTS & CHUYỂN ĐỔI SANG WAV 16 KHZ MONO
# ==============================================================================
def _mp3_to_wav_16k(mp3_path: Path, wav_path: Path) -> np.ndarray:
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-i", str(mp3_path), "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav_path),
        ],
        check=True,
    )
    wav, _ = sf.read(wav_path, dtype="float32")
    return wav


async def _synthesize_one(
    sem: asyncio.Semaphore,
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
    out_wav: Path,
    device: str,
    distance: str,
    env: str,
    loudness: str,
    seed: int,
    real_noise_pool: list[np.ndarray],
) -> bool:
    rng = np.random.default_rng(seed)
    async with sem:
        for attempt in range(1, 4):
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_mp3 = Path(tmpdir) / "raw.mp3"
                    tmp_wav = Path(tmpdir) / "raw.wav"

                    comm = edge_tts.Communicate(
                        text=text,
                        voice=voice,
                        rate=rate,
                        pitch=pitch,
                        volume=volume,
                    )
                    await comm.save(str(tmp_mp3))
                    wav = _mp3_to_wav_16k(tmp_mp3, tmp_wav)

                wav = _apply_device_profile(wav, device, rng)
                wav = _apply_distance(wav, distance, rng)
                wav = _apply_loudness_and_padding(wav, loudness, rng)
                wav = _mix_environment_noise(wav, env, rng, real_noise_pool)
                wav = np.clip(wav, -0.99, 0.99)

                out_wav.parent.mkdir(parents=True, exist_ok=True)
                sf.write(out_wav, wav, SAMPLE_RATE, subtype="PCM_16")
                return True
            except Exception as exc:
                if attempt == 3:
                    print(f"[Lỗi] {out_wav.name} ({text}): {exc}")
                    return False
                await asyncio.sleep(1.0 * attempt)
    return False


async def generate_dataset(
    output_dir: Path,
    samples_per_class: int,
    include_unknown: bool,
    noise_dir: Path | None,
    concurrency: int,
    seed: int,
) -> None:
    random.seed(seed)
    real_noise_pool = _load_real_noise_pool(noise_dir)
    if real_noise_pool:
        print(f"Đã nạp {len(real_noise_pool)} file tiếng ồn nền thực tế từ '{noise_dir}'.")

    classes = dict(CLASS_PHRASES)
    if include_unknown:
        classes["unknown"] = UNKNOWN_PHRASES

    sem = asyncio.Semaphore(concurrency)
    tasks = []
    job_idx = 0

    for cls_name, phrases in classes.items():
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        for i in range(1, samples_per_class + 1):
            job_idx += 1
            phrase = phrases[(i - 1) % len(phrases)]
            voice = random.choice(VOICES)
            rate = random.choice(RATES)
            pitch = random.choice(PITCHES)
            loudness = random.choice(["soft", "medium", "loud"])
            tts_vol = {"soft": "-20%", "medium": "+0%", "loud": "+15%"}[loudness]
            device = random.choice(["phone", "laptop"])
            distance = random.choice(["near", "far"])
            env = random.choice(["quiet", "noisy"])

            tag = f"{device}_{distance}_{env}_{loudness}"
            out_wav = cls_dir / f"tts_{cls_name}_{i:03d}_{tag}.wav"

            tasks.append(
                _synthesize_one(
                    sem=sem,
                    text=phrase,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    volume=tts_vol,
                    out_wav=out_wav,
                    device=device,
                    distance=distance,
                    env=env,
                    loudness=loudness,
                    seed=seed + job_idx,
                    real_noise_pool=real_noise_pool,
                )
            )

    print(f"Đang tạo {len(tasks)} file âm thanh ({len(classes)} lớp x {samples_per_class} mẫu)...")
    results = await asyncio.gather(*tasks)
    ok = sum(results)
    print(f"Hoàn tất: {ok}/{len(tasks)} file lưu tại '{output_dir}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tạo dữ liệu giọng nói TTS mô phỏng đa điều kiện cho Canteen Rush AI."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Thư mục đầu ra (mặc định: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=30,
        help="Số file TTS cần tạo cho mỗi lớp (mặc định: 30)",
    )
    parser.add_argument(
        "--no-unknown",
        action="store_true",
        help="Bỏ qua việc sinh mẫu cho lớp 'unknown'",
    )
    parser.add_argument(
        "--noise-dir",
        type=Path,
        default=None,
        help="Thư mục chứa file .wav tiếng ồn thực tế (quán ăn, quạt, nói chuyện) để trộn",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Số luồng gọi TTS song song (mặc định: 4)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(
        generate_dataset(
            output_dir=args.output_dir,
            samples_per_class=args.samples_per_class,
            include_unknown=not args.no_unknown,
            noise_dir=args.noise_dir,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    )