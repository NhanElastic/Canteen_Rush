
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.config import (
    BATCH_SIZE,
    DATA_ROOT,
    EPOCHS,
    LEARNING_RATE,
    OUTPUTS_DIR,
    SEED,
)
from training.dataset import CanteenAudioDataset
from training.models.ds_cnn import DSCNN
from training.utils import export_onnx, set_seed, split_audio_dataset


def evaluate_model(model, loader, class_names, device):
    model.eval()

    num_classes = len(class_names)
    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64
    )

    total = 0
    correct = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            predictions = logits.argmax(dim=1)

            total += y.size(0)
            correct += (predictions == y).sum().item()

            indices = y * num_classes + predictions

            confusion += torch.bincount(
                indices.cpu(),
                minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)

    per_class = []
    f1_scores = []

    for i, name in enumerate(class_names):
        tp = confusion[i, i].item()
        support = confusion[i, :].sum().item()
        predicted = confusion[:, i].sum().item()

        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        if support > 0:
            f1_scores.append(f1)

        per_class.append({
            "class": name,
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": (
            sum(f1_scores) / len(f1_scores)
            if f1_scores else 0.0
        ),
        "total": total,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def save_confusion_matrix(matrix, class_names, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["Actual / Predicted"] + class_names)

        for name, row in zip(class_names, matrix):
            writer.writerow([name] + row)


def train():
    set_seed(SEED)

    train_dir = DATA_ROOT / "train"
    val_dir = DATA_ROOT / "val"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Chưa có dữ liệu tại '{train_dir}'. "
            "Hãy chạy split_audio_dataset trước."
        )

    if not val_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy validation dataset tại '{val_dir}'."
        )

    class_names = sorted([
        d.name for d in train_dir.iterdir() if d.is_dir()
    ])

    print(f"Phát hiện {len(class_names)} lớp: {class_names}")

    # Dataset dùng augmentation để huấn luyện
    train_ds = CanteenAudioDataset(
        train_dir,
        class_names,
        is_train=True
    )

    # Dataset sạch để đánh giá chính xác hơn
    train_clean_ds = CanteenAudioDataset(
        train_dir,
        class_names,
        is_train=False
    )

    val_ds = CanteenAudioDataset(
        val_dir,
        class_names,
        is_train=False
    )

    print(
        f"Số mẫu hợp lệ -> "
        f"Train: {len(train_ds)} | Val: {len(val_ds)}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    train_clean_loader = DataLoader(
        train_clean_ds,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Thiết bị huấn luyện: {device}")

    model = DSCNN(num_classes=len(class_names)).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-2
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0

    best_model_path = OUTPUTS_DIR / "best_canteen.pth"
    best_metrics_path = OUTPUTS_DIR / "best_val_metrics.json"
    best_confusion_path = OUTPUTS_DIR / "best_confusion_matrix.csv"

    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        running_loss = 0.0
        train_total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            train_total += x.size(0)

        scheduler.step()

        # Đánh giá trên train sạch và validation
        train_metrics = evaluate_model(
            model,
            train_clean_loader,
            class_names,
            device
        )

        val_metrics = evaluate_model(
            model,
            val_loader,
            class_names,
            device
        )

        train_loss = running_loss / max(1, train_total)

        train_acc = train_metrics["accuracy"]
        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["macro_f1"]

        epoch_result = {
            "epoch": epoch,
            "loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        }

        history.append(epoch_result)

        # Chọn checkpoint theo Macro F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

            torch.save(
                model.state_dict(),
                best_model_path
            )

            with open(
                best_metrics_path,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    val_metrics,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

            save_confusion_matrix(
                val_metrics["confusion_matrix"],
                class_names,
                best_confusion_path
            )

        if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:02d}/{EPOCHS:02d} | "
                f"Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc * 100:5.1f}% | "
                f"Val Acc: {val_acc * 100:5.1f}% | "
                f"Val Macro F1: {val_f1:.4f}"
            )

    # Lưu lịch sử huấn luyện
    with open(
        OUTPUTS_DIR / "history.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            history,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nHoàn tất! Best Val Macro F1: "
        f"{best_val_f1:.4f}"
    )

    # Export checkpoint tốt nhất
    model.load_state_dict(
        torch.load(best_model_path, map_location="cpu")
    )

    model.eval()
    export_onnx(model, class_names)


if __name__ == "__main__":
    split_audio_dataset()
    train()
