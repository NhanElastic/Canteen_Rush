import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from training.config import DATA_ROOT, BATCH_SIZE
from training.dataset import CanteenAudioDataset
from training.models.ds_cnn import DSCNN

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABELS_PATH = PROJECT_ROOT / "public" / "model" / "labels.json"
ONNX_PATH = PROJECT_ROOT / "public" / "model" / "canteen_rush.onnx"
CHECKPOINT_PATH = PROJECT_ROOT / "training" / "outputs" / "best_canteen.pth"


def main():
    device = torch.device("cpu")

    with open(LABELS_PATH, encoding="utf-8") as f:
        class_names = json.load(f)

    val_dir = DATA_ROOT / "val"

    dataset = CanteenAudioDataset(
        val_dir,
        class_names,
        is_train=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = DSCNN(num_classes=len(class_names))

    state = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    total = 0
    matched = 0
    max_diff = 0.0
    sum_diff = 0.0

    for x, y in loader:
        waveform = x.cpu().numpy().astype(np.float32)

        with torch.no_grad():
            torch_logits = model(x.cpu()).numpy()

        onnx_logits = session.run(
            ["logits"],
            {"waveform": waveform}
        )[0]

        diff = np.abs(torch_logits - onnx_logits)

        max_diff = max(max_diff, float(diff.max()))
        sum_diff += float(diff.sum())

        torch_pred = torch_logits.argmax(axis=1)
        onnx_pred = onnx_logits.argmax(axis=1)

        matched += int((torch_pred == onnx_pred).sum())
        total += len(y)

    print("Total samples:", total)
    print("Prediction agreement:", f"{matched}/{total}")
    print("Agreement rate:", f"{matched / max(total, 1) * 100:.2f}%")
    print("Max absolute difference:", max_diff)
    print("Mean absolute difference:", sum_diff / max(total * len(class_names), 1))


if __name__ == "__main__":
    main()
