from pathlib import Path
import csv
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/comparison/gpu"
    rows = []

    for name, weights in (
        ("pytorch_fp32", "models/checkpoints/yolo11n_tmtv_extra/weights/best.pt"),
        ("tensorrt_fp32", "models/tensorrt/yolo11n_tmtv_extra_fp32.engine"),
        ("tensorrt_fp16", "models/tensorrt/yolo11n_tmtv_extra_fp16.engine"),
    ):
        metrics = YOLO(str(root / weights), task="detect").val(
            data=str(root / "configs/datasets/tmtv_extra.yaml"),
            split="test", imgsz=640, batch=1, device=0,
            quantize=32, rect=False, conf=0.001, iou=0.7,
            workers=0, plots=False,
            project=str(output), name=name, exist_ok=True,
        )
        total_ms = sum(metrics.speed.values())
        rows.append({
            "model": name,
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map,
            "inference_ms": metrics.speed["inference"],
            "compute_ms": total_ms,
            "compute_fps": 1000 / total_ms,
        })

    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)