"""Evaluate trained TMTV checkpoints with the same square input and NMS settings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml
from ultralytics import YOLO

root = Path(__file__).resolve().parents[1]
models = {
    "baseline": "yolo11n_thermal",
    "transfer": "yolo11n_tmtv_transfer",
    "extra": "yolo11n_tmtv_extra",
}


def evaluate(name):
    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    weights = root / config["project"] / name / "weights/best.pt"
    output = root / "outputs/evaluation/test_640" / name
    settings = dict(
        split="test", imgsz=640, batch=1, device=config["device"],
        workers=config["workers"], quantize=32, rect=False, conf=0.001, iou=0.7,
    )
    model = YOLO(str(weights))
    dataset = yaml.safe_load((root / config["data"]).read_text(encoding="utf-8"))
    if model.names != dataset["names"]:
        raise ValueError(f"Class order differs from {config['data']}: {name}")
    metrics = model.val(
        data=str(root / config["data"]), project=str(output.parent),
        name=name, exist_ok=True, plots=False, **settings,
    )
    rows = [["all", *metrics.box.mean_results()]]
    for index, cls in enumerate(metrics.box.ap_class_index):
        rows.append([model.names[cls], *metrics.box.class_result(index)])
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "mAP50", "mAP50-95"])
        writer.writerows(rows)
    settings.update(data=config["data"], sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=[*models, "all"], nargs="?", default="extra")
    key = parser.parse_args().model
    for name in models.values() if key == "all" else [models[key]]:
        evaluate(name)
