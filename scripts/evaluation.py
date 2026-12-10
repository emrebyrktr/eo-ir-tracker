from pathlib import Path
import json
import yaml
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs/config.yaml").read_text(encoding="utf-8")
    )
    config["name"] = "yolo11n_tmtv_extra"

    weights = root / config["project"] / config["name"] / "weights/best.pt"
    output = root / "outputs/evaluation" / config["name"]

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(root / config["data"]),
        split="test",
        imgsz=config["imgsz"],
        batch=config["batch"],
        device=config["device"],
        workers=config["workers"],
        project=str(output.parent),
        name=output.name,
        exist_ok=True,
        plots=True,
    )

    (output / "metrics.json").write_text(
        json.dumps(
            {key: float(value) for key, value in metrics.results_dict.items()},
            indent=2,
        ),
        encoding="utf-8",
    )