from pathlib import Path
import yaml
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(
        (root / "configs/config.yaml").read_text(encoding="utf-8")
    )

    model = YOLO(str(root / config.pop("model")))
    config["data"] = str(root / config["data"])
    config["project"] = str(root / config["project"])

    model.train(**config)