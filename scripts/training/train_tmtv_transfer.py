from pathlib import Path
import yaml
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(
        (root / "configs/config.yaml").read_text(encoding="utf-8")
    )

    config["model"] = (
        Path(config["project"]) / "yolo11n_flir/weights/best.pt"
    )
    config["data"] = str(root / "configs/datasets/data.yaml")
    config["project"] = str(root / config["project"])
    config["name"] = "yolo11n_tmtv_transfer"

    model = YOLO(str(root / config.pop("model")))
    model.train(**config)