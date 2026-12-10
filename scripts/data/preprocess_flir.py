from collections import defaultdict
from pathlib import Path
import json

root = Path(__file__).resolve().parents[2]
raw = root / "data/raw/flir"
output = root / "data/processed/flir"

class_map = {1: 0, 2: 1, 3: 2}

folders = {
    "train": "images_thermal_train",
    "val": "images_thermal_val",
    "test": "video_thermal_test",
}

for split, folder in folders.items():
    source = raw / folder
    coco = json.loads((source / "coco.json").read_text(encoding="utf-8"))

    annotations = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation["category_id"] in class_map:
            annotations[annotation["image_id"]].append(annotation)

    images_dir = output / "images" / split
    labels_dir = output / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for image in coco["images"]:
        image_path = source / image["file_name"]
        target = images_dir / image_path.name

        if not target.exists():
            target.hardlink_to(image_path)

        width, height = image["width"], image["height"]
        labels = []

        for annotation in annotations[image["id"]]:
            x, y, w, h = annotation["bbox"]
            cls = class_map[annotation["category_id"]]

            labels.append(
                f"{cls} "
                f"{(x + w / 2) / width:.6f} "
                f"{(y + h / 2) / height:.6f} "
                f"{w / width:.6f} {h / height:.6f}"
            )

        (labels_dir / f"{image_path.stem}.txt").write_text(
            "\n".join(labels), encoding="utf-8"
        )