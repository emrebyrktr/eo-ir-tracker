from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[2]
raw = root / "data/raw/flir_dogs"
output = root / "data/processed/flir_extra"

images_dir = output / "images/train"
labels_dir = output / "labels/train"
images_dir.mkdir(parents=True, exist_ok=True)
labels_dir.mkdir(parents=True, exist_ok=True)

class_map = {0: 0, 1: 1, 2: 2, 3: 4}
voc_map = {"people": 0, "bike": 1, "car": 2, "animal": 4}


def save(image_path, labels, prefix):
    name = f"{prefix}_{image_path.stem}"
    target = images_dir / f"{name}{image_path.suffix}"

    if not target.exists():
        target.hardlink_to(image_path)

    (labels_dir / f"{name}.txt").write_text(
        "\n".join(labels), encoding="utf-8"
    )


for image_path in sorted(
    (raw / "Thermal_24_bit/train").glob("*.jpg")
)[::5]:
    annotation = raw / "Yolo_annotation/train" / f"{image_path.stem}.txt"
    labels = []

    for line in annotation.read_text(encoding="utf-8").splitlines():
        cls, *box = line.split()
        labels.append(f"{class_map[int(cls)]} {' '.join(box)}")

    save(image_path, labels, "dog")


for annotation in sorted((raw / "driving_annotation").glob("*.xml")):
    tree = ET.parse(annotation).getroot()
    objects = tree.findall("object")

    if not any(
        obj.findtext("name").strip() in ("bike", "animal")
        for obj in objects
    ):
        continue

    width = float(tree.findtext("size/width"))
    height = float(tree.findtext("size/height"))
    labels = []

    for obj in objects:
        cls = voc_map[obj.findtext("name").strip()]
        xmin, ymin, xmax, ymax = [
            float(obj.findtext(f"bndbox/{key}"))
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]

        labels.append(
            f"{cls} "
            f"{(xmin + xmax) / (2 * width):.6f} "
            f"{(ymin + ymax) / (2 * height):.6f} "
            f"{(xmax - xmin) / width:.6f} "
            f"{(ymax - ymin) / height:.6f}"
        )

    image_path = raw / "driving_data" / tree.findtext("filename")
    save(image_path, labels, "drive")