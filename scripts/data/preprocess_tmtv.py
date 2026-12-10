from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parents[2]
raw = root / "data/raw/tmtv"
output = root / "data/processed/tmtv_3ch"

class_map = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4}

for split in ("train", "val", "test"):
    images_dir = output / "images" / split
    labels_dir = output / "labels" / split

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for sequence in (raw / split).iterdir():
        annotations = np.loadtxt(
            sequence / "gt.txt", delimiter=",", ndmin=2
        )

        for image_path in (sequence / "images").iterdir():
            frame_id = int(image_path.stem.rsplit("_", 1)[-1])
            name = f"{sequence.name}_{frame_id:06d}"

            gray = cv2.imdecode(
                np.frombuffer(image_path.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            height, width = gray.shape
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

            (images_dir / f"{name}.png").write_bytes(
                cv2.imencode(".png", image)[1].tobytes()
            )

            labels = []

            for _, _, x, y, w, h, cls in annotations[
                annotations[:, 0] == frame_id
            ]:
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(width, x + w), min(height, y + h)

                xc = (x1 + x2) / (2 * width)
                yc = (y1 + y2) / (2 * height)
                bw = (x2 - x1) / width
                bh = (y2 - y1) / height

                labels.append(
                    f"{class_map[int(cls)]} "
                    f"{xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                )

            (labels_dir / f"{name}.txt").write_text(
                "\n".join(labels), encoding="utf-8"
            )