"""Compare detector and confirmed track coverage at the deployed FP16 thresholds."""
from collections import Counter
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.datasets._base_dataset import _BaseDataset
from ultralytics import YOLO

root = Path(__file__).resolve().parents[1]
names = ("person", "bicycle", "car", "ship", "animal")
mapping = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4}


def matches(iou, cls, threshold):
    valid = (iou >= threshold) & cls
    # Maximize the number of valid pairs, then the sum of IoUs.
    cost = valid * (1 + min(iou.shape) + iou)
    a, b = linear_sum_assignment(cost, maximize=True)
    return set(a[valid[a, b]].tolist())


def describe(gt, pred, counts):
    iou = _BaseDataset._calculate_box_ious(gt[:, 2:6], pred[:, :4])
    same = gt[:, 6, None] == pred[None, :, 4]
    at50 = matches(iou, same, .5)
    at75 = matches(iou, same, .75)
    for i, row in enumerate(gt):
        counter = counts[int(row[6])]
        small = row[4] * row[5] < 32**2
        counter.update(gt=1, hit50=int(i in at50), hit75=int(i in at75),
                       small_gt=int(small), small_hit50=int(small and i in at50))
    for label in pred[:, 4]:
        counts[int(label)]["pred"] += 1


def main():
    output = root / "outputs/comparison/errors"
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(root / "models/tensorrt/yolo11n_tmtv_extra_fp16.engine"), task="detect")
    with (output / "coverage.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        keys = ("gt", "pred", "hit50", "hit75", "small_gt", "small_hit50")
        writer.writerow(["sequence", "stage", "class", *keys])
        for seq in sorted((root / "data/raw/tmtv/test").iterdir()):
            gt = np.loadtxt(seq / "gt.txt", delimiter=",", ndmin=2)
            gt[:, 6] = [mapping[int(c)] for c in gt[:, 6]]
            tracks = np.loadtxt(root / f"outputs/tracking/cpp_fp16/{seq.name}.csv",
                                delimiter=",", skiprows=1, ndmin=2)
            counts = {s: [Counter() for _ in names] for s in ("detector", "tracker")}
            for path in sorted((seq / "images").iterdir()):
                frame = int(path.stem.split("_")[-1])
                result = model.predict(
                    cv2.imread(str(path)), data=str(root / "configs/datasets/tmtv_extra.yaml"),
                    imgsz=640, batch=1, device=0, quantize=32, rect=False,
                    conf=.1, iou=.7, verbose=False,
                )[0]
                boxes = result.boxes.data.cpu().numpy()[:, [0, 1, 2, 3, 5]]
                boxes[:, 2:4] -= boxes[:, :2]
                truth = gt[gt[:, 0] == frame]
                describe(truth, boxes, counts["detector"])
                describe(truth, tracks[tracks[:, 0] == frame][:, [2, 3, 4, 5, 7]], counts["tracker"])
            for stage, by_class in counts.items():
                for name, stats in zip(names, by_class):
                    if stats:
                        writer.writerow([seq.name, stage, name, *(stats[k] for k in keys)])


if __name__ == "__main__":
    main()
