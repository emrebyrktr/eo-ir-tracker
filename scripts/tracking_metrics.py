from pathlib import Path
import csv
import numpy as np
from trackeval.metrics import HOTA, Identity, CLEAR
from trackeval.datasets._base_dataset import _BaseDataset
import sys

root = Path(__file__).resolve().parents[1]
folder = root / "outputs/tracking" / (sys.argv[1] if len(sys.argv) > 1 else "")
class_map = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4}
metrics = [
    HOTA(),
    Identity({"PRINT_CONFIG": False}),
    CLEAR({"PRINT_CONFIG": False}),
]
results = {}
changes = {}

for sequence in sorted((root / "data/raw/tmtv/test").iterdir()):
    gt = np.loadtxt(sequence / "gt.txt", delimiter=",", ndmin=2)
    pred = np.loadtxt(
        folder / f"{sequence.name}.csv",
        delimiter=",", skiprows=1, ndmin=2,
    ).reshape(-1, 8)
    gt[:, 6] = [class_map[int(c)] for c in gt[:, 6]]
    transitions = []
    for track_id in np.unique(pred[:, 1]):
        labels = pred[pred[:, 1] == track_id, 7].astype(int)
        transitions.append(sum(x != y for x, y in zip(labels, labels[1:])))
    changes[sequence.name] = [len(transitions), sum(x > 0 for x in transitions), sum(transitions)]
    frames = sorted(
        int(p.stem.rsplit("_", 1)[-1])
        for p in (sequence / "images").iterdir()
    )
    data = {
        "num_timesteps": len(frames),
        "gt_ids": [], "tracker_ids": [], "similarity_scores": [],
    }

    for name, table in (("gt", gt), ("tracker", pred)):
        ids, table[:, 1] = np.unique(table[:, 1], return_inverse=True)
        data[f"num_{name}_ids"] = len(ids)
        data[f"num_{name}_dets"] = len(table)

    for frame in frames:
        g, p = gt[gt[:, 0] == frame], pred[pred[:, 0] == frame]
        iou = _BaseDataset._calculate_box_ious(g[:, 2:6], p[:, 2:6])
        iou *= g[:, 6, None] == p[None, :, 7]
        data["gt_ids"].append(g[:, 1].astype(int))
        data["tracker_ids"].append(p[:, 1].astype(int))
        data["similarity_scores"].append(iou)

    results[sequence.name] = {
        metric.get_name(): metric.eval_sequence(data)
        for metric in metrics
    }

results["ALL"] = {
    metric.get_name(): metric.combine_sequences({
        seq: scores[metric.get_name()]
        for seq, scores in results.items()
    }) for metric in metrics
}

with (folder / "tracking_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(["sequence", "HOTA", "IDF1", "IDSW"])
    for sequence, scores in results.items():
        writer.writerow([
            sequence,
            round(100 * scores["HOTA"]["HOTA"].mean(), 2),
            round(100 * scores["Identity"]["IDF1"], 2),
            int(scores["CLEAR"]["IDSW"]),
        ])

changes["ALL"] = np.sum(list(changes.values()), axis=0)
with (folder / "tracking_details.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["sequence", "DetA", "AssA", "LocA", "IDSW", "Frag", "ids", "ids_with_label_change", "label_changes"])
    for sequence, scores in results.items():
        writer.writerow([
            sequence,
            *(round(100 * scores["HOTA"][k].mean(), 2) for k in ("DetA", "AssA", "LocA")),
            int(scores["CLEAR"]["IDSW"]), int(scores["CLEAR"]["Frag"]), *changes[sequence],
        ])
