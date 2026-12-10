from collections import Counter
from pathlib import Path
import yaml

root = Path(__file__).resolve().parents[2]

datasets = (
    ("TMTV", "tmtv_3ch", "data.yaml"),
    ("FLIR", "flir", "flir.yaml"),
)

for dataset, folder, yaml_file in datasets:
    names = yaml.safe_load(
        (root / "configs/datasets" / yaml_file).read_text(encoding="utf-8")
    )["names"]

    counts = {
        split: Counter()
        for split in ("train", "val", "test")
    }

    for split, counter in counts.items():
        labels = root / "data/processed" / folder / "labels" / split

        for path in labels.glob("*.txt"):
            for line in path.read_text(encoding="utf-8").splitlines():
                counter[int(line.split()[0])] += 1

    total = counts["train"] + counts["val"] + counts["test"]

    print(f"\n{dataset}")
    print(
        f"{'Sinif':<12}{'Train':>10}{'Val':>10}"
        f"{'Test':>10}{'Toplam':>10}"
    )

    for cls, name in names.items():
        print(
            f"{name:<12}{counts['train'][cls]:>10}"
            f"{counts['val'][cls]:>10}{counts['test'][cls]:>10}"
            f"{total[cls]:>10}"
        )