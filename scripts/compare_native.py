"""Run both FP16 trackers sequentially, then compare frame times and identities."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
engine = root / "models/tensorrt/yolo11n_tmtv_extra_fp16.engine"
exe = root / "build/Release/thermal_tracker.exe"
sequences = sorted((root / "data/raw/tmtv/test").iterdir())
tracking = root / "outputs/tracking"
warmup = 10


def run(*args):
    subprocess.run(args, cwd=root, check=True)


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize(name, output):
    folder = tracking / name
    run(sys.executable, "scripts/tracking_metrics.py", name)
    quality = {r["sequence"]: r for r in rows(folder / "tracking_metrics.csv")}
    combined = []
    data = {}
    for seq in sequences:
        samples = rows(folder / f"{seq.name}_times.csv")
        expected = sorted(int(p.stem.split("_")[-1]) for p in (seq / "images").iterdir())
        if [int(s["frame"]) for s in samples] != expected:
            raise ValueError(f"Incomplete frame list: {name}/{seq.name}")
        combined.extend(samples[warmup:])
        data[seq.name] = samples[warmup:]
    data["ALL"] = combined
    for seq, samples in data.items():
        times = np.array([float(s["total_ms"]) for s in samples])
        yield dict(runtime=name, **quality[seq], frames=len(times), fps=1000 / times.mean(),
                   mean_ms=times.mean(), p95_ms=np.percentile(times, 95),
                   device_used_peak_mib=max(float(s["device_used_mib"]) for s in samples))
    if name == "cpp_fp16":
        stages = {k: np.mean([float(s[k]) for s in combined]) for k in combined[0] if k.endswith("_ms")}
        (output / "stages.json").write_text(json.dumps(stages, indent=2))


def check_tracks():
    def load(name):
        records = {}
        for seq in sequences:
            for row in rows(tracking / name / f"{seq.name}.csv"):
                key = (seq.name, row["frame"], row["id"])
                if key in records:
                    raise ValueError(f"Duplicate frame/track pair in {name}: {key}")
                records[key] = row
        return records
    ref, cpp = load("python_fp16"), load("cpp_fp16")
    common = ref.keys() & cpp.keys()
    errors = [abs(float(ref[k][c]) - float(cpp[k][c])) for k in common for c in ("x", "y", "w", "h")]
    return dict(engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(), warmup=warmup,
                python_rows=len(ref), cpp_rows=len(cpp), shared_frame_ids=len(common),
                class_disagreements=sum(ref[k]["class"] != cpp[k]["class"] for k in common),
                max_xywh_error_px=max(errors, default=None))


def aggregate(folder, rounds):
    summary = {}
    for name in ("python_fp16", "cpp_fp16"):
        samples = [row for i in range(1, rounds + 1) for seq in sequences
                   for row in rows(folder / f"round{i}" / name / f"{seq.name}_times.csv")[warmup:]]
        times = np.array([float(s["total_ms"]) for s in samples])
        summary[name] = dict(timed_frames=len(times), fps=1000 / times.mean(),
                             mean_ms=times.mean(), p95_ms=np.percentile(times, 95),
                             max_observed_device_used_mib=max(float(s["device_used_mib"]) for s in samples))
    parity = [json.loads((folder / f"round{i}/parity.json").read_text()) for i in range(1, rounds + 1)]
    summary["parity_per_round"] = parity[0] if all(p == parity[0] for p in parity) else parity
    return summary


if __name__ == "__main__":
    os.environ["PATH"] = str(Path(sys.prefix) / "Lib/site-packages/tensorrt_libs") + os.pathsep + os.environ["PATH"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    folder = root / "outputs/comparison/native"
    for number in range(1, args.rounds + 1):
        cpp_first = number % 2 == 0
        for native in (cpp_first, not cpp_first):
            if native:
                for seq in sequences:
                    run(exe, engine, seq, tracking / "cpp_fp16")
            else:
                run(sys.executable, "scripts/tracking.py", "--benchmark")
        output = folder / f"round{number}"
        output.mkdir(parents=True, exist_ok=True)
        results = [*summarize("python_fp16", output), *summarize("cpp_fp16", output)]
        with (output / "comparison.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        (output / "parity.json").write_text(json.dumps(check_tracks(), indent=2))
        for name in ("python_fp16", "cpp_fp16"):
            (output / name).mkdir(exist_ok=True)
            for file in (tracking / name).glob("*.csv"):
                shutil.copyfile(file, output / name / file.name)
    (folder / "native.json").write_text(json.dumps(aggregate(folder, args.rounds), indent=2))
