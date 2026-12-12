from pathlib import Path
import argparse
import csv
import json
import mlflow

root = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri("http://127.0.0.1:5000")
parser = argparse.ArgumentParser()
parser.add_argument("run_id")
run_id = parser.parse_args().run_id

def log_csv(path, prefix, index):
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            name = row.pop(index)
            mlflow.log_metrics({
                f"{prefix}/{name}/{key}": float(value)
                for key, value in row.items()
            })
    mlflow.log_artifact(str(path), prefix)

with mlflow.start_run(run_id=run_id):
    for pattern in ("onnx/*.onnx", "tensorrt/*.engine"):
        for path in (root / "models").glob(pattern):
            mlflow.log_artifact(str(path), f"exports/{path.parent.name}")

    log_csv(root / "outputs/comparison/comparison.csv", "comparison/cpu", "model")
    log_csv(root / "outputs/comparison/gpu/comparison.csv", "comparison/gpu", "model")

    for name in ("pytorch_fp32", "tensorrt_fp16"):
        folder = root / "outputs/tracking" / name
        prefix = f"tracking/{name}"
        log_csv(folder / "tracking_metrics.csv", prefix, "sequence")
        count, total_ms = 0, 0

        for path in folder.glob("*.json"):
            speed = json.loads(path.read_text(encoding="utf-8"))
            mlflow.log_metrics({
                f"{prefix}/{path.stem}/{key}": speed[key]
                for key in ("fps", "latency_mean_ms", "latency_p95_ms")
            })
            mlflow.log_artifact(str(path), prefix)
            count += speed["measured_frames"]
            total_ms += speed["measured_frames"] * speed["latency_mean_ms"]

        mlflow.log_metrics({
            f"{prefix}/ALL/fps_approx": 1000 * count / total_ms,
            f"{prefix}/ALL/latency_mean_ms_approx": total_ms / count,
        })

    mlflow.set_tags({
        "selected_engine": "tensorrt_fp16",
        "engine_gpu": "GTX 1650",
        "engine_tensorrt": "10.13.3.9.post1",
        "engine_os": "Windows",
    })
