from pathlib import Path
import csv
import json
import yaml
import mlflow

root = Path(__file__).resolve().parents[1]
checkpoint = root / "models/checkpoints/yolo11n_tmtv_extra"
evaluation = root / "outputs/evaluation/yolo11n_tmtv_extra"
tracking = root / "outputs/tracking"

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("eo-ir-tracker")

with mlflow.start_run(run_name=checkpoint.name):
    args = yaml.safe_load((checkpoint / "args.yaml").read_text(encoding="utf-8"))
    mlflow.log_params({
        key: args[key]
        for key in ("epochs", "batch", "imgsz", "optimizer", "lr0", "seed")
    })
    mlflow.log_param("tracker", "ByteTrack")

    metrics = json.loads((evaluation / "metrics.json").read_text(encoding="utf-8"))
    mlflow.log_metrics({
        "test/" + key.removeprefix("metrics/").replace("(B)", ""): value
        for key, value in metrics.items() if key != "fitness"
    })

    with (tracking / "tracking_metrics.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            mlflow.log_metrics({
                f"tracking/{row['sequence']}/{key}": float(row[key])
                for key in ("HOTA", "IDF1", "IDSW")
            })

    for path in tracking.glob("*.json"):
        speed = json.loads(path.read_text(encoding="utf-8"))
        mlflow.log_metrics({
            f"speed/{path.stem}/{key}": speed[key]
            for key in ("fps", "latency_mean_ms", "latency_p95_ms")
        })
        mlflow.log_artifact(str(path), "tracking")

    mlflow.log_artifact(str(checkpoint / "weights/best.pt"), "model")
    mlflow.log_artifact(str(checkpoint / "args.yaml"), "training")
    mlflow.log_artifact(str(checkpoint / "results.csv"), "training")
    mlflow.log_artifact(str(tracking / "tracking_metrics.csv"), "tracking")
    mlflow.log_artifacts(str(evaluation), "evaluation")