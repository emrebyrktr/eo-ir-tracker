from pathlib import Path
from time import perf_counter
import csv
import json
import cv2
import numpy as np
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    warmup = 10

    for name, weights in (
        ("pytorch_fp32", "models/checkpoints/yolo11n_tmtv_extra/weights/best.pt"),
        ("tensorrt_fp16", "models/tensorrt/yolo11n_tmtv_extra_fp16.engine"),
    ):
        output = root / "outputs/tracking" / name
        output.mkdir(parents=True, exist_ok=True)

        for sequence in sorted((root / "data/raw/tmtv/test").iterdir()):
            images = sorted(
                (sequence / "images").iterdir(),
                key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
            )
            model = YOLO(str(root / weights), task="detect")
            height, width = cv2.imread(str(images[0])).shape[:2]
            video = cv2.VideoWriter(
                str(output / f"{sequence.name}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height),
            )
            times, tracks = [], []

            for index, image in enumerate(images):
                frame_id = int(image.stem.rsplit("_", 1)[-1])
                torch.cuda.synchronize()
                start = perf_counter()

                frame = cv2.imread(str(image))
                result = model.track(
                    frame,
                    data=str(root / "configs/datasets/tmtv_extra.yaml"),
                    tracker="bytetrack.yaml", persist=True,
                    imgsz=640, batch=1, device=0, quantize=32,
                    rect=False, conf=0.1, iou=0.7, verbose=False,
                )[0]
                torch.cuda.synchronize()
                elapsed = perf_counter() - start

                if index >= warmup:
                    times.append(elapsed)

                if result.boxes.is_track:
                    for x1, y1, x2, y2, track_id, score, cls in result.boxes.data.cpu().tolist():
                        tracks.append([
                            frame_id, int(track_id), x1, y1,
                            x2 - x1, y2 - y1, score, int(cls),
                        ])

                video.write(result.plot())

            video.release()

            with (output / f"{sequence.name}.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["frame", "id", "x", "y", "w", "h", "score", "class"])
                writer.writerows(tracks)

            metrics = {
                "measured_frames": len(times),
                "warmup_frames": warmup,
                "fps": round(len(times) / sum(times), 2),
                "latency_mean_ms": round(1000 * sum(times) / len(times), 2),
                "latency_p95_ms": round(float(np.percentile(times, 95)) * 1000, 2),
            }
            (output / f"{sequence.name}.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )