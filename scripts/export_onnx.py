from pathlib import Path
from ultralytics import YOLO

root = Path(__file__).resolve().parents[1]
model = YOLO(str(root / "models/checkpoints/yolo11n_tmtv_extra/weights/best.pt"))

exported = model.export(
    format="onnx",
    imgsz=640,
    batch=1,
    opset=17,
    simplify=True,
    dynamic=False,
    nms=False,
    device="cpu",
)

Path(exported).replace(root / "models/onnx/yolo11n_tmtv_extra.onnx")