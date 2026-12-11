from pathlib import Path
import torch
import tensorrt as trt

root = Path(__file__).resolve().parents[1]
torch.cuda.set_device(0)

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)
parser.parse_from_file(str(root / "models/onnx/yolo11n_tmtv_extra.onnx"))

for precision in (32, 16):
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    if precision == 16:
        config.set_flag(trt.BuilderFlag.FP16)

    engine = builder.build_serialized_network(network, config)
    output = root / f"models/tensorrt/yolo11n_tmtv_extra_fp{precision}.engine"
    output.write_bytes(engine)