import psutil
import pynvml as nv
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

frames = Counter("eoir_frames", "Frames processed including warmup")
errors = Counter("eoir_errors", "Failed tracking jobs")
gauges = {key: Gauge(f"eoir_{key}", help_text) for key, help_text in {
    "running": "One while a worker is active",
    "frames_job": "Frame count of current or last job",
    "fps": "Processing FPS over the last 200 timed frames",
    "mean_ms": "Mean processing latency over the last 200 timed frames",
    "p95_ms": "P95 processing latency over the last 200 timed frames",
    "gpu_ms": "GPU inference time of the latest frame",
    "tracks": "Confirmed tracks on the latest frame while running",
    "cpu_percent": "Host CPU usage",
    "ram_bytes": "Host RAM in use",
    "gpu_percent": "GPU 0 utilization",
    "gpu_celsius": "GPU 0 temperature",
    "vram_bytes": "GPU 0 memory in use across all applications",
}.items()}
device = None


def connect_gpu():
    global device
    try:
        nv.nvmlInit()
        device = nv.nvmlDeviceGetHandleByIndex(0)
    except nv.NVMLError:
        device = None


def disconnect_gpu():
    if device is not None:
        nv.nvmlShutdown()


def render(job, running):
    values = dict(job, running=int(running), frames_job=job.get("frames", 0),
                  cpu_percent=psutil.cpu_percent(), ram_bytes=psutil.virtual_memory().used)
    if device is not None:
        try:
            values.update(gpu_percent=nv.nvmlDeviceGetUtilizationRates(device).gpu,
                          gpu_celsius=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                          vram_bytes=nv.nvmlDeviceGetMemoryInfo(device).used)
        except nv.NVMLError:
            pass
    for name, gauge in gauges.items():
        gauge.set(values.get(name, float("nan")))
    return generate_latest()
