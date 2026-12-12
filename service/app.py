"""Single-worker API for the local TensorRT executable."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import os
from pathlib import Path
from statistics import quantiles
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import metrics

root = Path(__file__).resolve().parents[1]
exe = root / "build/Release/thermal_tracker.exe"
output = root / "outputs/api"
job = {"status": "idle"}
task = None


def engines():
    paths = {p: root / f"models/tensorrt/yolo11n_tmtv_extra_{p}.engine" for p in ("fp16", "fp32")}
    return {name: path for name, path in paths.items() if path.is_file()}


def sources():
    sequences = {p.name: p for p in (root / "data/raw/tmtv/test").glob("*") if (p / "images").is_dir()}
    videos = {p.name: p for p in (root / "data/videos").glob("*.mp4") if p.is_file()}
    return sequences | videos


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    model: Literal["fp16", "fp32"] = "fp16"
    video: bool = False


async def process(command, folder):
    env = os.environ.copy()
    opencv = env.get("OPENCV_BIN", "D:/deps/opencv/build/x64/vc16/bin")
    env["PATH"] = os.pathsep.join([opencv, str(root / ".venv/Lib/site-packages/tensorrt_libs"), env["PATH"]])
    env["EOIR_MONITOR"] = "1"
    times = deque(maxlen=200)
    worker = None
    try:
        with (folder / "worker.log").open("wb") as log:
            worker = await asyncio.create_subprocess_exec(
                *command, cwd=root, env=env, stdout=asyncio.subprocess.PIPE, stderr=log,
            )
            async for line in worker.stdout:
                frame, elapsed, gpu, tracks = line.split()
                job.update(frames=int(frame), tracks=int(tracks), gpu_ms=float(gpu))
                metrics.frames.inc()
                if job["frames"] > 10:
                    times.append(float(elapsed))
                    mean = sum(times) / len(times)
                    p95 = quantiles(times, n=100, method="inclusive")[94] if len(times) > 1 else mean
                    job.update(fps=1000 / mean, mean_ms=mean, p95_ms=p95)
            code = await worker.wait()
            job["status"] = {0: "completed", 3: "stopped"}.get(code, "failed")
            job["exit_code"] = code
    except (OSError, ValueError) as exc:
        job["status"] = "failed"
        (folder / "worker.log").write_text(str(exc), encoding="utf-8")
    finally:
        if worker and worker.returncode is None:
            worker.kill()
            await worker.wait()
        if job["status"] == "failed":
            metrics.errors.inc()
        job["tracks"] = 0


def busy():
    return task is not None and not task.done()


def request_stop():
    (output / job["id"] / ".stop").touch()
    job["status"] = "stopping"


@asynccontextmanager
async def lifespan(app):
    metrics.connect_gpu()
    yield
    if busy():
        request_stop()
        try:
            await asyncio.wait_for(task, timeout=15)
        except TimeoutError:
            pass
    metrics.disconnect_gpu()


app = FastAPI(title="EO/IR Tracker", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "host.docker.internal"])


@app.get("/health")
async def health():
    ready = exe.is_file() and bool(engines()) and bool(sources())
    return {"status": "ok", "ready": ready, "busy": busy()}


@app.get("/models")
async def models():
    return {"models": list(engines()), "sources": sorted(sources())}


@app.post("/tracking/start", status_code=202)
async def start(request: Request):
    global job, task
    if busy():
        raise HTTPException(409, "A tracking job is active")
    source = sources().get(request.source)
    engine = engines().get(request.model)
    if not source:
        raise HTTPException(404, "Unknown source")
    if not engine or not exe.is_file():
        raise HTTPException(503, "Engine or executable unavailable")
    folder = output / uuid4().hex
    folder.mkdir(parents=True)
    job = dict(id=folder.name, status="running", frames=0, tracks=0,
               output=folder.relative_to(root).as_posix(), **request.model_dump())
    command = [exe, engine, source, folder]
    if request.video:
        command.append("video")
    task = asyncio.create_task(process(command, folder))
    return job


@app.post("/tracking/stop", status_code=202)
async def stop(job_id: str):
    if not busy() or job_id != job["id"]:
        raise HTTPException(409, "No matching active job")
    request_stop()
    return job


@app.get("/tracking/status")
async def status():
    return job


@app.get("/metrics", response_class=Response)
async def scrape():
    return Response(metrics.render(job, busy()), media_type=metrics.CONTENT_TYPE_LATEST)
