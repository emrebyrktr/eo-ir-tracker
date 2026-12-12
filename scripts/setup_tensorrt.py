"""Fetch only the TensorRT 10.13.3.9 C++ headers. The DLL comes from the CUDA 12 wheel."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen
import json

revision = "94e2b9ef6d2cce74c76cdad499cca36cc4949197"
target = Path(__file__).resolve().parents[1] / "build/deps/tensorrt/include"


def download(item):
    path = target / item["name"]
    data = urlopen(item["download_url"], timeout=45).read()
    digest = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if digest != item["sha"]:
        raise ValueError(path.name)
    path.write_bytes(data)


if __name__ == "__main__":
    target.mkdir(parents=True, exist_ok=True)
    url = f"https://api.github.com/repos/NVIDIA/TensorRT/contents/include?ref={revision}"
    with urlopen(url, timeout=30) as response:
        headers = json.load(response)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, (h for h in headers if h["name"].startswith("NvInfer"))))
