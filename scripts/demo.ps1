param(
    [string]$OpenCV = 'D:/deps/opencv/build',
    [string]$CudaCrt = 'D:/deps/cuda-mini/include',
    [string]$Sequence = 'DaNang_02',
    [int]$TrackId = 1
)
$ErrorActionPreference = 'Stop'
$originalPath = $env:Path
Push-Location (Split-Path $PSScriptRoot)
try {
    $packages = "$PWD/.venv/Lib/site-packages"
    $tools = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/2022/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin"
    $env:Path = "$OpenCV/x64/vc16/bin;$packages/tensorrt_libs;$tools;$env:Path"
    if (!(Test-Path build/deps/tensorrt/include/NvInferRuntime.h)) {
        & .venv/Scripts/python.exe scripts/setup_tensorrt.py
        if ($LASTEXITCODE) { throw "TensorRT headers" }
    }
    cmake -S . -B build -G 'Visual Studio 17 2022' "-DOpenCV_DIR=$OpenCV" "-DCUDA_CRT_DIR=$CudaCrt" -DEOIR_TENSORRT=ON
    if ($LASTEXITCODE) { throw "CMake" }
    cmake --build build --config Release --parallel 3
    if ($LASTEXITCODE) { throw "MSBuild" }
    ctest --test-dir build -C Release --output-on-failure
    if ($LASTEXITCODE) { throw "CTest" }
    & build/Release/thermal_tracker.exe models/tensorrt/yolo11n_tmtv_extra_fp16.engine "data/raw/tmtv/test/$Sequence" outputs/demo $TrackId
    if ($LASTEXITCODE) { throw "thermal_tracker" }
    Get-Item "outputs/demo/$Sequence.mp4"
} finally {
    $env:Path = $originalPath
    Pop-Location
}
