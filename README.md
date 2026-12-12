# EO/IR Tracker

EO/IR Tracker detects and tracks multiple objects in thermal video from a fixed camera. The blue box on the left marks the **2× digital crop** shown on the right.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/figures/danang.svg">
  <img src="docs/figures/danang.gif" alt="Thermal footage of ship #1 crossing the frame as the digital crop follows it.">
</picture>

In the `DaNang_02` sequence from [TMTV](https://github.com/aquarter147/TMTV_Thermal_MOT), the tracker kept **the same ID for ship #1 across all 143 source frames**. Its boxes had a **mean IoU of 95.57%** with the ground truth.

## Detection results

The experiments compared FLIR pretraining and extra training images against a TMTV-only baseline. All three models started from the same COCO-pretrained YOLO11n weights and used the same 802 test frames. The [dataset split](docs/DATASETS.md) kept each sequence intact.

| Experiment | Training data and approach |
| --- | --- |
| TMTV-only | 1,485 TMTV training frames |
| FLIR → TMTV | Training on FLIR ADAS thermal images, then fine-tuning on TMTV |
| TMTV Extra | TMTV training set plus 537 images selected from FLIR_IR_Expansion |

![TMTV test mAP@50–95 across three runs. TMTV-only scored 47.92%, FLIR → TMTV 51.58%, and TMTV Extra 50.52%.](docs/figures/detection.svg)

**FLIR → TMTV achieved the highest mAP@50–95 at 51.58%.** Compared with TMTV-only, person AP rose by 10.64 percentage points and bicycle AP fell by 2.37 points. Training conditions varied, so the comparison cannot isolate the effect of FLIR pretraining. The test set has no animal annotations.

## Tracking performance

ByteTrack uses a Kalman filter to predict object positions. To preserve IDs when detection confidence drops, it tries to match remaining tracks to lower-confidence detections in a second pass.

The tracker uses **TMTV Extra in FP16**. Both TensorRT engines came from the same ONNX export. On a GTX 1650, FP16 increased [compute throughput](docs/results/gpu.csv) by 11.2% over FP32 while mAP@50–95 dropped by about 0.045 percentage points.

![With the same Extra FP16 engine, Python ran at 44.02 FPS and C++ at 74.02 FPS. Both scored 61.20% HOTA and 68.84% IDF1 with 83 ID switches.](docs/figures/tracking.svg)

Using the same FP16 engine, **C++ achieved 1.68× the throughput of Python**. Frame numbers, track IDs and classes matched across all 4,830 records in each of four runs. [Timing](docs/ARCHITECTURE.md) includes file reads and tracking, and excludes rendering and output writes.

The first [C++ implementation](cpp) was developed with AI assistance.

## Run the demo

After completing the [Windows setup](docs/SETUP.md), run `.\scripts\demo.ps1` from the project root. The script saves the video to `outputs/demo/DaNang_02.mp4`. Datasets and model files are excluded from the repository.

[Experiment results](docs/results) · [Error analysis](docs/ERROR_ANALYSIS.md) · [Local service and monitoring](docs/SERVICE.md)
