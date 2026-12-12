# EO/IR Tracker

EO/IR Tracker detects and tracks multiple objects in thermal video from a fixed camera. Both demos use the C++ tracker and the TMTV Extra FP16 engine on [TMTV](https://github.com/aquarter147/TMTV_Thermal_MOT) footage.

**Traffic · `HoaLac_S01_01`**

Each label shows the predicted class and track ID. People are marked in cyan, bicycles in orange and cars in green.

![Thermal street scene with simultaneous person, bicycle and car tracks](docs/figures/hoalac.gif)

**Digital crop · `DaNang_02`**

The blue box on the left marks the 2× crop on the right. Ship #1 kept its ID across all 143 source frames, with a mean IoU of 95.57% against its ground-truth boxes.

![Thermal footage of ship #1 crossing the frame as the digital crop follows it](docs/figures/danang.gif)

[Tracking scores](docs/results/native.csv) cover all objects in each sequence.

| Sequence | Source frames | HOTA | IDF1 | ID switches |
| --- | ---: | ---: | ---: | ---: |
| `HoaLac_S01_01` | 113 | 49.79% | 58.58% | 35 |
| `DaNang_02` | 143 | 84.39% | 94.02% | 1 |

## Detection results

All three models started from the same COCO-pretrained YOLO11n weights. TMTV-only used 1,485 frames. FLIR → TMTV trained on FLIR ADAS thermal images before fine-tuning on TMTV. TMTV Extra added 537 images from FLIR_IR_Expansion directly to the TMTV training set.

The [TMTV test set](docs/DATASETS.md) contains 802 frames from five sequences. All 294 ship annotations come from `DaNang_02`. There are no animal annotations.

[AP@50](docs/results/detection.csv) uses an IoU threshold of 0.50. AP@50–95 averages AP across ten thresholds from 0.50 to 0.95 and rewards tighter boxes. The mean across classes is mAP.

| Training | Metric | Person | Bicycle | Car | Ship | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TMTV-only | AP@50 | 52.55% | 62.08% | 92.68% | 99.85% | 76.79% |
| TMTV-only | AP@50–95 | 20.69% | **23.18%** | 70.48% | 77.31% | 47.92% |
| FLIR → TMTV | AP@50 | 63.95% | **63.81%** | **93.91%** | **99.89%** | **80.39%** |
| FLIR → TMTV | AP@50–95 | **31.34%** | 20.81% | **71.96%** | 82.21% | **51.58%** |
| TMTV Extra | AP@50 | **63.97%** | 61.13% | 92.60% | 99.88% | 79.40% |
| TMTV Extra | AP@50–95 | 29.78% | 20.74% | 68.71% | **82.84%** | 50.52% |

Compared with TMTV-only, FLIR → TMTV gained 10.64 percentage points in person AP@50–95 and lost 2.37 points in bicycle AP@50–95. Training conditions varied, so the comparison cannot isolate the effect of FLIR pretraining.

## Tracking performance

To keep IDs when confidence drops, ByteTrack compares unmatched tracks with lower-confidence detections using positions predicted by a Kalman filter.

Both TensorRT engines came from the same TMTV Extra ONNX export. On a GTX 1650, FP16 increased [compute throughput](docs/results/gpu.csv) by 11.2% over FP32 at a cost of about 0.045 percentage points in mAP@50–95.

| TMTV Extra · 640×640 · batch 1 | mAP@50–95 | Inference | Compute FPS |
| --- | ---: | ---: | ---: |
| PyTorch FP32 | 50.52% | 21.36 ms | 40.19 |
| TensorRT FP32 | 50.52% | 7.84 ms | 84.50 |
| TensorRT FP16 | 50.47% | 6.53 ms | 93.98 |

Compute FPS covers preprocessing, inference and postprocessing. [Tracking time](docs/ARCHITECTURE.md) also includes file reads and ByteTrack, excluding rendering and output writes.

| FP16 tracker | FPS | Mean latency | P95 | HOTA | IDF1 | ID switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 44.02 | 22.72 ms | 34.98 ms | 61.20% | 68.84% | 83 |
| C++ | 74.02 | 13.51 ms | 20.07 ms | 61.20% | 68.84% | 83 |

Across all five test sequences, C++ achieved **1.68× the throughput of Python**. Frame numbers, track IDs and classes matched across all [4,830 records](docs/results/native.json) in each of four runs.

The first [C++ implementation](cpp) was developed with AI assistance.

## Run the ship demo

After completing the [Windows setup](docs/SETUP.md), run `.\scripts\demo.ps1` from the project root. The script saves the video to `outputs/demo/DaNang_02.mp4`. Datasets and model files are excluded from the repository.

[Experiment results](docs/results) · [Error analysis](docs/ERROR_ANALYSIS.md) · [Local service and monitoring](docs/SERVICE.md)
