# Kurulum ve çalıştırma

[Doğrulanan sürümler](environment.json) · [Veri düzeni](DATASETS.md) · [C++ mimarisi](ARCHITECTURE.md)

Komutları proje kökünde PowerShell ile çalıştırın. Hazır yerel kurulumda doğrudan `.\scripts\demo.ps1` yeterli. Yeni klon kaynak kodu ve özetleri içerir. Ham görüntüler, checkpointler ve GPU'ya bağlı engine dosyaları yerelde tutulur.

## Python ve veri

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

PyTorch 2.7.1 CUDA 12.6, Ultralytics 8.4.228, TensorRT 10.13.3.9.post1 kullanıldı. [requirements.txt](../requirements.txt) Windows x64 üzerindeki bu kurulum içindir.

Mevcut DVC deposu aynı makinede `D:/dvc-storage/eo-ir-tracker` yolundadır. Bu depoya erişim varsa ham ve işlenmiş veriyi getirme komutu aşağıdadır.

```powershell
dvc pull data/raw/tmtv.dvc data/raw/flir.dvc data/raw/flir_dogs.dvc preprocess preprocess_flir preprocess_extra
```

Başka bir makinede veri kaynaklarını [veri belgesindeki](DATASETS.md) dizinlere çıkarın. Aşağıdaki ilk komutu yalnızca train ve test içeren yeni TMTV arşivinde çalıştırın. Baseline için FLIR ve Expansion adımları gerekmez.

```powershell
python scripts/data/split_tmtv.py
python scripts/data/preprocess_tmtv.py
python scripts/data/preprocess_flir.py
python scripts/data/preprocess_extra.py
python scripts/data/count_labels.py
```

## Eğitim ve değerlendirme

Başlangıç ağırlığı [COCO YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt) dosyasını `models/pretrained/yolo11n.pt` olarak yerleştirin. Eğitim ayarları [config.yaml](../configs/config.yaml) içindedir. Ortak batch değeri yerel 4 GB GPU için 1. Geçmiş FLIR ve transfer eğitimleri Colab'da batch 16 ile yapıldı. Aşağıdaki eğitim betikleri aynı isimli koşulara yazar. Hazır ağırlıklarla ölçüm için eğitimi atlayın.

```powershell
python scripts/training/train_tmtv_baseline.py
python scripts/training/train_flir.py
python scripts/training/train_tmtv_transfer.py
python scripts/training/train_tmtv_extra.py
python scripts/evaluation.py all
```

Yalnızca bir modeli değerlendirmek için `all` yerine `baseline`, `transfer` veya `extra` verin. Varsayılan Extra'dır. Betik `models/checkpoints/<deney>/weights/best.pt` okur. Sınıf raporu ve ağırlığın SHA-256 değeri `outputs/evaluation/test_640/<deney>/` içine yazılır. FLIR ara checkpointi `models/checkpoints/yolo11n_flir/weights/best.pt` konumundadır.

[dvc.yaml](../dvc.yaml) aynı işleri veri bağımlılıklarıyla tanımlar. Kilit dosyası üç veri hazırlama aşamasına aittir. Geçmiş eğitimler yeni DVC zinciriyle tekrar çalıştırılmadı. `dvc repro --dry evaluate track` planı gösterir. `--dry` olmadan çalıştırmak mevcut çıktıları değiştirip eğitim başlatabilir.

## Extra modelini dışa aktarma

Hazır Extra checkpointi varsa ONNX ve engine üretimi için tekrar eğitim gerekmez. ONNX FP32, opset 17, sabit giriş ve harici NMS kullanır. Engine'leri kullanılacak GPU'da oluşturun. Mevcut motor çalışıyorsa yalnızca ilgili karşılaştırma komutlarını kullanın.

```powershell
python scripts/export_onnx.py
python scripts/export_tensorrt.py
python scripts/compare_models.py
python scripts/compare_gpu.py
python scripts/tracking.py
python scripts/tracking_metrics.py pytorch_fp32
python scripts/tracking_metrics.py tensorrt_fp16
```

## C++17 ve TensorRT

1. Visual Studio 2022 Build Tools'ta MSVC x64, Windows SDK ve CMake araçlarını kurun. Antigravity'de amd64 derleme kitini seçin.
2. [OpenCV 4.12 Windows](https://github.com/opencv/opencv/releases/tag/4.12.0) paketini `D:/deps` altına çıkarın. [NVIDIA CUDA 12.9.86 arşivinin](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-12.9.86-archive.zip) yalnızca `include` dizinini `D:/deps/cuda-mini/include` altına yerleştirin. `crt/host_defines.h` doğrudan bu dizinin altında olmalı.
3. [Demo betiği](../scripts/demo.ps1) ilk çalıştırmada [NVIDIA 10.13.3 başlıklarını](https://github.com/NVIDIA/TensorRT/tree/v10.13.3/include) sabitlenmiş Git revizyonundan indirip dosya özetlerini doğrular. CUDA runtime, cudart.lib ve nvinfer_10.dll Python ortamından alınır. CMake, MSVC [LIB](https://learn.microsoft.com/en-us/cpp/build/reference/building-an-import-library-and-export-file?view=msvc-170) ile kullanılan runtime fabrikası için küçük bir import kitaplığı oluşturur. Bu yapı yalnızca bu Windows x64 kurulumuna yöneliktir. Tam CUDA Toolkit veya nvcc ile .cu derlemesi gerekmedi.

```powershell
.\scripts\demo.ps1
```

Farklı dizinler ve sekans için `-OpenCV`, `-CudaCrt`, `-Sequence`, `-TrackId` parametreleri kullanılabilir. Varsayılan çıktı `outputs/demo/DaNang_02.mp4`. Yanındaki CSV'ler izleri, süreleri ve kadraj hatasını içerir.

```powershell
$env:Path = "D:/deps/opencv/build/x64/vc16/bin;$PWD/.venv/Lib/site-packages/tensorrt_libs;$env:Path"
$engine = "models/tensorrt/yolo11n_tmtv_extra_fp16.engine"
.\build\Release\thermal_tracker.exe $engine data/raw/tmtv/test/DaNang_02 outputs/demo_full video
python scripts/compare_native.py --rounds 4
```

Girdi, sekans klasörü veya yerel video olabilir. Son argüman boşsa yalnızca CSV yazılır. `video` tam kadraj, sayı ise seçilen ID için yan yana görünüm oluşturur. Karşılaştırma her tur için `outputs/comparison/native/roundN/` altında ayrı sonuç yazar. Aynı tur numarasını yeniden çalıştırmak o turun çıktısını yeniler.

Model ve GPU olmadan C++ çekirdeğini test etmek için CMake 3.24+ ile OpenCV 4 geliştirme dosyaları yeterlidir. Windows'ta CMake ve OpenCV DLL dizinleri PATH içinde olmalı.

```powershell
cmake -S . -B build/cpu -DEOIR_TENSORRT=OFF -DOpenCV_DIR=D:/deps/opencv/build
cmake --build build/cpu --config Release --target eoir_tests
ctest --test-dir build/cpu -C Release --output-on-failure
```

## Yerel MLflow ve MinIO

Yeni kurulumda [.env.example](../.env.example) dosyasını `.env` olarak kaydedip iki alanı doldurun. Mevcut `.env` dosyasını koruyun. [Compose](../compose.yaml) servisleri yalnızca localhost'a açar. [MLflow](http://localhost:5000) metrikleri SQLite'ta, [MinIO](http://localhost:9001) dosyaları `eo-ir-tracker` bucket'ında tutar. Kalıcı dizin `storage/` altındadır.

```powershell
docker compose up -d --build
```

Yeni kayıt için `python scripts/log_mlflow.py` komutu mevcut Extra eğitimini, kare girişli test raporunu ve PyTorch takip raporunu kaydeder. ONNX, engine ve CPU/GPU karşılaştırmaları üretildikten sonra `python scripts/update_mlflow.py RUN_ID` komutunda önceki betiğin yazdığı kimliği kullanın. Eski çalışmanın kimliği betiğe gömülü değildir. Servisleri `docker compose stop` ile durdurabilirsiniz.
