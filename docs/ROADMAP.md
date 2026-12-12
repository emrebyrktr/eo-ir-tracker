# Sürüm kapsamı ve sınırlar

## 12 Aralık 2026'da doğrulananlar

| Alan | Kanıt |
| --- | --- |
| Veri ayrımı, sınıflar ve termal dönüşüm | [2.692 kare ve 15.223 kutu](DATASETS.md) |
| Üç eğitim stratejisinin aynı testte değerlendirilmesi | [Sınıf metrikleri](results/detection.csv) |
| ONNX, TensorRT FP32 ve FP16 | [CPU](results/cpu.csv) ve [GPU](results/gpu.csv) |
| ByteTrack ve Kalman filtresi | [C++ testleri](../cpp/tests/test.cpp) ve [TrackEval](results/native.csv) |
| C++ sekans ve video girişi, MP4 ve CSV kaydı | [Demo](../scripts/demo.ps1) ve [mimari](ARCHITECTURE.md) |
| Seçilen ID ile dijital kadraj | [Merkezleme grafiği](results/crop.svg) |
| Python ve C++ karşılaştırması | [Dört tur](results/native.json) ve [aşama süreleri](results/stages.csv) |
| Yerel deney saklama | [DVC](../dvc.yaml), [MLflow ve MinIO](SETUP.md) |

## Bu sonuçların geçerli olduğu alan

Ölçümler sabit kameralı, kayıtlı TMTV sekanslarında ve tek bir GTX 1650 üzerinde yapıldı. Uygulama dosyaları sırayla işler. Gerçek kamera, hareketli platform, canlı kuyruk, Jetson, INT8 veya RGB-termal füzyon ölçümü yoktur. Termal görüntüyü üç kanala kopyalamak görünür ışık sensörü eklemez. Dijital kadraj yalnızca görüntüleme içindir.

C++ testi Extra motorunu doğrular. En yüksek tespit sonucunu veren FLIR → TMTV modelinin aynı takip deneyinden nasıl çıkacağı henüz bilinmiyor. Yeni bir karşılaştırmada doğrulama sekanslarıyla karar verilip bağımsız test yalnızca son raporda kullanılmalıdır.

[Sınıf bazında hata analizi ve deney planı](ERROR_ANALYSIS.md)
