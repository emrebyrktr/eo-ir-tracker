# EO/IR Tracker

C++17, OpenCV ve TensorRT ile termal nesne tespiti, ByteTrack/Kalman ile çoklu nesne takibi ve sanal kamera yönlendirme projesi.

## Mevcut durum

TMTV verisi kullanıcı tarafından `data/raw/tmtv/` içine çıkarıldı. Kaynak veri şu anda resmî train/test yapısındadır; doğrulama ayrımı kullanıcı tarafından kodla yapılacak. Otomatik oluşturulan split kopyaları ve yardımcı dosyalar kaldırıldı. YOLO etiket dönüşümü, üç kanal hazırlığı, eğitim, takip uygulaması ve TensorRT çalışma zamanı henüz uygulanmadı. `.example.yaml` dosyaları veri hazırlığı tamamlandıktan sonra düzenlenecek taslaklardır.

Başlangıç veri seti: [TMTV Thermal-MOT](https://github.com/aquarter147/TMTV_Thermal_MOT). Kaynak ve indirme bilgileri: [docs/DATASETS.md](docs/DATASETS.md).

## İlk sürüm

- Gerçek termal görüntülerde YOLO11n fine-tuning.
- Tek kanallı 8 bit görüntünün üç eş kanala çoğaltılması.
- PyTorch → ONNX → TensorRT dönüşümü ve çıktı tutarlılığı kontrolü.
- C++ ile ön işleme, çıkarım, son işleme ve ByteTrack.
- Kalman tahmini/güncellemesi, iki aşamalı eşleştirme ve takip yaşam döngüsü.
- Seçilen nesneyi görüntü kırparak izleyen sanal kamera.
- Tespit/takip doğruluğu, gecikme ve bellek raporu.

İlk veri kaynağı termaldir. Görünür ışık modu ve RGB-termal füzyon sonraki sürümler içindir.

## Klasörler

```text
eo-ir-tracker/
  configs/          Veri kaynağı, ön işleme, eğitim ve çalışma ayarları
  cpp/              C++ başlıkları, kaynaklar, uygulamalar ve testler
  python/           Veri hazırlama, eğitim, export ve değerlendirme
  scripts/          Kullanıcının yazacağı komut satırı araçları
  data/             Arşiv, ham veri, split kayıtları ve işlenmiş veri
  models/           Hazır ağırlıklar, checkpoint, ONNX ve TensorRT engine
  outputs/          Tespitler, takip sonuçları, videolar ve benchmark
  docs/             Veri kararı, mimari, donanım kaydı ve yol haritası
  third_party/      İleride kullanılacak dış kodun kaynak/lisans kayıtları
```

## Başlangıç sırası

1. [Veri seti notlarını](docs/DATASETS.md) incele.
2. Train içindeki seçilmiş sekansları val grubuna ayıran kodu yaz ve çalıştır; test grubunu koru.
3. YOLO etiket dönüşümü ve üç kanallı termal veri hazırlama kodunu geliştir; aynı ayrımı kullan.
4. Python/CUDA/PyTorch/Ultralytics/TensorRT sürüm matrisini seç ve sabitle.
5. Python referansı ve ardından C++ uygulamasını geliştir.

GTX 1650 için başlangıç: tek akış, YOLO11n, 640×640 model girdisi, batch=1. FP32 referansı ile FP16 performansı ölçülerek karşılaştırılacak. Ölçülmüş FPS sonucu henüz yok.

Bkz. [mimari](docs/ARCHITECTURE.md), [yol haritası](docs/ROADMAP.md), [donanım kaydı](docs/environment.json).
