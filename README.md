# EO/IR Tracker

Termal videoda YOLO11n ile nesne tespiti ve ByteTrack ile çoklu nesne takibi. Python referansı çalışıyor; sonraki ana hedef aynı modeli ONNX/TensorRT üzerinden C++ uygulamasında çalıştırmak.

## Şu anda neredeyiz?

Güncelleme: 10 Aralık 2026.

- [x] TMTV için sekans bazında train/val/test ayrımı.
- [x] Grayscale görüntülerin üç eş kanala ve kutuların YOLO biçimine dönüştürülmesi.
- [x] Yerel DVC veri takibi ve veri hazırlama aşamaları.
- [x] YOLO11n baseline, FLIR ve FLIR → TMTV transfer eğitimleri.
- [x] TMTV + ek veri eğitimi ve aynı TMTV testinde baseline karşılaştırması.
- [x] ByteTrack ile beş test sekansının takibi; dahili Kalman filtresi kullanılıyor.
- [x] ID'li MP4, kare/kutu/ID CSV'si, FPS ve gecikme JSON'ları.
- [x] Mevcut CSV'lerin geçici ortamda TrackEval 1.3.0 ile hesaplama doğrulaması.
- [x] scripts/tracking_metrics.py projeye eklendi; TrackEval yerelde kuruldu ve kalıcı tracking_metrics.csv raporu üretildi.
- [x] Seçilen best.pt için FP32 ONNX modeli üretildi.
- [ ] PyTorch / ONNX doğruluk ve hız karşılaştırması.
- [ ] GTX 1650 ile uyumlu TensorRT sürümünde engine üretimi ve doğrulama.
- [ ] C++ uygulaması ve aynı koşullarda Python/C++ performans karşılaştırması.
- [x] Docker Compose ile yerel MLflow + MinIO kurulumu.
- [x] Seçilen best.pt, eğitim parametreleri ve mevcut tespit/takip raporlarının MLflow'a kaydı.

**Seçilen model:** `models/checkpoints/yolo11n_tmtv_extra/weights/best.pt`.

Ana akış: **TMTV → YOLO11n → ByteTrack → kayıt/ölçüm → ONNX → TensorRT → C++**.

## Veri ve eğitim deneyleri

| Kaynak | Rolü |
| --- | --- |
| [TMTV Thermal-MOT](https://github.com/aquarter147/TMTV_Thermal_MOT) | Ana tespit ve takip verisi. |
| [FLIR ADAS](https://oem.flir.com/solutions/automotive/adas-dataset-form/) | Termal alana transfer öğrenme deneyi. |
| [FLIR_IR_Expansion](https://github.com/sensationTI/FLIR_IR_Expansion) | Seçilen modele eklenen köpek ve sınırlı yol görüntüleri. |

BIRDSAI dış test deneyi kapsam dışına alındı; veri, dönüşüm kodu, YAML ve ilgili yerel sonuçlar kaldırıldı.

TMTV: **1.485 train, 405 val, 802 test görüntüsü**. Val sekansları `DaNang_03`, `HoaLac_S01_07`, `HoaLac_S02_05`; kaynak test sekansları korundu. Aynı sekansın kareleri rastgele farklı gruplara dağıtılmadı.

| Kaynak sınıf ID | YOLO sınıf ID | Sınıf |
| --- | --- | --- |
| 1 | 0 | person |
| 2 | 1 | bicycle (kaynak adı: bike) |
| 4 | 2 | car |
| 5 | 3 | ship |
| 6 | 4 | animal |

TMTV ham etiketi: `frame, track_id, x, y, w, h, class`. YOLO tespit etiketleri merkez koordinatlarıyla normalize edilir; takip değerlendirmesinde kaynak kimlikler korunur.

Termal kanal hazırlığı `R=G=B=I` biçimindedir. Bu işlem yeni renk veya sıcaklık bilgisi üretmez. FLIR ve ek verideki mevcut görüntüler için hardlink kullanılarak yeniden görüntü kaydı önlenir.

| Deney | Başlangıç ve eğitim verisi | Eğitim batch'i |
| --- | --- | --- |
| yolo11n_thermal | COCO başlangıcı → TMTV, yerel baseline | 1 |
| yolo11n_flir | COCO başlangıcı → FLIR | 16, Colab |
| yolo11n_tmtv_transfer | FLIR checkpointi → TMTV | 16, Colab |
| yolo11n_tmtv_extra | COCO başlangıcı → TMTV + ek veri; seçilen model | 1, yerel |

Seçilen ek verili koşu FLIR fine-tuning sonucu olarak adlandırılmaz. Bu koşunun başlangıcında kullanılan `yolo11n.pt`, COCO başlangıç ağırlığıyla aynı dosyaydı.

Ek eğitim verisi 537 görüntüdür; person 545, bicycle 19, car 1.257 ve animal 514 kutusu içerir. Bicycle için ek veri desteği sınırlıdır.

## Tespit sonuçları

Aynı TMTV testinde 802 görüntü ve 5.025 kutu değerlendirildi:

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| Yerel baseline | %78,9 | %75,4 | %76,2 | %48,1 |
| Ek verili model | %78,5 | %78,5 | %79,4 | %50,7 |

Kaynak sonuçlar: `outputs/evaluation/yolo11n_thermal/metrics.json` ve `outputs/evaluation/yolo11n_tmtv_extra/metrics.json`.

Testte animal etiketi yoktur; genel test mAP'i person, bicycle, car ve ship sınıflarını kapsar. Animal için son TMTV val sonucu AP50 %86,6, AP50-95 %44,9 ve recall %62,8'dir; bağımsız hayvan test başarısı olarak sunulmaz.

## Takip ve hız sonuçları

Windows, GTX 1650 4 GB, PyTorch 2.7.1+cu126, Ultralytics 8.4.228, `imgsz=640`, çıkarım batch=1.

Her sekans için ilk 10 kare hız hesabında ısınma olarak dışarıda bırakıldı; tüm kareler takip kayıtlarında bulunur. Süre görüntü okuma + YOLO + ByteTrack'ı kapsar. Çizim, MP4/CSV/JSON yazımı ve model yükleme bu süreye dahil değildir. CUDA tamamlanması beklenir. MP4 oynatma hızı 10 FPS'dir ve aşağıdaki işlem FPS'sinden ayrıdır.

| Sekans | Ölçülen kare | İşlem FPS | Ortalama ms | P95 ms |
| --- | ---: | ---: | ---: | ---: |
| DaNang_02 | 133 | 20,15 | 49,63 | 67,84 |
| HoaLac_S01_01 | 103 | 14,53 | 68,82 | 97,96 |
| HoaLac_S01_02 | 182 | 17,62 | 56,75 | 80,29 |
| HoaLac_S02_01 | 173 | 17,19 | 58,18 | 76,38 |
| HoaLac_S04_01 | 161 | 19,34 | 51,70 | 75,13 |

Takip CSV biçimi: `frame,id,x,y,w,h,score,class`. Kutu koordinatları piksel cinsinden sol üst x/y ve genişlik/yüksekliktir; sınıflar yukarıdaki YOLO ID'leridir.

Bu CSV'lerin kaynak `gt.txt` dosyalarıyla TrackEval 1.3.0 üzerinden karşılaştırılması:

| Sekans | HOTA (%) | IDF1 (%) | IDSW |
| --- | ---: | ---: | ---: |
| DaNang_02 | 83,84 | 93,84 | 0 |
| HoaLac_S01_01 | 53,78 | 64,70 | 24 |
| HoaLac_S01_02 | 57,25 | 62,66 | 27 |
| HoaLac_S02_01 | 85,39 | 97,71 | 1 |
| HoaLac_S04_01 | 24,71 | 33,84 | 10 |
| ALL | **63,99** | **72,81** | **62** |

Eşleşmelerde sınıf uyumu zorunludur; nesneler birlikte değerlendirilir. HOTA, IoU 0,05–0,95 eşiklerinin ortalamasıdır. IDF1 ve CLEAR/IDSW için IoU eşiği 0,5'tir. ALL satırı basit sekans skoru ortalamasıyla değil, TrackEval `combine_sequences` ile hesaplanır. Bunlar projenin sınıf uyumlu toplu ölçümleridir; farklı değerlendirme protokolleriyle doğrudan benchmark kıyası yapılmaz.

Kaynak: [TrackEval](https://pypi.org/project/trackeval/1.3.0/). GPU bellek ölçümü ve C++/TensorRT hız karşılaştırması henüz yapılmadı.

## Dosyalar ve komutlar

```text
scripts/
  data/
    split_tmtv.py
    preprocess_tmtv.py
    preprocess_flir.py
    preprocess_extra.py
    count_labels.py
  training/
    train_tmtv_baseline.py
    train_flir.py
    train_tmtv_transfer.py
    train_tmtv_extra.py
  evaluation.py
  tracking.py
  tracking_metrics.py
  log_mlflow.py
  export_onnx.py
```

| Dosya | Görevi |
| --- | --- |
| scripts/data/split_tmtv.py | İlk TMTV ayrımı için seçilen train sekanslarını val'e taşır; ayrım zaten yapılmıştır. |
| scripts/data/preprocess_tmtv.py | Üç kanallı TMTV görüntülerini ve YOLO etiketlerini üretir. |
| scripts/data/preprocess_flir.py | FLIR COCO etiketlerini YOLO biçimine dönüştürür. |
| scripts/data/preprocess_extra.py | Ek görüntüleri TMTV sınıflarıyla hazırlar. |
| scripts/data/count_labels.py | TMTV ve FLIR sınıf sayımlarını çıkarır. |
| scripts/training/ | Ayrı baseline, FLIR, transfer ve ek veri eğitim girişleri. |
| scripts/evaluation.py | Seçilen checkpointi TMTV testinde değerlendirir; model config["name"] ile seçilir. |
| scripts/tracking.py | Test sekanslarını ayrı takip durumlarıyla işler; MP4, CSV ve JSON üretir. |
| scripts/tracking_metrics.py | Takip CSV kayıtlarını ham GT ile karşılaştırıp HOTA, IDF1 ve IDSW raporu üretir. |
| scripts/log_mlflow.py | Seçilen best.pt, eğitim parametreleri ve mevcut tespit/takip metriklerini MLflow'a kaydeder. |
| scripts/export_onnx.py | Seçilen best.pt dosyasını sabit girişli FP32 ONNX modeline dönüştürür. |
| compose.yaml | Yerel MLflow sunucusu ve MinIO servisini başlatır; verileri storage/ altında tutar. |

Proje kökünde:

```powershell
cd D:\eo-ir-tracker
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```powershell
python scripts/data/count_labels.py
python scripts/evaluation.py
python scripts/tracking.py
```

Tespit raporları `outputs/evaluation/`, takip çıktıları `outputs/tracking/` altındadır. Eğitim ayarları `configs/config.yaml`, veri yolları `configs/datasets/`, DVC aşamaları `dvc.yaml` içindedir.

`requirements.txt` doğrudan kullanılan yerel Python paketlerini sabitler: eğitim/takip, TrackEval, DVC, MLflow istemcisi ve ONNX araçları. TrackEval'in SciPy gibi hesaplama bağımlılıkları pip tarafından kurulur. MLflow sunucusu ve boto3 sürümleri `compose.yaml` içinde tanımlıdır. Yerel CUDA 12.6 PyTorch kurulumu için verilen index kullanılır; Colab/Kaggle'ın hazır PyTorch ortamı ayrı değerlendirilir.

### IDF1, HOTA ve ID değişimini tekrar hesaplama

Uygulama: [scripts/tracking_metrics.py](scripts/tracking_metrics.py). TrackEval 1.3.0 ve SciPy 1.17.1 yerel ortamda kurulu; kalıcı sonuç dosyası outputs/tracking/tracking_metrics.csv olarak üretilmiştir.

```powershell
python scripts/tracking_metrics.py
```

Bu komut mevcut takip CSV'lerini ve kaynak gt.txt dosyalarını okur; model tekrar çalıştırılmaz.

## Yerel MLflow / MinIO

Docker Compose ile MLflow 3.18.1 ve MinIO yerelde kuruldu. Seçilen `yolo11n_tmtv_extra` modelinin `best.pt` dosyası ve mevcut metrikleri ilk kez kaydedildi.

| Bileşen | Tutulan veri | Yerel konum |
| --- | --- | --- |
| DVC | Veri sürümleri ve veri hazırlama bağımlılıkları | .dvc/cache ve mevcut yerel DVC remote |
| MLflow backend | Run, parametre ve metrikler | storage/mlflow/mlflow.db |
| MinIO artifact store | Model dosyası, eğitim ayarları, grafik ve raporlar | storage/minio/; eo-ir-tracker bucket'ı |

Arayüzler: [MLflow](http://localhost:5000), [MinIO](http://localhost:9001). MinIO API adresi `http://localhost:9000`'dır. MinIO giriş bilgileri proje kökündeki `.env` dosyasındadır.

Proje kökünde servisleri başlatma ve mevcut sonuçları kaydetme:

```powershell
docker compose up -d --build
python scripts/log_mlflow.py
```

`log_mlflow.py` her çalıştırmada `eo-ir-tracker` deneyi altında yeni bir `yolo11n_tmtv_extra` run'ı açar. Eğitim parametreleri `args.yaml` dosyasından okunur; tracker adı ByteTrack olarak kaydedilir. Tespit metrikleri `test/`, takip kalitesi `tracking/`, FPS ve gecikmeler `speed/` altında görünür. HOTA ve IDF1, kaynak CSV'deki yüzde ölçeğiyle kaydedilir.

Run dosyaları `model/best.pt`, `training/args.yaml`, `training/results.csv`, takip metriklerinin CSV/JSON dosyaları ve tespit değerlendirme raporlarıdır. MLflow bu dosyaları MinIO'ya aktarır. Veri setleri DVC ile izlenir.

Servisleri durdurma:

```powershell
docker compose stop
```

Kalıcı servis verileri proje altındaki `storage/` klasöründe, D: diskinde tutulur. `.env` ve `storage/` Git dışında kalır. MinIO, `RELEASE.2025-10-15T17-29-55Z` kaynak sürümünden derlenir; ilk kurulum bu yüzden daha uzun sürebilir.

Kaynaklar: [MLflow artifact store](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/), [MinIO sürüm notları](https://github.com/minio/minio/releases/tag/RELEASE.2025-10-15T17-29-55Z).

## ONNX dönüşümü

Betik: [scripts/export_onnx.py](scripts/export_onnx.py). Seçilen `best.pt` için FP32, statik `1×3×640×640` giriş, opset 17 ve sadeleştirilmiş grafik kullanılır. NMS modelin dışında bırakılır. Buradaki batch=1, çıkarım girişidir.

```powershell
python scripts/export_onnx.py
```

Üretilen model: `models/onnx/yolo11n_tmtv_extra.onnx`. Giriş FP32 `1×3×640×640`, opset 17 olarak doğrulandı. PyTorch ile doğruluk ve hız karşılaştırması henüz yapılmadı. ONNX ve TensorRT dosyaları doğrulandıktan sonra MLflow/MinIO kaydına eklenecek.

Kaynak: [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx/).

## ONNX sonrasında API gerekir mi?

İlk hedef yerel C++ görüntü işleme uygulamasıdır; HTTP API bu akışın zorunlu bir adımı değildir. ONNX çıktısı doğrulanacak, sonra TensorRT ve C++ uygulaması hazırlanacak. Dış istemcilere ağ üzerinden çıkarım sunulması istenirse ayrıca bir API eklenebilir.

## Denetimde açık kalan noktalar

- Eski train_tmtv_transfer.py girişi models/checkpoints/yolo11n_flir/weights/best.pt yolunu bekliyor; mevcut FLIR ağırlığı yolo11n_flir/checkpoints/yolo11n_flir/weights/best.pt altında. Eski transfer deneyi yeniden çalıştırılacaksa yol düzeltilmeli.
- DVC train aşaması baseline modelini üretiyor; evaluate aşaması seçilen ek verili modeli okuyor. Seçilen modelin eğitimi ve takip raporu henüz uçtan uca DVC zincirinde tanımlı değil.
- docs/ROADMAP.md ve docs/DATASETS.md ilk hazırlık durumunu anlatan eski notlar içeriyor. docs/environment.json 6 Aralık 2026 tarihli ilk ortam gözlemidir. Güncel ilerleme için bu README esas alınmalı.

## Sıradaki adımlar

1. PyTorch ve ONNX modellerinin aynı TMTV testinde, eşit giriş ve donanım koşullarında doğruluk ve hızını karşılaştırmak.
2. GTX 1650'yi destekleyen TensorRT sürümüyle engine üretmek.
3. C++ ön işleme, çıkarım, son işleme ve takip uygulamasını tamamlayıp eşit koşullarda ölçmek.
4. Doğrulanan ONNX ve TensorRT çıktılarını modelin MLflow kaydıyla ilişkilendirip MinIO'da saklamak.

## Git'e ne gider?

- Kodlar, config'ler, README, requirements, CMake ve DVC metaverileri Git'te tutulur.
- Ham/işlenmiş veri, model ağırlıkları, ONNX/engine, takip videoları ve rapor çıktıları Git dışında kalır.
- Yerel MLflow/MinIO depoları, veritabanları, ortamlar, cache ve arşivler Git dışında kalır.
- Gerçek .env dosyaları dışarıda; .env.example ve DVC .dvc dosyaları sürümlemeye açıktır.

`scripts/` çalışan Python komutlarını içerir. `cpp/` henüz uygulama iskeletidir; çalışan C++ hedefi yoktur.
