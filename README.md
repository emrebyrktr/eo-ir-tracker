# EO/IR Tracker

Termal videoda YOLO11n ile nesne tespiti ve ByteTrack ile çoklu nesne takibi. Python referansı ve TensorRT FP16/ByteTrack akışı GTX 1650 üzerinde ölçüldü; sonraki ana hedef aynı akışı C++ uygulamasında çalıştırmak.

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
- [x] PyTorch / ONNX doğruluk ve hızının CPU/FP32 koşullarında karşılaştırılması.
- [x] GTX 1650 üzerinde TensorRT FP32 ve FP16 engine üretimi ve yükleme doğrulaması.
- [x] PyTorch FP32 / TensorRT FP32 / TensorRT FP16 GPU doğruluk ve hız karşılaştırması.
- [x] Tespit ve takip karşılaştırmalarıyla TensorRT FP16 çıkarım engine'inin seçimi.
- [x] FP16 engine ile takip hızı ve HOTA/IDF1/IDSW doğrulaması.
- [ ] C++ uygulaması ve aynı koşullarda Python/C++ performans karşılaştırması.
- [x] Docker Compose ile yerel MLflow + MinIO kurulumu.
- [x] Seçilen best.pt, eğitim parametreleri ve mevcut tespit/takip raporlarının MLflow'a kaydı.

**Seçilen model:** `models/checkpoints/yolo11n_tmtv_extra/weights/best.pt`.

**Seçilen çıkarım engine'i:** `models/tensorrt/yolo11n_tmtv_extra_fp16.engine`; seçim aynı GTX 1650 üzerindeki tespit ve ByteTrack karşılaştırmalarıyla desteklendi.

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

## Teknik seçimlerin gerekçesi

| Seçim | Projedeki gerekçe |
| --- | --- |
| YOLO11n | GTX 1650'nin 4 GB belleğinde çalışabilecek küçük bir tespit modeliyle gerçek zamanlı çıkarım hedeflemek. |
| Üç eş termal kanal | COCO başlangıçlı modelin üç kanallı girişini kullanmak; görüntüye renk veya ek sıcaklık bilgisi kazandırmaz. |
| Sekans bazında ayrım | Aynı sahnenin ardışık karelerinin train ve val/test arasında dağılmasından doğabilecek veri sızıntısını azaltmak. |
| ByteTrack ve dahili Kalman filtresi | Tespitleri zaman içinde kimliklerle eşleştirmek; hareket tahmini ve düşük güvenli tespitlerden yararlanarak sürekliliği desteklemek. |
| ONNX | Aynı öğrenilmiş modeli farklı çıkarım ortamlarında doğrulamak ve TensorRT/C++ akışına taşımak. |
| Statik 640×640 ve çıkarım batch=1 | Tek karelik takip akışını temsil etmek, sabit girişle karşılaştırmayı ve C++ bellek yönetimini kolaylaştırmak. |
| Engine dışında NMS | Ortak son işlemle karşılaştırma yapmak ve C++ tarafındaki eşik/çıktı yönetimini açık tutmak. |
| TensorRT FP32 | TensorRT optimizasyonlarının etkisini, düşük hassasiyet dönüşümünden ayrı ölçmek için referans engine üretmek. |
| TensorRT FP16 | FP32 engine'e göre %11,2 daha yüksek hesaplama FPS'si ve 0,045 yüzde puan mAP50-95 kaybı nedeniyle seçilen çıkarım engine'i. |
| INT8'i sonraki deney olarak bırakmak | Temsilî termal görüntülerle ayrıca kalibrasyon ve doğruluk değerlendirmesi gerektirdiği için önce FP32/FP16 referanslarını tamamlamak. |
| DVC + MLflow + MinIO | Veri sürümlerini DVC'de, deney parametre/metriklerini MLflow'da, model ve rapor dosyalarını yerel MinIO'da tutmak. |

FP32 ve FP16, hesaplanan sayıların temsil biçimidir. Örneğin bir milyon sayı FP32'de yaklaşık 4 MB, FP16'da 2 MB yer kaplar; toplam engine boyutu ve VRAM kullanımı ara sonuçlara ve çalışma alanına da bağlıdır. INT8, ölçeklerle eşlenen 8 bit tam sayıları kullanır. Görüntü dosyasının 8 bit piksel kodlaması ise bu hesap hassasiyetinden bağımsızdır.

GTX 1650'de Tensor Core bulunmadığı için FP16'nın hıza etkisi aynı GPU'da FP32 engine ile karşılaştırılarak ölçüldü; mevcut tespit ölçümünde ek %11,2 hesaplama FPS'si sağladı. TensorRT 10'daki FP16 bayrağı uygun katmanlarda FP16 kullanımına izin verir; bütün katmanların veya giriş/çıkışın FP16 olmasını zorunlu kılmaz. Engine giriş/çıkışlarının FP32 olması bu yüzden beklenen bir durumdur.

Kaynaklar: [NVIDIA GTX 1650 özellikleri](https://www.nvidia.com/en-eu/geforce/graphics-cards/compare/), [TensorRT precision kontrolü](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html), [INT8 ve kalibrasyon](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html).

## Tespit sonuçları

Aynı TMTV testinde 802 görüntü ve 5.025 kutu değerlendirildi:

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| Yerel baseline | %78,9 | %75,4 | %76,2 | %48,1 |
| Ek verili model | %78,5 | %78,5 | %79,4 | %50,7 |

Kaynak sonuçlar: `outputs/evaluation/yolo11n_thermal/metrics.json` ve `outputs/evaluation/yolo11n_tmtv_extra/metrics.json`.

Testte animal etiketi yoktur; genel test mAP'i person, bicycle, car ve ship sınıflarını kapsar. Animal için son TMTV val sonucu AP50 %86,6, AP50-95 %44,9 ve recall %62,8'dir; bağımsız hayvan test başarısı olarak sunulmaz.

## Takip ve hız sonuçları

### İlk Python takip ölçümü (önceki ayarlar)

Bu ilk ölçümün kayıtları `outputs/tracking/` kökündedir. Aynı ayarlarla yeniden çalıştırılan best.pt / FP16 karşılaştırması aşağıdaki güncel bölümde yer alır.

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

Kaynak: [TrackEval](https://pypi.org/project/trackeval/1.3.0/). GPU bellek ölçümü ve C++ uygulamasının performans karşılaştırması henüz yapılmadı; tamamlanan GPU tespit karşılaştırması aşağıdadır.

### Güncel ByteTrack karşılaştırması: best.pt / TensorRT FP16

İki model aynı GTX 1650 üzerinde, aynı beş TMTV test sekansında yeniden çalıştırıldı. Ortak ayarlar: statik 640×640 giriş, batch=1, `rect=False`, `conf=0.1`, NMS `iou=0.7` ve aynı `bytetrack.yaml`. Her sekans için yeni takip durumu başlatıldı; kareler arasında `persist=True` kullanıldı.

Süre görüntü okuma + ön işlem + model + NMS + ByteTrack'ı kapsar; CUDA tamamlanması beklenir. Model yükleme, çizim ve MP4/CSV/JSON yazımı hariçtir. Her sekansın ilk 10 karesi yalnız hız hesabından çıkarıldı: model başına 752 kare hız ölçümüne, 802 karenin tamamı takip kalitesi hesabına katıldı.

| Metrik | best.pt / PyTorch FP32 | TensorRT FP16 | Değişim |
| --- | ---: | ---: | --- |
| Yaklaşık genel FPS | 33,02 | 63,63 | +%92,7 |
| Yaklaşık ortalama gecikme (ms) | 30,28 | 15,72 | -%48,1 |
| HOTA (%) | 61,30 | 61,20 | -0,10 puan |
| IDF1 (%) | 68,46 | 68,84 | +0,38 puan |
| IDSW | 98 | 83 | -15 adet (-%15,3) |

Genel ortalama gecikme, sekansların ölçülen kare sayılarıyla ağırlıklandırıldı: `sum(kare_sayısı × sekans_ortalama_ms) / sum(kare_sayısı)`. Genel FPS `1000 / genel_ortalama_ms` ile hesaplandı. Kaynak JSON'lar iki ondalığa yuvarlandığı için bu iki genel hız değeri yaklaşık sonuçlardır. HOTA/IDF1/IDSW, ilgili raporların TrackEval `ALL` satırlarından alındı.

Sekans bazında hız ve gecikme:

| Sekans | Ölçülen kare / model | FPS (PyTorch → FP16) | Ortalama ms (PyTorch → FP16) | P95 ms (PyTorch → FP16) |
| --- | ---: | ---: | ---: | ---: |
| DaNang_02 | 133 | 38,71 → 65,78 | 25,83 → 15,20 | 37,85 → 20,70 |
| HoaLac_S01_01 | 103 | 28,45 → 57,86 | 35,15 → 17,28 | 58,18 → 21,97 |
| HoaLac_S01_02 | 182 | 29,15 → 59,70 | 34,30 → 16,75 | 60,63 → 21,72 |
| HoaLac_S02_01 | 173 | 33,12 → 60,42 | 30,19 → 16,55 | 54,27 → 21,52 |
| HoaLac_S04_01 | 161 | 37,88 → 76,48 | 26,40 → 13,08 | 51,22 → 17,28 |

P95 değerleri her sekans için ayrı hesaplanmıştır ve hepsinde azalmıştır. Ham kare süreleri saklanmadığından tüm sekansların birleşik P95'i hesaplanmadı; sekans P95'lerinin ortalaması alınmadı.

Sekans bazında takip kalitesi:

| Sekans | HOTA (%) (PyTorch → FP16) | IDF1 (%) (PyTorch → FP16) | IDSW (PyTorch → FP16) |
| --- | ---: | ---: | ---: |
| DaNang_02 | 84,30 → 84,39 | 93,70 → 94,02 | 1 → 1 |
| HoaLac_S01_01 | 50,94 → 49,79 | 59,55 → 58,58 | 47 → 35 |
| HoaLac_S01_02 | 54,61 → 55,55 | 58,26 → 60,73 | 34 → 31 |
| HoaLac_S02_01 | 82,64 → 82,64 | 94,19 → 94,23 | 5 → 5 |
| HoaLac_S04_01 | 25,49 → 25,43 | 31,79 → 31,97 | 11 → 11 |
| ALL | 61,30 → 61,20 | 68,46 → 68,84 | 98 → 83 |

Bu ölçüm FP16 engine seçimini destekliyor: takip akışı yaklaşık 1,93 kat hızlandı, ortalama gecikme %48,1 azaldı. HOTA 0,10 puan düşerken IDF1 0,38 puan arttı ve ID değişimleri %15,3 azaldı. Sekans bazındaki kalite değişimleri farklı yönlerde; örneğin HoaLac_S01_01'de HOTA ve IDF1 düşerken IDSW azaldı. Toplu sonuçlar, daha yüksek hızla yakın takip kalitesi elde edildiğini gösteriyor.

Bu hız kazancı PyTorch FP32'den TensorRT FP16'ya geçişin toplam etkisidir. FP16 hassasiyetinin tek başına ek etkisi için önceki TensorRT FP32/FP16 tespit karşılaştırması kullanılır. Tespit değerlendirmesindeki 93,98 FPS ile buradaki takip FPS'si farklı süre kapsamlarına sahiptir.

Kaynaklar: `outputs/tracking/pytorch_fp32/` ve `outputs/tracking/tensorrt_fp16/` altındaki sekans JSON'ları ve `tracking_metrics.csv` dosyaları. Eski kök klasör sonuçları önceki takip protokolüne aittir; güncel FP16 karşılaştırmasının referansı aynı ayarlarla yeniden üretilen `pytorch_fp32` kayıtlarıdır.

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
  compare_models.py
  export_tensorrt.py
  compare_gpu.py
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
| scripts/tracking.py | best.pt ve FP16 engine'i aynı ByteTrack ayarlarıyla işler; model klasörlerinde MP4, CSV ve FPS/gecikme JSON'ları üretir. |
| scripts/tracking_metrics.py | Model klasörünü argüman olarak alır; CSV'leri ham GT ile karşılaştırıp HOTA, IDF1 ve IDSW raporu üretir. |
| scripts/log_mlflow.py | Seçilen best.pt, eğitim parametreleri ve mevcut tespit/takip metriklerini MLflow'a kaydeder. |
| scripts/export_onnx.py | Seçilen best.pt dosyasını sabit girişli FP32 ONNX modeline dönüştürür. |
| scripts/compare_models.py | PyTorch ve ONNX doğruluk/hızını aynı CPU/FP32 koşullarında karşılaştırır. |
| scripts/export_tensorrt.py | Doğrulanan ONNX modelinden GTX 1650 için FP32 ve FP16 engine üretir. |
| scripts/compare_gpu.py | PyTorch FP32 ve TensorRT FP32/FP16 doğruluk ve hızını aynı GTX 1650 üzerinde karşılaştırır. |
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

`requirements.txt` doğrudan kullanılan yerel Python paketlerini sabitler: eğitim/takip, TrackEval, DVC, MLflow istemcisi, ONNX araçları ve CUDA 12 TensorRT paketi. TrackEval'in SciPy gibi hesaplama bağımlılıkları pip tarafından kurulur. MLflow sunucusu ve boto3 sürümleri `compose.yaml` içinde tanımlıdır. Yerel CUDA 12.6 PyTorch kurulumu için verilen index kullanılır; Colab/Kaggle'ın hazır PyTorch ortamı ayrı değerlendirilir.

### IDF1, HOTA ve ID değişimini tekrar hesaplama

Uygulama: [scripts/tracking_metrics.py](scripts/tracking_metrics.py). TrackEval 1.3.0 ve SciPy 1.17.1 yerel ortamda kurulu. Güncel raporlar `outputs/tracking/<model>/tracking_metrics.csv` dosyalarındadır; kökteki rapor ilk Python ölçümüne aittir.

```powershell
python scripts/tracking_metrics.py pytorch_fp32
python scripts/tracking_metrics.py tensorrt_fp16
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

Üretilen model: `models/onnx/yolo11n_tmtv_extra.onnx`. Giriş FP32 `1×3×640×640`, opset 17 olarak doğrulandı. PyTorch ile CPU doğruluk/hız karşılaştırması tamamlandı. ONNX ve engine dosyaları ile yeni karşılaştırma raporlarının mevcut MLflow/MinIO kaydına eklenmesi henüz yapılmadı.

Kaynak: [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx/).

### PyTorch / ONNX CPU karşılaştırması

Aynı 802 TMTV test görüntüsü, CPU/FP32, statik 640×640 giriş, batch=1, `rect=False`, `conf=0.001` ve NMS `iou=0.7` ile değerlendirildi.

| Model | mAP50 (%) | mAP50-95 (%) | Çıkarım ms | Hesaplama ms | Hesaplama FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 79,40 | 50,52 | 152,12 | 156,51 | 6,39 |
| ONNX FP32 | 79,40 | 50,52 | 110,88 | 119,52 | 8,37 |

Kaynak: `outputs/comparison/comparison.csv`. Genel test mAP'i sayısal yuvarlama düzeyinde korunurken ONNX bu CPU ölçümünde yaklaşık 1,31 kat hesaplama FPS'si sağladı. Betik: [scripts/compare_models.py](scripts/compare_models.py).

Hesaplama ms, Ultralytics'in ölçtüğü ön işlem + çıkarım + son işlem sürelerinin görüntü başına toplamıdır; FPS `1000 / hesaplama_ms` olarak hesaplanır. Veri yükleme/letterbox, model yükleme, metrik hesaplama ve ByteTrack bu süreye dahil değildir.

## TensorRT dönüşümü ve GPU karşılaştırması

Betik: [scripts/export_tensorrt.py](scripts/export_tensorrt.py). Doğrulanan FP32 ONNX modeli, yerel GTX 1650 üzerinde TensorRT `10.13.3.9.post1` / CUDA 12 paketiyle doğrudan TensorRT API'si kullanılarak iki engine'e derlendi. Bu sürüm, kullanılan FP16 builder bayrağına dayalı TensorRT 10 API'sini sabitlemek için seçildi.

```powershell
python scripts/export_tensorrt.py
```

Üretilen dosyalar:

- `models/tensorrt/yolo11n_tmtv_extra_fp32.engine`
- `models/tensorrt/yolo11n_tmtv_extra_fp16.engine`

İki engine de aynı GTX 1650 üzerinde deserialize edildi. Giriş `images`: FP32 `[1,3,640,640]`; çıkış `output0`: FP32 `[1,9,8400]`. FP16 dosyası, FP16 kullanımına izin verilerek derlenen engine'dir; katmanların gerçek uygulama hassasiyetleri bu aşamada tek tek ölçülmedi.

Derlemedeki `WORKSPACE=1 GiB`, geçici çalışma alanı için üst sınırdır; toplam VRAM sınırı değildir. Engine'ler GPU, TensorRT sürümü ve işletim sistemiyle ilişkilidir. Bu dosyalar ham TensorRT engine'leridir; sınıf adları değerlendirmede veri YAML'ından alınır.

PyTorch FP32, TensorRT FP32 ve TensorRT FP16 aynı GTX 1650'de, 802 görüntülük TMTV test bölümünde, batch=1, 640×640, `rect=False`, `conf=0.001` ve NMS `iou=0.7` ile karşılaştırıldı. Betik: [scripts/compare_gpu.py](scripts/compare_gpu.py). Kaynak: `outputs/comparison/gpu/comparison.csv`.

| Model | mAP50 (%) | mAP50-95 (%) | Çıkarım ms | Hesaplama ms | Hesaplama FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 79,40 | 50,52 | 21,36 | 24,88 | 40,19 |
| TensorRT FP32 | 79,40 | 50,52 | 7,84 | 11,83 | 84,50 |
| TensorRT FP16 | 79,18 | 50,47 | 6,53 | 10,64 | 93,98 |

### Engine seçimi: TensorRT FP16

Seçilen çıkarım dosyası `models/tensorrt/yolo11n_tmtv_extra_fp16.engine`. Seçim ölçütü, FP32'ye yakın tespit doğruluğunu korurken daha düşük gecikme ve daha yüksek hesaplama FPS'si sağlamasıdır.

TensorRT FP32 referansına göre:

- Hesaplama FPS'si 84,50'den 93,98'e çıktı: yaklaşık **%11,2 artış**.
- Görüntü başına toplam hesaplama süresi 11,83 ms'den 10,64 ms'ye indi: yaklaşık **%10,1 azalış**. Saf çıkarım süresi 7,84 ms'den 6,53 ms'ye indi: **%16,7 azalış**.
- mAP50-95 kaybı **0,04455 yüzde puan**, mAP50 kaybı **0,21096 yüzde puan** oldu. Genel recall kaybı **0,16717 yüzde puan**. Farklar CSV'deki yuvarlanmamış değerlerden hesaplandı.

Bu portfolyo projesinde ölçülen küçük doğruluk kaybı, ek hız kazancı karşılığında kabul edildi. TensorRT FP32 engine'i doğruluk ve performans referansı olarak korunuyor. FP16 engine'in PyTorch FP32'ye göre toplam hesaplama FPS oranı yaklaşık **2,34 kat**; FP16 hassasiyet seçiminin ek katkısı ise TensorRT FP32'ye göre yukarıdaki %11,2'dir.

İlk seçim genel tespit ölçümüne dayandı; tamamlanan ByteTrack karşılaştırması da FP16 ile devam etmeyi destekledi. TMTV testinde animal etiketi bulunmaz; bu sonuçlar bağımsız hayvan başarısını göstermez. Bu bölümdeki tespit FPS'sine ByteTrack ve veri yükleme dahil değildir; görüntü okuma ve ByteTrack'ı kapsayan güncel takip sonuçları yukarıdaki ayrı bölümde verilmiştir.

Değerlendirmede `quantize=32`, PyTorch'u FP32 çalıştırır; TensorRT engine'lerinin derleme sırasında seçilmiş iç katman hassasiyetlerini değiştirmez. GPU FPS hesabı da yukarıdaki hesaplama süresine dayanır; ByteTrack ve veri yükleme bu ölçümün dışındadır. CSV'deki `precision`, tespit kesinliği metriğidir; FP32/FP16 sayısal hassasiyetinden ayrı bir kavramdır.

Kaynaklar: [Ultralytics val](https://docs.ultralytics.com/modes/val/), [TensorRT 10.13.3 sürüm notları](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.13.3.html), [engine uyumluluğu](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html).

## ONNX sonrasında API gerekir mi?

İlk hedef yerel C++ görüntü işleme uygulamasıdır; HTTP API bu akışın zorunlu bir adımı değildir. ONNX doğrulaması, GPU tespit ve ByteTrack karşılaştırmaları tamamlandı; TensorRT FP16 seçimi takip ölçümüyle de desteklendi. Sırada C++ uygulaması var. Dış istemcilere ağ üzerinden çıkarım sunulması istenirse ayrıca bir API eklenebilir.

## Denetimde açık kalan noktalar

- Eski train_tmtv_transfer.py girişi models/checkpoints/yolo11n_flir/weights/best.pt yolunu bekliyor; mevcut FLIR ağırlığı yolo11n_flir/checkpoints/yolo11n_flir/weights/best.pt altında. Eski transfer deneyi yeniden çalıştırılacaksa yol düzeltilmeli.
- DVC train aşaması baseline modelini üretiyor; evaluate aşaması seçilen ek verili modeli okuyor. Seçilen modelin eğitimi ve takip raporu henüz uçtan uca DVC zincirinde tanımlı değil.
- docs/ROADMAP.md ve docs/DATASETS.md ilk hazırlık durumunu anlatan eski notlar içeriyor. docs/environment.json 6 Aralık 2026 tarihli ilk ortam gözlemidir. Güncel ilerleme için bu README esas alınmalı.

## Sıradaki adımlar

1. C++ ön işleme, çıkarım, son işleme ve takip uygulamasını tamamlayıp FP16 Python referansıyla eşit koşullarda ölçmek.
2. Doğrulanan ONNX, TensorRT ve güncel tespit/takip karşılaştırma raporlarını modelin MLflow kaydıyla ilişkilendirip MinIO'da saklamak.

## Git'e ne gider?

- Kodlar, config'ler, README, requirements, CMake ve DVC metaverileri Git'te tutulur.
- Ham/işlenmiş veri, model ağırlıkları, ONNX/engine, takip videoları ve rapor çıktıları Git dışında kalır.
- Yerel MLflow/MinIO depoları, veritabanları, ortamlar, cache ve arşivler Git dışında kalır.
- Gerçek .env dosyaları dışarıda; .env.example ve DVC .dvc dosyaları sürümlemeye açıktır.

`scripts/` çalışan Python komutlarını içerir. `cpp/` henüz uygulama iskeletidir; çalışan C++ hedefi yoktur.
