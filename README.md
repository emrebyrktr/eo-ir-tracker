# EO/IR Tracker

Sabit bir termal kameradan kaydedilmiş sekanslarda nesneleri tespit edip kareler boyunca aynı kimlikle izleyen bir görüntü işleme projesi. YOLO11n ile tespit, ByteTrack ve Kalman filtresiyle çoklu nesne takibi yapılıyor. Uygulama, seçilen nesneyi hareketli bir dijital kadrajda da gösterebiliyor.

İki soruyla başladım. **FLIR ADAS üzerinde ara eğitim, TMTV'deki tespite nasıl yansıyor?** Bir de aynı modeli TensorRT ile C++'a taşıdığımda takip kimliklerini koruyarak ne kadar hız kazanabiliyorum?

| TMTV testi · GTX 1650 4 GB | Ölçülen sonuç |
| --- | --- |
| En yüksek tespit mAP@50–95 | **%51,58** · FLIR → TMTV, 802 kare |
| C++ takip hızı | **74,02 FPS** · Extra FP16, okuma ve takip dahil |
| Aynı engine ile Python | **44,02 FPS** · dört turda C++ yaklaşık **1,68×** hızlı |
| Python ve C++ takip uyumu | **4.830 / 4.830** kare–ID kaydı eşleşti, sınıf farkı yok |

Tespit karşılaştırmasında öne çıkan model ile uygulamada çalışan model farklı. C++ doğrulamasında daha önce dışa aktarılmış **TMTV Extra** engine'ini korudum. Böylece dil ve çalışma ortamı değişirken model sabit kaldı. Transfer modelinin TensorRT hızı veya takip kalitesi bu sonuçlardan çıkarılamaz.

[Hata analizi ve deney planı](docs/ERROR_ANALYSIS.md) · [Kurulum](docs/SETUP.md) · [Veri ve etiketler](docs/DATASETS.md) · [C++ mimarisi](docs/ARCHITECTURE.md) · [Ölçüm ayrıntıları](docs/BENCHMARKS.md) · [Sonuç dosyaları](docs/results)

## FastAPI ve canlı izleme

[Servis kılavuzu](docs/SERVICE.md) · [GitHub Actions](.github/workflows/ci.yml) · [API](http://127.0.0.1:8000/docs) · [Grafana](http://127.0.0.1:3000/d/eo-ir-tracker/eo-ir-tracker)

Hazır Windows kurulumunda FastAPI, C++ uygulamasını tek GPU görevi olarak yönetir. Docker Compose ile Prometheus ve Grafana yerelde çalışır. Her görevin CSV ve isteğe bağlı MP4 dosyaları ayrı kaydedilir.

```powershell
docker compose up -d prometheus grafana
.\.venv\Scripts\python.exe -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

## Demo

Hazır yerel Windows kurulumunda proje kökünden çalıştırın. Yeni bir klonda önce [kurulum adımlarını](docs/SETUP.md) izleyin. Veri, model ağırlıkları ve derlenmiş engine GitHub'da dağıtılmıyor.

```powershell
.\scripts\demo.ps1
```

Betik Release derlemesini ve testleri çalıştırır. Ardından `DaNang_02` sekansında ID 1'i izler. `outputs/demo/DaNang_02.mp4` dosyasında solda tam görüntü, sağda 2× dijital kadraj bulunur. 143 karelik çıktı kaynak hızında, 20 FPS oynar. Kadraj değişimi yalnızca gösterimi etkiler. Fiziksel kamera kontrolü yapılmaz.

![DaNang_02 sekansında ID 1 için yatay ve dikey merkezleme hatası](docs/results/crop.svg)

[Grafiğin nasıl hesaplandığını incele](docs/ARCHITECTURE.md#sanal-kadraj). Görüntünün kenarındayken kutuyu tam ortalamak mümkün olmayabilir.

## Eğitim deneyleri

| Deney | Başlangıç | Eğitim verisi | Kayıtlı batch |
| --- | --- | --- | ---: |
| TMTV-only | COCO YOLO11n | 1.485 TMTV train karesi | 1 |
| FLIR → TMTV | COCO → FLIR ADAS termal `best.pt` | FLIR ara eğitiminden sonra TMTV train üzerinde fine-tuning | 16 / 16 |
| TMTV Extra | COCO YOLO11n | TMTV eğitim kümesi + FLIR_IR_Expansion'dan seçilen 537 görüntü | 1 |

Extra'nın 2.022 görüntüsünün 520'si köpek alt kümesinden, 17'si yol görüntülerinden geldi. Bu 537 kare yalnızca train'e eklendi. Tam FLIR ADAS ve TMTV ortak eğitimi yapılmadı. Extra, COCO ağırlıklarından başladı. Geçmişte FLIR klasöründe duran başlangıç dosyası ile `models/pretrained/yolo11n.pt` dosyasının SHA-256 değerleri aynı. Güncel betik doğrudan ortak dosyayı açıyor.

TMTV gri kareleri `R=G=B=I` biçiminde çoğaltıldı. Bu işlem üç kanallı model girişini sağlar, yeni renk veya sıcaklık bilgisi eklemez. Aynı sekansın karelerini farklı gruplara dağıtmadan **1.485 train, 405 val ve 802 test** ayrımı yapıldı. [Sınıf eşlemeleri ve veri denetimi](docs/DATASETS.md).

## TMTV testinde TMTV-only, FLIR → TMTV ve Extra

Üç kayıtlı `best.pt` aynı [değerlendirme betiğiyle](scripts/evaluation.py) 802 görüntü ve 5.025 kutu üzerinde ölçüldü. Ortak ayarlar PyTorch FP32, 640×640, batch=1, `rect=False`, `conf=0.001`, NMS `iou=0.7`. mAP@50, IoU 0,50'deki ortalama AP'dir. mAP@50–95, 0,50 ile 0,95 arasında 0,05 adımla on eşiğin ortalamasını alır.

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| TMTV-only | %77,91 | %75,60 | %76,79 | %47,92 |
| FLIR → TMTV | **%78,67** | **%81,04** | **%80,39** | **%51,58** |
| TMTV Extra | %77,79 | %77,78 | %79,40 | %50,52 |

| Sınıf · AP@50–95 | TMTV-only | FLIR → TMTV | TMTV Extra |
| --- | ---: | ---: | ---: |
| person | %20,69 | **%31,34** | %29,78 |
| bicycle | **%23,18** | %20,81 | %20,74 |
| car | %70,48 | **%71,96** | %68,71 |
| ship | %77,31 | %82,21 | **%82,84** |
| animal | Etiket yok | Etiket yok | Etiket yok |

[Ham sınıf metrikleri](docs/results/detection.csv) · [Test ayarları ve SHA-256](docs/results/manifest.json)

FLIR → TMTV koşusunda baseline'a göre **3,66 yüzde puan** daha yüksek mAP@50–95 gözlendi. En büyük artış person sınıfındaydı. Bicycle AP@50–95 her iki yeni koşuda da düştü. Batch ve eğitim ortamları farklıydı. Tekrar eğitimleriyle değişkenler ayrıştırılmadığı için tüm farkı FLIR ön eğitimine bağlamak mümkün değil.

Extra koşusunda aynı protokolde **yaklaşık 2,6 yüzde puanlık artış** gözlendi. [Önceki baseline ve Extra raporlarındaki](docs/BENCHMARKS.md) %48,07 ve %50,66 değerleri farklı bir ölçüme ait. Transferin %48,12 mAP@50–95 değeri ise validation sonucuydu. Bu sayılar yukarıdaki ortak test tablosuna karıştırılmadı.

Testte **animal etiketi yok**. Etiket bulunmaması hiçbir karede hayvan olmadığı anlamına gelmez. Bu sınıf genel test mAP'ine girmez. Animal için kaydedilen validation bilgisi [ayrı](docs/BENCHMARKS.md) tutuluyor.

## TensorRT seçimi

Aşağıdaki üç sürüm aynı **Extra** checkpointinden geliyor. İki engine de aynı statik FP32 ONNX dosyasından üretildi. GPU, test kümesi, giriş boyutu, batch ve NMS ayarları eşit. Bu tabloda FPS yalnızca Ultralytics'in ölçtüğü ön işlem, çıkarım ve son işlem toplamına dayanır. Dosya okuma ve ByteTrack hariçtir.

| GTX 1650 | mAP@50–95 | Çıkarım ms | Hesaplama ms | FPS |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP32 | %50,52 | 21,36 | 24,88 | 40,19 |
| TensorRT FP32 | %50,52 | 7,84 | 11,83 | 84,50 |
| TensorRT FP16 | %50,47 | 6,53 | 10,64 | **93,98** |

[GPU raporunda](docs/results/gpu.csv) FP16 motoru FP32 motoruna göre %11,2 daha yüksek hesaplama FPS'si sağladı. mAP@50–95 kaybı yaklaşık 0,045 yüzde puandı. Bu nedenle uygulamada FP16 seçildi. Giriş ve çıkış tensörleri FP32 kaldı. [CPU, ONNX ve geçmiş takip karşılaştırmaları](docs/BENCHMARKS.md).

## Aynı Extra FP16 engine ile Python ve C++

| Ölçüt | Python | C++17 |
| --- | ---: | ---: |
| İşleme FPS | 44,02 | **74,02** |
| Ortalama ms/kare | 22,72 | **13,51** |
| P95 ms/kare | 34,98 | **20,07** |
| HOTA | %61,20 | %61,20 |
| IDF1 | %68,84 | %68,84 |
| ID değişimi (IDSW) | 83 | 83 |

Beş sekans dört kez işlendi. Her turda uygulamaların çalışma sırası değiştirildi. Sekans başına ilk 10 kare yalnızca hızdan çıkarıldı. Uygulama başına 3.008 ölçüm üzerinden FPS ve P95 hesaplandı. Her turda takip kalitesi 802 karenin tamamıyla ölçüldü. Süre görüntü okuma, ön işlem, çıkarım, NMS ve ByteTrack'ı kapsar. Model açma, çizim ve kayıt hariçtir.

Her turda sekans, kare ve kimlik üzerinden eşlenen 4.830 kaydın tamamında sınıflar aynı çıktı. Kutu bileşenlerindeki en büyük mutlak fark 0,000062 pikselin altındaydı. Bu uyuşma Python referansına göredir. İki uygulamanın da gerçek etiketlere göre hataları vardır. Örneğin HoaLac_S04_01 sekansında HOTA %25,43'e düşüyor.

[Tur ve sekans sonuçları](docs/results/native.csv) · [Toplu sonuçlar](docs/results/native.json) · [Aşama süreleri](docs/results/stages.csv) · [Karşılaştırma betiği](scripts/compare_native.py)

## Projedeki çalışma ve kayıtlar

Veri ayrımı, termal ön işleme, eğitim deneyleri, ortak test, model dönüşümü ve takip ölçümleri bu proje kapsamında bir araya getirildi. Python referansında Ultralytics ve TrackEval kullanıldı. **İlk C++ sürümü yapay zekâ desteğiyle geliştirildi.** C++ tarafındaki TensorRT çağrıları, kutu çözme, Kalman filtresi, iki aşamalı eşleştirme ve dijital kadraj [kaynak kodda](cpp) görülebilir. Windows x64 Release derlemesi, [CTest](cpp/tests/test.cpp), gerçek engine ile sekans çalıştırma ve Python ile karşılaştırma ayrı ayrı doğrulandı.

- [DVC](dvc.yaml) ham ve işlenmiş veriyi yerel depoda izler. Eğitim ve dışa aktarma bağımlılıkları tanımlandı. Yeni zincirin planı kontrol edildi, geçmiş eğitimler yeniden başlatılmadı.
- Yerel MLflow'da [Extra kaydı](http://127.0.0.1:5000/#/experiments/1/runs/26ac0bdc4e944674a0d140e487a5c2c1) 142 metrik, seçili ağırlıklar ve dışa aktarımları içerir. [Ortak test ve C++ kaydı](http://127.0.0.1:5000/#/experiments/1/runs/711b971f4a7b4844bde017eb84c32874) 81 metrik içerir. Bu bağlantılar yalnızca ilgili yerel sunucuda çalışır. Dosyalar MinIO'dadır.
- [Kurulum ve komutlar](docs/SETUP.md) · [Doğrulanan ortam](docs/environment.json) · [Kapsam ve sınırlar](docs/ROADMAP.md)
