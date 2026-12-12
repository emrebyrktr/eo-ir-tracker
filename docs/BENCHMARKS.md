# Ölçümlerin kapsamı

[Ortak test raporu](results/detection.csv) · [CPU](results/cpu.csv) · [GPU](results/gpu.csv) · [Takip](results/tracking_reference.csv) · [Python ve C++](results/native.csv)

## Eğitim ve geçmiş tespit sonuçları

İki soruyu ayırmak için başlangıç ağırlığı ile eğitim verisini ayrı kaydettim. FLIR → TMTV, termal ön eğitimi inceliyor. Extra, doğrudan TMTV eğitimine 537 seçilmiş görüntü eklemenin sonucunu inceliyor. Her iki yaklaşım için COCO ağırlıklarından ince ayar yapılıyor. FLIR'ın tümü ile TMTV'nin ortak eğitimi veya yeni bir hibrit ağ mimarisi bu deneylerde yok.

| Geçmiş TMTV test raporu | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| TMTV-only | %78,93 | %75,44 | %76,18 | %48,07 |
| TMTV Extra | %78,47 | %78,46 | %79,36 | %50,66 |

[İlk raporlardaki](results/historical.json) **Extra koşusunda gözlenen yaklaşık 2,6 yüzde puanlık artış** FLIR ön eğitimine bağlanamaz. O dönemde `rect`, `conf` ve `iou` değerlerinin tamamı rapora yazılmadığı için bu sonuçlar yeni 640×640 karşılaştırmasına karıştırılmadı.

[Transfer eğitiminde](results/transfer_validation.csv) en yüksek **validation** mAP@50–95 değeri 24. epoch'ta gözlendi. 405 karede precision %67,81, recall %71,75, mAP@50 %75,89 ve mAP@50–95 %48,12. Bu rakamlar eğitim sırasındaki validation ölçümüne aittir. Daha sonra üç checkpoint de 802 karelik TMTV testinde aynı ayarlarla değerlendirildi. [Test tablosu](../README.md) bu son ölçümü gösterir.

Extra eğitimi sonunda bildirilen animal validation AP@50 %86,6, AP@50–95 %44,9 ve recall %62,8. Val'de 127 animal kutusu var. TMTV testinde bu sınıfa ait etiket olmadığından bağımsız test AP'si hesaplanamaz.

## Aynı Extra ağırlıklarından farklı çıkarım biçimleri

[ONNX aktarımı](../scripts/export_onnx.py) FP32, opset 17, statik `1×3×640×640` ve harici NMS kullanır. [Engine üretimi](../scripts/export_tensorrt.py) aynı ONNX grafiğini TensorRT 10.13.3.9 ile derler. 1 GiB workspace geçici çalışma alanının üst sınırıdır. Giriş ve çıkış FP32 kalır. FP16 bayrağı uygun katmanlara yarım hassasiyet izni verir. Her katmanın seçtiği hassasiyet ayrıca incelenmedi.

Testte 802 kare, batch=1, `rect=False`, `conf=0.001`, `iou=0.7` kullanıldı. Hesaplama süresi Ultralytics'in ön işlem, çıkarım ve son işlem sürelerinin toplamıdır. Dosya okuma, veri yükleyicideki letterbox, model açma, kalite metrikleri ve ByteTrack hariçtir. FPS, 1.000'in ortalama hesaplama süresine bölünmesiyle bulunur.

| Ortam | Model | mAP@50 | mAP@50–95 | Çıkarım ms | Hesaplama ms | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | PyTorch FP32 | %79,40 | %50,52 | 152,12 | 156,51 | 6,39 |
| CPU | ONNX FP32 | %79,40 | %50,52 | 110,88 | 119,52 | 8,37 |
| GTX 1650 | PyTorch FP32 | %79,40 | %50,52 | 21,36 | 24,88 | 40,19 |
| GTX 1650 | TensorRT FP32 | %79,40 | %50,52 | 7,84 | 11,83 | 84,50 |
| GTX 1650 | TensorRT FP16 | %79,18 | %50,47 | 6,53 | 10,64 | 93,98 |

FP32 engine, TensorRT'nin etkisini hassasiyet değişiminden ayırmak için referanstır. FP16 engine ile FP32 engine'e kıyasla hesaplama FPS'si %11,2 arttı. Çıkarım süresi %16,7, toplam hesaplama süresi %10,1 azaldı. Yuvarlanmamış sonuçlarda mAP@50–95 kaybı 0,04455 yüzde puan, mAP@50 kaybı 0,21096 yüzde puandır. Bu doğruluk ve hız dengesi nedeniyle FP16 seçildi. CPU'da ONNX yaklaşık 1,31 kat hesaplama FPS'si sağladı.

FP32 ve FP16, sayıları 32 veya 16 bit kayan nokta ile ifade eder. Modelle yapılan işlemlerin hassasiyeti kaynak termal görüntünün 8 bit piksel derinliğinden bağımsızdır. INT8, ölçeklerle temsil edilen tam sayılar kullanır. Temsilî görüntülerle kalibrasyon ve yeni doğruluk ölçümü bu çalışmanın kapsamına alınmadı. [NVIDIA hassasiyet kontrolü](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html) ve [nicemleme](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html) belgeleri.

## Python'daki ilk karşılaştırmalı ByteTrack çalışması

[tracking.py](../scripts/tracking.py) her sekansa yeni takip durumuyla başlar. 640×640, batch=1, `rect=False`, `conf=0.1`, `iou=0.7`, `persist=True` ve aynı ByteTrack ayarları kullanıldı. Ölçüm dosya okumasıyla başlar, ön işlem, model, NMS ve takip tamamlandığında biter. Çizim, kayıt ve model yükleme dışarıda kalır. Her sekansın ilk 10 karesi yalnızca hızdan çıkarılır. Python'un bu çalışmadaki MP4 oynatma hızı 10 FPS, kaynak sekansın kare hızı 20 FPS'dir.

| Metrik | PyTorch FP32 | TensorRT FP16 |
| --- | ---: | ---: |
| Yaklaşık genel FPS | 33,02 | 63,63 |
| Yaklaşık ortalama ms | 30,28 | 15,72 |
| HOTA | %61,30 | %61,20 |
| IDF1 | %68,46 | %68,84 |
| IDSW | 98 | 83 |

Yaklaşık 1,93 kat hızlanma PyTorch FP32'den TensorRT FP16'ya geçişin toplam etkisidir. HOTA 0,10 puan düşerken IDF1 0,38 puan arttı ve kimlik değişimleri 15 azaldı. Genel gecikme, [sekans ortalamalarının](results/tracking_reference.csv) ölçülen kare sayılarıyla ağırlıklandırılmasıyla hesaplandı. O çalışmada ham süreler tutulmadığı için birleşik P95 hesaplanmadı.

`outputs/tracking/` kökündeki daha eski Python denemesi farklı ayarlarla HOTA %63,99, IDF1 %72,81 ve IDSW 62 üretmişti. Bu ölçüm karşılaştırmaya alınmadı. Aynı motorun Python ve C++ kıyasında da iki uygulama yeniden çalıştırıldı. Dolayısıyla eski 63,63 FPS yeni C++ ölçümünün paydası olarak kullanılmadı.

## Ölçüm dosyaları

- [manifest.json](results/manifest.json) üç modelin SHA-256 değerlerini, test ayarlarını ve dışa aktarılan dosyaların özetlerini içerir.
- [native.csv](results/native.csv) her tur ve sekansın süre ve takip sonuçlarını, [native.json](results/native.json) ham sürelerden hesaplanan özeti içerir. `frames` yalnızca zamanlanan kare sayısıdır.
- [stages.csv](results/stages.csv) C++ aşamalarının tur ortalamalarını içerir. [Mimari belgesi](ARCHITECTURE.md) sürelerin hangi noktada başladığını ve bittiğini açıklar.
- Ham CSV, MP4 ve ağırlıklar yerel depoda tutulur. Test görüntüleri ve eğitim ağırlıkları Git geçmişine eklenmedi.
