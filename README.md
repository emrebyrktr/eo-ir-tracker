# EO/IR Tracker

Sabit kamerayla kaydedilen termal videolarda çoklu nesne tespiti ve takibi. Uygulama, seçilen nesneyi **2× dijital kadrajla** yakın planda gösterir.

![DaNang_02 sekansında geminin konumu ve 2× dijital kadrajın hareketi](docs/figures/danang.svg)

`DaNang_02` sekansında seçilen gemi **143 kare boyunca aynı kimlikle** izlendi. Takip kutuları ile gerçek etiketler arasındaki ortalama IoU **%95,57** oldu.

## Tespit sonuçları

Ek termal verinin etkisini incelemek için üç eğitime de aynı YOLO11n ağırlıklarıyla (COCO) başlandı. [Veri sekans bazında ayrıldı](docs/DATASETS.md) ve modeller aynı 802 karede test edildi.

| Deney | Eğitim |
| --- | --- |
| TMTV-only | 1.485 TMTV karesi |
| FLIR → TMTV | FLIR ADAS termal görüntüleriyle ön eğitim, ardından TMTV’de ince ayar |
| TMTV Extra | TMTV eğitim kümesi ve FLIR_IR_Expansion’dan seçilen 537 ek görüntü |

![TMTV testinde mAP@50–95 sonuçları. TMTV-only %47,92, FLIR → TMTV %51,58, TMTV Extra %50,52.](docs/figures/detection.svg)

**FLIR → TMTV, %51,58 ile en yüksek mAP@50–95 değerini verdi.** Yalnızca TMTV ile eğitilen modele göre insan sınıfında AP 10,64 puan arttı, bisiklette 2,37 puan düştü. Eğitim koşulları farklı olduğundan kazanımın tamamı FLIR’a bağlanamaz. Testte hayvan etiketi yok.

## Takip performansı

Tespit skoru düştüğünde kimliği korumak için ByteTrack, düşük skorlu kutuları da Kalman filtresinin tahmin ettiği konumlarla eşleştirir.

GTX 1650’de **TMTV Extra** modelinin aynı ONNX dosyasından iki TensorRT motoru üretildi. FP16, FP32’ye göre [hesaplama hızını](docs/results/gpu.csv) %11,2 artırırken mAP@50–95 kaybı yaklaşık 0,045 yüzde puanda kaldı. Bu nedenle takipte FP16 kullanıldı.

![Aynı Extra FP16 motoruyla Python 44,02 FPS, C++ 74,02 FPS. Her iki uygulamada HOTA %61,20, IDF1 %68,84 ve 83 kimlik değişimi.](docs/figures/tracking.svg)

Aynı FP16 motoruyla C++ uygulaması **Python’ın 1,68 katı hızda** çalıştı. Dört turun her birinde 4.830 kaydın tamamında kare, kimlik ve sınıf eşleşti. [Süre ölçümüne](docs/ARCHITECTURE.md) dosya okuma ve ByteTrack dahil, çizim ve kayıt hariçtir.

İlk [C++ sürümü](cpp) yapay zekâ desteğiyle geliştirildi.

## Çalıştırma

[Windows kurulumundan](docs/SETUP.md) sonra proje kökünde `.\scripts\demo.ps1` çalıştırın. Çıktı `outputs/demo/DaNang_02.mp4` dosyasına kaydedilir. Veri ve model dosyaları repoya dahil değildir.

[Deney sonuçları](docs/results) · [Hata analizi](docs/ERROR_ANALYSIS.md) · [Yerel servis ve izleme](docs/SERVICE.md)
