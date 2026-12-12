# EO/IR Tracker

Sabit kamerayla kaydedilen termal videolarda her nesneyi kendi kimliğiyle takip ediyorum. Seçtiğim nesneyi yakından izlemek için **2× dijital kadrajı** onunla birlikte hareket ettiriyorum.

![DaNang_02 takip kayıtlarından çizilen şema. 1, 72 ve 143. karelerde ID 1 ve onu izleyen dijital kadraj.](docs/figures/danang.svg)

*DaNang_02 takip kayıtlarından çizilen gemi izi. Gemi 143 kare boyunca aynı kimlikle izlendi. Son karede kadraj görüntünün kenarına ulaştığı için gemiyi tam ortalayamıyor.*

Tespit skoru kısa süreliğine düştüğünde iz kopmasın diye **ByteTrack** kullandım. Kalman filtresi nesnenin sonraki konumunu tahmin ediyor. ByteTrack ilk turda eşleşmeyen izler için düşük skorlu kutulara da bakıyor.

## FLIR verisi TMTV’de işe yaradı mı?

TMTV’de 1.485 eğitim karesi vardı. Ek termal verinin etkisini görmek için üç eğitimi de aynı YOLO11n ağırlıklarından (COCO) başlattım. Model üç kanal beklediği için gri görüntüyü her kanala kopyaladım.

| Deney | Eğitim verisi ve sırası |
| --- | --- |
| TMTV-only | Yalnızca TMTV |
| FLIR → TMTV | Önce FLIR ADAS’ın termal görüntüleriyle eğitim, ardından TMTV’de ince ayar |
| TMTV Extra | TMTV eğitim kümesi + FLIR_IR_Expansion’dan seçilen 537 görüntü |

Ardışık kareler farklı kümelere düşmesin diye [veriyi sekans bazında ayırdım](docs/DATASETS.md). Üç modeli de aynı 802 karede test ettim.

![TMTV testinde mAP@50–95 sonuçları. TMTV-only %47,92, FLIR → TMTV %51,58 ve TMTV Extra %50,52.](docs/figures/detection.svg)

**FLIR → TMTV, %51,58 mAP@50–95 ile ilk sırada.** Yalnızca TMTV ile eğittiğim modele göre artış 3,66 yüzde puan. Extra’da ise 2,60 yüzde puanlık bir artış gördüm. Eğitim ortamı ve batch boyutu da değiştiği için farkı tek başına FLIR’a bağlayamıyorum.

FLIR → TMTV’de insan sınıfının AP’si 10,64 puan artarken bisiklet sınıfında 2,37 puan düştü. Testte hayvan etiketi olmadığı için bu sınıfı değerlendiremedim.

## GTX 1650’de takibi nasıl hızlandırdım?

Python ve C++ karşılaştırmasında modeli sabit tutmak için önceden dışa aktardığım **TMTV Extra** modelini kullandım. İki TensorRT motorunu da aynı ONNX dosyasından ürettim.

| Extra · 640×640 · batch 1 | mAP@50–95 | Çıkarım | Hesaplama hızı |
| --- | ---: | ---: | ---: |
| PyTorch FP32 | %50,52 | 21,36 ms | 40,19 FPS |
| TensorRT FP32 | %50,52 | 7,84 ms | 84,50 FPS |
| TensorRT FP16 | %50,47 | **6,53 ms** | **93,98 FPS** |

**FP16’yı seçtim** çünkü TensorRT FP32’ye göre hesaplama hızı %11,2 artarken mAP kaybı yaklaşık 0,045 yüzde puandı. Buradaki FPS yalnızca ön işlem, çıkarım ve son işlemi kapsıyor.

![Aynı Extra FP16 motoruyla Python 44,02 FPS, C++ 74,02 FPS. İkisinde de HOTA %61,20, IDF1 %68,84 ve 83 kimlik değişimi.](docs/figures/tracking.svg)

Dosya okuma ve ByteTrack dahil, **C++ sürümü Python’ın 1,68 katı hızda** çalıştı. Çizim ve kayıt sürelerini ölçüme katmadım. Beş sekansı dört tur işledim. Her turda 4.830 kaydın tamamında kare, kimlik ve sınıf eşleşti. Gerçek etiketlere göre iki uygulamada da 83 kimlik değişimi oldu.

İlk [C++ sürümünü](cpp) yapay zekâ desteğiyle hazırladım ve çıktıları Python sürümüyle karşılaştırdım.

<details>
<summary>Ölçüm koşulları ve deney kayıtları</summary>

Tespit testinde PyTorch FP32, 640×640 giriş ve batch 1 kullandım. Takipte her sekansın ilk 10 karesini yalnızca hız hesabından çıkardım. Takip kalitesini 802 karenin tamamında ölçtüm.

- [Ortak test](docs/results/detection.csv) · [Ayarlar ve model kimlikleri](docs/results/manifest.json) · [GPU ölçümleri](docs/results/gpu.csv)
- [Takip süreleri](docs/results/native.json) · [Sekans sonuçları](docs/results/native.csv) · [Ölçüm yöntemi](docs/ARCHITECTURE.md) · [Önceki deneyler](docs/BENCHMARKS.md)
- [Yerel MLflow](docs/SETUP.md) kayıtları · [Extra](http://127.0.0.1:5000/#/experiments/1/runs/26ac0bdc4e944674a0d140e487a5c2c1) · [Ortak test ve C++](http://127.0.0.1:5000/#/experiments/1/runs/711b971f4a7b4844bde017eb84c32874)

</details>

## Demo

[Windows kurulumundan](docs/SETUP.md) sonra proje kökünde `.\scripts\demo.ps1` çalıştırın. Tam görüntü ve yakın plan `outputs/demo/DaNang_02.mp4` içinde yan yana görünür. Veri ve model dosyaları repoya dahil değil.

Videoyu işlerken FPS ve gecikmeyi izlemek için [yerel servisi ve Grafana’yı](docs/SERVICE.md) kullanabilirsiniz.

[Hata analizi](docs/ERROR_ANALYSIS.md) · [Otomatik testler](.github/workflows/ci.yml)
