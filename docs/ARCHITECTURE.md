# C++ uygulaması ve ölçüm yöntemi

[Kurulum](SETUP.md) · [Kaynak kod](../cpp) · [Sonuçlar](results/native.csv)

```mermaid
flowchart LR
  input[TMTV / dosya] --> read[OpenCV]
  read --> pre[Letterbox ve RGB]
  pre --> engine[TensorRT FP16]
  engine --> nms[Kutu çözme ve NMS]
  nms --> tracker[ByteTrack]
  tracker --> tracks[Kimlikli CSV]
  tracker --> view[İsteğe bağlı kırpma ve MP4]
```

## Bir karenin yolculuğu

1. [track.cpp](../cpp/apps/track.cpp) sekansın `images/` dizinini sayısal kare numarasına göre okur. Adında ön ek bulunan kareler de desteklenir. Kaynak FPS bilgisi `seqinfo.ini` veya video dosyasından gelir. Dosya modunda bir kare bitmeden diğeri okunmaz. Canlı kamera ve motor kontrolü yoktur.
2. [yolo.cpp](../cpp/src/yolo.cpp) görüntüyü en boy oranını koruyarak 640×640'a tamamlar. TMTV için üstte ve altta 80'er piksel, dolgu değeri 114. OpenCV BGR verisi RGB düzlemlerine ayrılır. FP32 çarpanı `1.f / 255.f` seçildi. Yerel PyTorch CUDA `div_(255)` çıktısıyla 256 olası gri değerinin tamamında aynı yuvarlama gözlendi. [Ön işlem tanımı](../configs/preprocessing/thermal_3ch.json).
3. [detector.cpp](../cpp/src/detector.cpp) ham engine'i bir kez açar. Giriş `images [1,3,640,640]`, çıkış `output0 [1,9,8400]`. İki tensör de doğrusal FP32. Sayfa kilitli host bellek, cihaz tamponları, yürütme bağlamı ve CUDA stream tekrar kullanılır. `enqueueV3` çağrısından sonra çıktı ana belleğe alınır ve stream beklenir.
4. Her adayda dört merkez/boyut koordinatı ve beş sınıf skoru vardır. En iyi skor 0,1'i geçmelidir. Aynı sınıf içinde IoU > 0,7 olan düşük skorlu kutular elenir. En fazla 300 kutu tutulur. Dolgu çıkarılır, ölçek tersine çevrilir ve kutular görüntü sınırlarına kırpılır.
5. [bytetrack.cpp](../cpp/src/bytetrack.cpp) kimlikleri günceller. Her sekans ayrı süreçte ve boş takip durumuyla başlar. CSV biçimi `frame,id,x,y,w,h,score,class`. Koordinatlar piksel, başlangıç sol üst köşedir.

## Takip mantığı

[ByteTrack](https://arxiv.org/abs/2110.06864) için Python referansı Ultralytics 8.4.228'in `bytetrack.yaml` ayarlarıdır. C++ tarafında eşleştirme ve durum geçişleri ayrı uygulanır.

- Kalman durumu merkez x/y, en boy oranı, yükseklik ve bunların hızlarından oluşur. Köşegen gürültü ve bağımsız hareket modeli dört adet 2×2 filtreye izin verir. Kayıp izde yükseklik hızı sıfırlanır.
- İlk geçişte aktif ve kayıp izler skoru en az 0,25 olan kutularla eşleştirilir. Maliyet `1 − IoU × skor`, üst sınır 0,8. Dikdörtgen Macar algoritmasında eşleşmeden kalmayı sağlayan ek sütunlar bulunur.
- Eşleşmeyen aktif izler için 0,1 ile 0,25 arasındaki kutulara ikinci şans verilir. Maliyet `1 − IoU`, üst sınır 0,5. Yeni izler yalnızca yüksek güvenli kutulardan başlar. İlk kare dışındaki yeni izler ikinci gözlemle doğrulanır. Doğrulamada maliyet sınırı 0,7.
- Kayıp iz 30 kare tutulur. Aktif ve kayıp iki izin IoU'su 0,85'i geçerse kısa geçmiş elenir. Algoritma kimlik eşleştirmesinde sınıf kilidi uygulamaz. NMS ve TrackEval'de sınıf uyumu aranır. Bu üç karar birbirinden bağımsızdır.

## Sanal kadraj

[crop.cpp](../cpp/src/crop.cpp) seçilen ID için 2× dijital kırpma yapar. Her karede merkez farkının dörtte biri kadar, en çok 12 piksel ilerler. İz bulunmadığında 10 kare bekler, sonra merkeze döner. Görüntünün kenarında nesne kadraj ortasına getirilemeyebilir. Kadraj, modelin gördüğü görüntüyü değiştirmez.

`outputs/demo/DaNang_02_crop.csv` görünürlük ile nesne merkezinin kadraj merkezinden yatay ve düşey farkını orijinal piksel biriminde tutar. Kayıp karelerde hata alanları boştur.

![DaNang 02, ID 1 için kadraj merkezinden sapma](results/crop.svg)

## Ölçümler

[compare_native.py](../scripts/compare_native.py) aynı Extra FP16 engine'i ile Python ve C++ uygulamalarını sırayla çalıştırır. Tek sayılı turlarda Python, çift sayılılarda C++ başlar. İki girişte de kaynak dosyaları, eşikler, batch=1, sabit 640×640 ve beş sekans aynıdır. Python'da OpenCV 5.1, C++ tarafında 4.12 kullanıldı. Karşılaştırma iki uygulamanın toplam maliyetini gösterir. Sadece programlama dilinin etkisini ayırmaz.

Saat, kare okumasından hemen önce başlar ve takipten sonra durur. Model yükleme, çıktı çizimi, CSV/MP4 yazma, bellek sorgusu ve kalite hesabı dışarıda kalır. İlk 10 kare her sekansın hızından çıkarılır. Kalite için 802 kare de korunur. Her koşudaki 752 süre kaydının dördü birleştirildi. Ortalamalar ve P95 ham sürelerden, FPS ise `1000 / ortalama_ms` ile hesaplandı. Tekrarlar yeni test sahneleri sağlamaz.

| C++ aşaması | Ortalama ms/kare |
| --- | ---: |
| Dosya okuma ve çözme | 5,35 |
| Girdiyi hazırlama | 1,80 |
| Veri aktarımı, TensorRT ve senkronizasyon | 6,21 |
| Kutu çözme ve NMS | 0,11 |
| ByteTrack | 0,03 |
| Toplam duvar saati | **13,51** |

CUDA olaylarıyla ölçülen yaklaşık 0,92 ms yükleme, 5,07 ms GPU yürütme ve 0,11 ms geri kopyalama, 6,21 ms'lik sürenin içindedir. İkinci kez toplanmaz. [Tur bazında süreler](results/stages.csv).

Isınma sonrası her kare sonunda CUDA'nın bildirdiği toplam ve boş bellek farkı örneklendi. En yüksek gözlem Python için 876,94 MiB, C++ için 840,94 MiB. Başka uygulamaların kullanımı da dahildir. Bu değerler tek başına modelin VRAM gereksinimini veya anlık tepeyi vermez.

[tracking_metrics.py](../scripts/tracking_metrics.py) kaynak kimlikleri sekans içinde yeniden indeksler. Sınıf uyuşmuyorsa kutuların benzerliği sıfırlanır. HOTA için 0,05–0,95 aralığı, IDF1 ve IDSW için 0,5 IoU kullanılır. Genel satır TrackEval `combine_sequences` ile elde edilir. Aynı ölçümün dört tekrarı için IDSW değerleri toplanmaz.

C++ testleri [test.cpp](../cpp/tests/test.cpp) içindedir. Kutu dönüşümü, renk kanalları, sınıf bazlı NMS, düşük skor, geçici kayıp, ömür sonu, kutu sırası ve sanal kadrajı kapsar. Motorun yüklenmesi ve Python ile uyuşması ayrıca gerçek veride sınandı.
