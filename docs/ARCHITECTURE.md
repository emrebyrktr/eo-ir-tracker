# Yazılım mimarisi

Bu belge hedef mimariyi tanımlar; modüller henüz uygulanmadı.

## Veri ve model hattı

```text
Orijinal termal sekans + kutu/kimlik etiketleri
  → veri denetimi + sekans bazlı split manifesti
  → YOLO tespit etiketleri + ayrı takip referansı
  → üç eş kanallı termal girdiler
  → YOLO11n fine-tuning (Python)
  → ONNX doğrulama
  → TensorRT engine oluşturma ve doğrulama
```

## C++ çalışma hattı

```text
FrameSource → Preprocessor → Detector → Postprocessor → Tracker
                                                     → EventRecorder
                                                     → VirtualCamera → Renderer
```

`core`: kare/zaman damgası, tespit, kutu ve takip veri tipleri.

`preprocessing`: termal veri dönüşümü, kanal çoğaltma, letterbox, NCHW ve normalizasyon. Ölçek ve padding bilgisi orijinal koordinatlara dönüş için saklanır.

`inference`: TensorRT engine yaşam döngüsü, CUDA belleği ve çıkarım. Model giriş/çıkış biçimi export sırasında doğrulanır.

`tracking`: Kalman tahmini/güncellemesi, IoU tabanlı maliyet, iki aşamalı ByteTrack eşleştirmesi, sınıf uyumu ve aktif/kayıp/silinmiş takip durumları. Takip için gerekli düşük güvenli kutular dedektör çıkışında erken atılmaz.

`camera`: seçilen takip numarasını izleyen sanal kırpma penceresi, merkezleme hatası, hız sınırı ve kayıp nesne davranışı. İlk sürüm gerçek motor kontrolü içermez.

`io`: sekans/video girişi, sonuç yazma ve zaman damgaları. Sınırlı kuyruk kullanılır; canlı akışta kare atlama politikası kayıt altına alınır.

## Doğrulama

- Aynı girdi üzerinde Python, ONNX ve TensorRT çıktılarının tutarlılığı.
- Tespit için mAP; takip için IDF1/HOTA ve kimlik değişimleri.
- Ön işleme, veri aktarımı, çıkarım, takip ve toplam süre ayrı ölçülür.
- GPU ölçümlerinde asenkron çalışma dikkate alınır; ısınma ve ölçüm koşulları kaydedilir.
- Kaynak FPS, işleme hızı ve uçtan uca gecikme ayrı raporlanır.
- FP32 referansı ve FP16, aynı test sekanslarında karşılaştırılır.

TensorRT engine dosyaları hedef GPU, platform ve TensorRT sürümü bilgisiyle saklanır. İleride Jetson'a geçildiğinde ONNX kaynak modelinden hedef ortam için yeniden engine üretilir.
