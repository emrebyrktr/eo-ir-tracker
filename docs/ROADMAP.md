# Geliştirme adımları

## 0. Proje başlangıcı

- [x] Ayrı proje klasörü ve modül dizinleri.
- [x] Tespit ve takip kimlikleri içeren başlangıç veri kaynağının seçimi.
- [x] Üç kanallı termal ön işleme taslağı ve sınıf eşlemesi.
- [x] Kullanıcı tarafından çıkarılan verinin gerçek klasör ve etiket yapısının doğrulanması.
- [ ] Veri kullanım belgelerinin ayrıca kaydı; arşivde eşlik eden lisans dosyası bulunmuyor.
- [ ] CUDA/PyTorch/Ultralytics/ONNX/TensorRT/C++ derleyici sürümlerinin seçilip sabitlenmesi.

## 1. Veri hazırlama

- [x] Kare/etiket numarası, kimlik, sınıf, kutu ve metadata FPS denetimi.
- [ ] Tüm görüntülerin decode/dtype denetimi ve görsel kutu incelemesi.
- [ ] Resmî testi koruyan sekans bazlı train/val ayrımının kullanıcı koduyla yapılması.
- [ ] YOLO ve takip değerlendirme formatlarına dönüşüm.
- [ ] Etiketlerin görsel denetimi ve veri istatistikleri.
- [ ] Küçük bir smoke-run veri alt kümesi; test grubundan alınmayacak.

## 2. Python referansı

- [ ] YOLO11n ile termal fine-tuning ve doğrulama.
- [ ] ByteTrack referansı, sınıf eşleştirme politikası ve hata analizi.
- [ ] Örtülme, küçük nesne ve kimlik değişimi örnekleri.

## 3. Model dönüşümü

- [ ] ONNX export ve çıktı doğrulama.
- [ ] GTX 1650 üzerinde FP32 TensorRT engine.
- [ ] FP16 engine, doğruluk ve bellek/gecikme karşılaştırması.

## 4. C++ uygulaması

- [ ] Ön/son işleme, TensorRT çıkarım ve koordinat geri dönüşümü.
- [ ] Kalman filtresi, eşleştirme ve ByteTrack yaşam döngüsü.
- [ ] Sınırlı kuyruklar, dosya/sekans girişi, log ve sonuç kaydı.
- [ ] Sanal kamera takibi ve merkezleme hatası grafiği.

## 5. Portföy çıktısı

- [ ] Ayrı test grubunda tespit ve takip raporu.
- [ ] Uçtan uca gecikme, işleme FPS, VRAM ve darboğaz analizi.
- [ ] Tek komutla tekrar üretilebilir demo ve kurulum belgeleri.
- [ ] Kısa demo videosu ve mimari kararların açıklaması.

Sonraki deneyler: tek kanal model, kontrollü kontrast iyileştirme, farklı termal veri seti ve görünür ışık modu. RGB-termal füzyon zaman/uzay eşlemesi doğrulanmış veriyle ayrı bir sürümde ele alınacak.
