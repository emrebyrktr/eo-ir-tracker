# Veri seti kararı

Kontrol tarihi: 6 Aralık 2026.

Güncel durum: veri kullanıcı tarafından `data/raw/tmtv/` içine çıkarıldı. Otomatik split çıktıları kaldırıldı. Kaynak train/test yapısı korunuyor; val ayrımını kullanıcı kodla yapacak.

## Ana veri: TMTV Thermal-MOT

- [Yazarların deposu](https://github.com/aquarter147/TMTV_Thermal_MOT)
- [Resmî depodan bağlantı verilen arşiv](https://drive.google.com/file/d/1Sv4acnazzl1vVELslddoosEMe2_4y841/view?usp=sharing)
- [Yayın](https://doi.org/10.1515/comp-2025-0055)

Depoya göre veri, 640×480 çözünürlükte 18 termal sekans ve 2.692 kare içerir. Resmî bölümleme 13 eğitim ve 5 test sekansıdır. Beş sınıf vardır. Her sekansın `images/`, `gt.txt` ve `seqinfo.ini` bileşenleri bulunur. Etiket satırı `frame_id, track_id, x, y, w, h, class` biçimindedir.

Seçim nedeni: aynı kaynaktaki kutular tespit eğitiminde, kareler boyunca korunan kimlikler takip değerlendirmesinde kullanılabilir. Küçük başlangıç veri boyutu, dönüşüm ve C++ uygulamasını geliştirme sırasında hızlı iterasyon sağlar. Bu veriyle elde edilen sonuçlar farklı sensör veya sahalara genellenmiş başarı olarak yorumlanmayacak.

## Sınıf eşlemesi

| Kaynak kimlik | Proje kimliği | Sınıf |
|---|---|---|
| 1 | 0 | person |
| 2 | 1 | bicycle (kaynak adı: bike) |
| 4 | 2 | car |
| 5 | 3 | ship |
| 6 | 4 | animal |

Kaynak kimlikler ardışık olmadığı için dönüştürücü bu eşlemeyi açıkça uygulamalı. `track_id` kaybolmamalı; YOLO tespit etiketleri yanında ayrı MOT değerlendirme dosyaları üretilmeli. Yedi sütunlu kaynak dosya standart MOTChallenge dosyası gibi doğrudan okunmamalı.

## İndirme ve hazırlama

1. Arşivi resmî bağlantıdan `data/downloads/TMTV_ThermalMOT_Dataset.zip` konumuna indir.
2. Orijinal `train/` ve `test/` dizinlerini `data/raw/tmtv/` altında koru. Gerçek sekans yapısı doğrulandı.
3. Yapısal kontrolde 2.692 kare ve 15.223 etiket satırı doğrulandı. Arşiv SHA-256 değeri bilinmiyor. Sekans başına ilk görüntü uint8 ve tek kanal olarak örneklendi; tüm karelerin decode denetimi dönüşüm aşamasında yapılacak.
4. Arşivdeki resmî 13 train ve 5 test sekansı doğrulandı. Train içinden seçilen sekansları val grubuna ayıran kodu kullanıcı yazıp çalıştıracak.
5. Resmî eğitim grubundan sekans bazında doğrulama ayır. Ardışık kareleri rastgele train/val/test gruplarına dağıtma. Test verisini eşik, model veya hiperparametre seçmekte kullanma.
6. `seqinfo.ini` üzerinden gerçek FPS ve kare numaralarını oku. Kaynak videonun FPS değeri ile uygulamanın işleme FPS değerini ayrı tut.
7. Kutu koordinatlarının başlangıç kuralını, sınır taşmalarını ve kimlik tutarlılığını doğrula. Dönüştürülmüş etiketleri görüntü üzerine çizerek incele.
8. Eğitim girdilerini `data/processed/tmtv_3ch/images/{train,val,test}/`, tespit etiketlerini eş `labels/` dizinlerine üret. Takip referansını `data/processed/tmtv_mot/` altında ayrıca sakla.

## Termal ön işleme

İlk deney, 8 bit tek kanal girdinin üç kanala çoğaltılmasıdır. `R=G=B=I` işlemi yeni spektral bilgi eklemez; üç kanallı YOLO girişini sağlar. Önce gerçek veri tipini doğrula. Daha yüksek bit derinliği varsa 8 bite eşleme politikasını ayrıca belirle ve kaydet.

Python eğitim, ONNX doğrulama ve C++ TensorRT uygulaması aynı ön işlemeyi kullanmalı. Taslak sözleşme: `configs/preprocessing/thermal_3ch.json`. Her kareye bağımsız min-max uygulama, CLAHE ve tek kanallı model başlangıç referansından ayrı deneylerdir.

## Erişim ve kullanım bilgisi

Depo ve Drive arşiv sayfası kontrol edildi. Veriyi kullanıcı indirip çıkardı. Kaynak dosyalar değiştirilmedi; otomatik oluşturulan kopyalar ve manifestler kaldırıldı. Arşivin kendi boyutu ve SHA-256 değeri bilinmiyor. Depoda MIT lisansı bulunuyor; çıkarılan sekanslarda ayrı veri lisansı yok. Büyük veri ve model dosyaları Git dışında tutulur.

## Sonraki veri kaynağı

[FLIR ADAS](https://oem.flir.com/solutions/automotive/adas-dataset-form/) görünür ve termal nesne tespiti, ek fine-tuning ve farklı sensörde değerlendirme için adaydır. İndirme hesabı/formu gerekiyor. Bu kaynağın etiketlerini ayrıca incelemeden sürekli takip kimliği veya piksel düzeyinde RGB-termal hizalama varsayılmayacak. İlk sürüm FLIR indirmesine bağlı değildir.
