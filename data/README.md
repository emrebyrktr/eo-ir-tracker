# Veri dizini

TMTV verisi kullanıcı tarafından `raw/tmtv/` içine çıkarıldı. Kaynakta train/test bulunuyor; val ayrımını kullanıcı kodla oluşturacak. [Kaynak bilgileri](../docs/DATASETS.md).

- `downloads/`: orijinal arşivler.
- `raw/tmtv/`: değiştirilmeden saklanan kaynak dosyalar.
- `interim/`: geçici dönüşüm çıktıları.
- `splits/`: gerektiğinde kullanıcının oluşturacağı bölümleme kayıtları.
- `processed/tmtv_3ch/`: hazırlanacak üç kanallı YOLO verisi.
- `processed/tmtv_mot/`: hazırlanacak takip referansları.
- `samples/`: küçük yerel deneme girdileri.

Orijinal görüntüler, arşivler ve üretilen büyük dosyalar `.gitignore` kapsamındadır. Ham etiketlerdeki takip kimliklerini koru. Veri yükleyicinin kanal çoğaltmasını zaten yapıp yapmadığını batch tensörü üzerinden doğrula.
