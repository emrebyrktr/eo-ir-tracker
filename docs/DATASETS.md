# Veri hazırlama ve etiketler

## TMTV Thermal-MOT

[Kaynak](https://github.com/aquarter147/TMTV_Thermal_MOT) · [Arşiv](https://drive.google.com/file/d/1Sv4acnazzl1vVELslddoosEMe2_4y841/view?usp=sharing) · [Yayın](https://doi.org/10.1515/comp-2025-0055)

Kaynakta 13 train ve 5 test sekansı bulunur. `data/raw/tmtv/{train,test}/<sekans>/` altında `images/`, `gt.txt` ve `seqinfo.ini` beklenir. [split_tmtv.py](../scripts/data/split_tmtv.py) train içinden DaNang_03, HoaLac_S01_07 ve HoaLac_S02_05 sekanslarını bütün olarak val'e taşır. Bu adım yalnızca yeni çıkarılmış arşivde uygulanır. DVC'deki kopya zaten ayrılmıştır.

| Bölüm | Sekans | Kare | person | bicycle | car | ship | animal | Kutu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 10 | 1.485 | 896 | 1.502 | 3.406 | 904 | 1.135 | 7.843 |
| Val | 3 | 405 | 393 | 246 | 1.181 | 408 | 127 | 2.355 |
| Test | 5 | 802 | 1.291 | 1.025 | 2.415 | 294 | 0 | 5.025 |

[preprocess_tmtv.py](../scripts/data/preprocess_tmtv.py) ham `frame,track_id,x,y,w,h,class` satırlarını okur. Kutuları çerçeveye kırpar, YOLO için sınıf ve normalize edilmiş `xc yc w h` yazar. Kaynak `1,2,4,5,6` değerleri sırasıyla `0 person, 1 bicycle, 2 car, 3 ship, 4 animal` olur. Takip kimlikleri ham `gt.txt` içinde kalır. [TrackEval girişi](../scripts/tracking_metrics.py) doğrudan bu dosyayı okur.

12 Aralık 2026 kontrolünde tüm 2.692 kaynak görüntü 640×480, tek kanallı uint8 olarak çözüldü. Üretilen PNG'lerin üç kanalı da kaynaktaki gri değerlerle eşleşti. Kareler arasında aynı ham piksel dizisinin tekrarı bulunmadı. Bu kontrol benzer sahneleri veya ardışık kareleri bağımsız örnek durumuna getirmez. 15.223 kutunun sınıf eşlemesi ve kırpma sonrası koordinatları kaynakla 0,001 piksel toleransında karşılaştırıldı. Bir karede aynı kaynak ID'nin tekrarına rastlanmadı.

README’deki [trafik](figures/hoalac.gif) ve [gemi](figures/danang.gif) GIF’leri, C++ uygulamasının `HoaLac_S01_01` ve `DaNang_02` sekanslarında ürettiği videolardan dönüştürüldü. Önizlemeler, kaynak videoların süresini koruyarak her iki kareden birini gösterir. Takip kalitesi tüm kaynak karelerde ölçüldü. Kaynak görüntüler [TMTV Thermal-MOT](https://github.com/aquarter147/TMTV_Thermal_MOT) veri setine aittir. [Kaynak deponun lisansı](https://github.com/aquarter147/TMTV_Thermal_MOT/blob/main/LICENSE) · © 2024 Tung Phan.

## FLIR ADAS

[Veri erişimi](https://oem.flir.com/solutions/automotive/adas-dataset-form/) · [Dönüşüm](../scripts/data/preprocess_flir.py)

`data/raw/flir/` altında `images_thermal_train`, `images_thermal_val` ve `video_thermal_test` dizinleri bulunur. Her birinde `coco.json` ve onun gösterdiği görüntü yolları gerekir. Termal train, val ve test ayrımları korunur. RGB kareleri bu çalışmaya girmez.

COCO kategori ID'leri 1, 2, 3 sırasıyla person, bicycle ve car olarak 0, 1, 2'ye dönüştürülür. Diğer etiketler filtrelenir. Bir nesnenin eğitim etiketlerine alınmaması görüntüde bulunmadığını göstermez. FLIR aşaması üç, hedef TMTV aşaması beş sınıflıdır.

## FLIR_IR_Expansion

[Kaynak](https://github.com/sensationTI/FLIR_IR_Expansion) · [Seçim ve dönüşüm](../scripts/data/preprocess_extra.py)

`data/raw/flir_dogs/` altında `Thermal_24_bit/train`, `Yolo_annotation/train`, `driving_data` ve `driving_annotation` beklenir.

- Sıralı köpek alt kümesinden ilk görüntüden başlayarak her beşinci JPG alındı. 520 görüntünün kaynak YOLO kimlikleri 0, 1, 2, 3 iken projede 0, 1, 2, 4 kullanıldı.
- XML dosyasında bike veya animal bulunan 17 yol görüntüsü seçildi. people → 0, bike → 1, car → 2 ve animal → 4. Seçilen karelerde eşleşen diğer nesnelerin kutuları da korundu.
- Ek 537 karede 545 person, 19 bicycle, 1.257 car ve 514 animal etiketi vardır. Bu nedenle “520 köpek görüntüsü” ifadesi 520 ek hayvan kutusu anlamına gelmez.

[tmtv_extra.yaml](../configs/datasets/tmtv_extra.yaml) ile iki eğitim dizini birlikte okunur. Toplam 2.022 kare. Val ve test yalnızca TMTV'dir. FLIR ADAS ile TMTV'nin tamamının birlikte eğitildiği dördüncü bir koşu yoktur.

FLIR ve Expansion betikleri aynı diskteki görüntü dosyalarına hardlink oluşturur. Ham ve işlenmiş dosyaların içeriğini yerinde düzenlemeyin. Ham görüntüler ve videolar bu depoda dağıtılmaz. Veriye erişim ve yeniden kullanım koşulları için her kaynağın sayfasına başvurun.
