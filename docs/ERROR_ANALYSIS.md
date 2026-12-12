# Hata analizi ve sonraki deneyler

**İlk öncelik küçük insan ve bisiklet kutuları.** İkinci öncelik, insan tespitlerinin hangi aşamada takipten düştüğünü ayırmak. Animal için önce farklı hayvanlar ve sahneler içeren bağımsız ölçüm verisi gerekiyor.

Bu çalışma 12 Aralık 2026'da eldeki kayıtlarla yapıldı. Hata incelemesi için aynı Extra FP16 motoruyla tespitler tekrar alındı. Yeni eğitim yapılmadı, test verisiyle eşik seçilmedi. Aşağıdaki iyileştirme fikirlerinin getirisi henüz ölçülmedi.

## 1. Kutular ne kadar bağımsız?

[Kaynak etiketlerden sayılan](results/data_support.csv) her iz, sekans ve kaynak ID çiftiyle tanımlıdır. Aynı fiziksel nesne farklı sekanslarda tekrar görünebilir.

| Sınıf | Train kutu / iz | Val kutu / iz | Test kutu / iz | Testte sekans |
| --- | ---: | ---: | ---: | ---: |
| person | 896 / 14 | 393 / 3 | 1.291 / 9 | 3 |
| bicycle | 1.502 / 20 | 246 / 2 | 1.025 / 8 | 2 |
| car | 3.406 / 35 | 1.181 / 15 | 2.415 / 23 | 4 |
| ship | 904 / 10 | 408 / 4 | 294 / 5 | 1 |
| animal | 1.135 / 18 | 127 / 1 | 0 / 0 | 0 |

Val'deki 127 hayvan kutusu tek bir ID'ye ait. Birkaç yüz komşu kare eklemek tür çeşitliliğini garanti etmez. Train'de 1.502 bicycle kutusu var ama bunlar yalnızca 20 ize dağılıyor. [TMTV'nin özgün tanımında](https://github.com/aquarter147/TMTV_Thermal_MOT) bu kategorinin adı `bike`. Projede kullanılan `bicycle` adı, tüm kaynakların kutu çizme kurallarının aynı olduğuna kanıt sağlamıyor.

Bir başka fark da ölçek. Burada küçük kutu için orijinal görüntüde alan < 1.024 piksel² sınırı kullanıldı. Person sınıfında val kutularının 45/393'ü (%11,5), test kutularının 857/1.291'i (%66,4) bu aralıktadır. Yalnızca val ortalamasına göre karar verilirse küçük yayalardaki sorun gözden kaçabilir.

## 2. Model mi kaçırıyor, takip mi kaybediyor?

[Analiz betiği](../scripts/analyze_errors.py) ve [sekans bazında sayımlar](results/coverage.csv). Çıkarımda güven eşiği 0,1 ve NMS IoU eşiği 0,7 sabit. Her karede aynı sınıfa ait kutular bire bir eşlenir. Önce geçerli çift sayısı, sonra toplam IoU en yüksek olacak şekilde eşleştirme yapılır. Aşağıdaki oran, eşleşen gerçek kutu sayısının o sınıftaki etiket sayısına bölümüdür. **Bu tablo AP ölçmez.** Eşiklerin her birinde eşleştirme yeniden hesaplanır. Takip sütunları doğrulanmış izlerin kutularını kullanır.

| Sınıf | Tespit IoU ≥ 0,50 | Takip IoU ≥ 0,50 | Tespit IoU ≥ 0,75 | Takip IoU ≥ 0,75 |
| --- | ---: | ---: | ---: | ---: |
| person | %74,59 | %58,25 | %44,00 | %29,05 |
| bicycle | %73,27 | %64,00 | %24,78 | %20,39 |
| car | %92,34 | %91,26 | %77,06 | %73,29 |
| ship | %100,00 | %100,00 | %99,32 | %88,10 |

Takipteki düşüşün tamamı kimlik kaybı olarak yorumlanamaz. İkinci gözlemle doğrulama, düşük skorlu yeni kutuların elenmesi ve Kalman filtresinin kutuyu kaydırması da eşleşmeyi etkileyebilir. Bu nedenle önce tespit kutusu ile son takip kutusunu yan yana incelemek gerekir.

### Bicycle

- 1.025 test kutusunun 756'sı küçük. Tespitte IoU 0,50 eşleşmesi küçüklerde 495/756 (%65,5), diğerlerinde 256/269 (%95,2). `HoaLac_S01_02` içindeki 384 bicycle kutusunun tamamı küçük. 274 kutu IoU 0,50'de eşleşirken 0,75'te yalnızca 4 kutu eşleşti. 50. karedeki ID 5 yaklaşık 10×14,5 piksel. Bu boyutta birkaç piksellik kayma önemlidir.
- Eğitimdeki bisiklet ve sürücü kutularından örnekleri yan yana incele. TMTV, FLIR ve Expansion'da bisiklet tek başına mı, sürücüyle birlikte mi işaretleniyor? FLIR train kaynak etiketlerinde `bike` ve `motor` ayrıdır. Dönüşüm sadece `bike` etiketini taşıyor. Etiket kapsamını görmeden sınıfları birleştirme.
- Extra'ya yalnızca 19 bicycle kutusu eklendi. Benzer kareleri çoğaltmak yerine yeni sahnelerden küçük bisiklet ve sürücü örnekleri seç. Val üzerinde önce mevcut PyTorch ağırlığıyla 640 ve 800 piksel girişi karşılaştır. Sonra gerekirse örtüşen parçalarla [SAHI](https://arxiv.org/abs/2202.06934) dene. Yeniden boyutlandırma kayıp ayrıntıyı geri getirmez. Parça sınırındaki çift kutuları, AP@75'i, P95'i ve belleği birlikte kontrol et. 640'a sabit engine başka boyutu doğrudan kabul etmez.

### Person

- 1.291 kutuda tespit eşleşmesi 963, takip eşleşmesi 752. Takipten sonra üretilen kutu sayısı da 1.944'ten 1.161'e düştü. Eşleşenlerin tahminlere oranı %49,54'ten %64,77'ye çıkıyor. Bu, daha fazla yanlış alarm pahasına sırf daha çok kutu üretmenin yeterli olmayacağını gösteriyor.
- Küçük insan içeren farklı eğitim sekanslarını dönüşümlü olarak doğrulamaya ayır. Sabit görüntü boyutunda önce modelin küçük yayalardaki recall ve yanlış alarm sayısını ölç. Sonra aynı val tespitlerini kaydedip takip eşiklerini modelden bağımsız karşılaştır. Güven eşiğini düşürmenin mAP'i otomatik yükselteceğini varsayma.
- Doğru etiketlenen kutunun içi ve çevresindeki gri değer farkına göre recall raporla. Kontrast zayıflığı gerçekten ölçülürse hafif kontrast düzenlemesini ayrı dene. [Termal tespit üzerine kontrollü çalışma](https://arxiv.org/abs/2612.03070) boyut ve kontrast etkisinin veri kümesine göre değişebildiğini bildiriyor. Bu ön baskının bulguları TMTV'de ayrıca sınanmalı.

### Car

Transfer AP@50–95 %71,96 ile en yüksek sonucu verdi. Fakat `HoaLac_S04_01` sekansında 52–67 arasındaki 23 car etiketi için IoU 0,50'de tespit eşleşmesi sıfır. Genel car skorunun iyi olması bu sahnedeki başarısızlığı gizliyor. Örneğin 61. karede araçlar yandan ve arka plana yakın gri tonlarda görünüyor. Tek gözlem neden belirlemek için yeterli değil. Eğitim ve val'de benzer açı, kısmi görünürlük ve düşük kontrast örneklerini ayır. Bu grubun recall değerini diğer araçlarla karşılaştır. Test karelerini eğitime ekleme.

### Ship

Testte 294 kutunun tamamı aynı deniz sekansındaki beş izden geliyor. IoU 0,50'de hepsi tespit edildi ama tüm testte 476 ship tahmini üretildi. Bunların 18'i `HoaLac_S04_01` kara sahnesindeydi. Başka kıyılar, boş su yüzeyi ve farklı uzaklıklar içeren bağımsız sekanslarla yanlış alarm/kare ölç. Deniz dışındaki görüntüleri değişmez bir kuralla maskelemek yerine önce yanlış alarm kaynaklarını belirle.

### Animal

Testte etiket yok. 46 tespit ve 14 doğrulanmış takip kutusu bu sınıfta çıktı. Bu sayıların doğru veya yanlış olduğunu hayvan referansı olmadan kesinleştiremeyiz. [Expansion kaynağı](https://github.com/sensationTI/FLIR_IR_Expansion) özellikle köpek görüntüleri ekliyor. Bu veriden farklı türlere genelleme sonucuna varılamaz. Önce kapsanacak türleri belirle. Hayvan kimliği, çekim yeri ve gün bazında eğitimden ayrılmış termal test sekansları topla. Etiketsiz kareleri otomatik olarak negatif kabul etme. Mevcut test protokolünü koruyup hayvan sonucunu ayrı ver.

## 3. Kimlik mi, sınıf mı değişiyor?

[TrackEval ayrıntıları](results/tracking_details.csv) ve [HOTA'nın tanımı](https://arxiv.org/abs/2009.07736). DetA, eşleşen tespitlerin kalitesini, AssA kimlik ilişkisinin tutarlılığını ölçer. Genel DetA %53,30, AssA %73,32. `HoaLac_S04_01` sahnesinde ise AssA %17,75'e düşüyor. Bütün sahneleri tek ayarla düzeltmek mümkün olmayabilir.

- 83 ID değişiminin 66'sı `HoaLac_S01_01` ve `HoaLac_S01_02` içinde gerçekleşti. İki sekansın toplamı %79,5.
- Sekans başına ayrı sayılan 114 tahmin kimliğinin 26'sı en az bir kez sınıf değiştirdi. Aynı ID'nin ardışık gözlemlerinde, kayıptan sonra geri dönenler de dahil, 127 etiket geçişi görüldü. Örneğin `HoaLac_S01_01` içinde ID 4, 40. karede bicycle, 41. karede person. Bunlar **83 IDSW'den ayrı** bir ölçümdür. Bir etiket değişimi, tek başına fiziksel nesnenin değiştiğini kanıtlamaz.
- [ByteTrack](https://arxiv.org/abs/2110.06864) referansıyla uyumlu mevcut eşleştirme IoU ve skoru kullanıyor. Sınıf uyumu değerlendirmede aranıyor. Val'de mevcut yöntemi, son birkaç gözlemin güven ağırlıklı sınıf oylamasıyla ve sınıf değişimine küçük maliyet ekleyen bir sürümle karşılaştır. Katı sınıf kilidi yanlış ilk sınıfı kalıcılaştırabilir. Etiket geçişleri azalırken IDSW, HOTA ve IDF1'i de raporla.

## 4. Öncelikli deney planı

| Sıra | Sabit tut | Değiştir | Karar ölçütü |
| --- | --- | --- | --- |
| 1 | TMTV split, GPU, epoch, batch, optimizer, LR planı, görüntü boyutu | Başlangıç ağırlığı COCO veya FLIR, eğitim kümesi TMTV veya TMTV Extra | Aynı tohumlarla eşleştirilmiş en az üç tekrar, sınıf AP@50–95 ortalaması ve dağılımı |
| 2 | Aynı val sekansları ve ağırlıklar | 640 → 800, ardından gerekirse ayrı kırpma deneyi | Küçük person/bicycle recall, AP@75, yanlış alarm, P95 ve VRAM |
| 3 | Kaydedilmiş aynı val tespitleri | ByteTrack onay eşiği ve sınıf tutarlılığı, her denemede tek değişken | HOTA, DetA, AssA, IDF1, IDSW ve etiket geçişi |
| 4 | Seçilen protokol ve kapatılmış kararlar | Yeni, sahne bazlı bağımsız doğrulama | Tür ve sekans bazlı sonuçlar, yeni sensörde hız ve kalite |

İlk satırdaki dört kombinasyonun **FLIR → Extra** kolu henüz eğitilmedi. Diğer üç koşunun da batch ve ortamı tarihsel olarak aynı değildi. Bu nedenle mevcut sonuçlar tek başına FLIR'ın nedensel etkisini göstermiyor. Kısıtlı kaynakta önce yalnızca COCO → TMTV ile FLIR → TMTV çiftini ortak koşullarda tekrarlamak en doğrudan deney olur.

Test sonuçları bu rapor için incelendi. Yeni yöntem ve eşik seçimini yalnızca eğitimden ayrılmış sekanslarla yap. Testi tekrar tekrar iyileştirme hedefi olarak kullanmak sonuçları iyimser gösterebilir. Nihai iddia için yeni ve bağımsız sahneler ayır. [TIDE](https://arxiv.org/abs/2008.08115) sonraki adımda sınıflandırma, kutu konumu ve kaçırma hatalarını ayrıştırmak için değerlendirilebilir. Bu raporda TIDE çalıştırılmadı.

## Tekrar üretim

[Kurulumdan](SETUP.md) sonra mevcut `outputs/tracking/cpp_fp16` kayıtlarıyla aşağıdaki komutlar yeterli. Takip çıktısı yoksa önce `python scripts/compare_native.py` çalıştırılır.

```powershell
python scripts/tracking_metrics.py cpp_fp16
python scripts/analyze_errors.py
```

Çıktılar `outputs/tracking/cpp_fp16/tracking_details.csv` ve `outputs/comparison/errors/coverage.csv`. Küçük kutu eşiği bir tanılama tercihi. Sonuçlar COCO AP-small veya yeni bir bağımsız test olarak yorumlanmamalı.
