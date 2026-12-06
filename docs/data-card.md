# Veri kartı

Bu sürüm, DIU’nun xView2 üzerinden yayımladığı xBD **Challenge training set** paketini kullanıyor. Paket 10 afet olayından 2.799 adet hizalanmış, 1.024 × 1.024 RGB PNG çifti içeriyor. Her çiftte afet öncesi ve sonrası görüntü, WKT poligonlu JSON etiketleri ve piksel hedef maskeleri var. AERIS’in ID ve OOD testleri bu etiketli paketin içinden ayrıldı. [xView2 veri portalı](https://xview2.org/dataset) · [Gupta ve arkadaşları, xBD makalesi](https://openaccess.thecvf.com/content_CVPRW_2019/papers/cv4gc/Gupta_Creating_xBD_A_Dataset_for_Assessing_Building_Damage_from_Satellite_CVPRW_2019_paper.pdf)

## Etiketler ve hazırlama

| Etiket | Paketteki afet sonrası bina sayısı |
| --- | ---: |
| Hasarsız | 117.426 |
| Hafif hasarlı | 14.980 |
| Ağır hasarlı | 14.161 |
| Yıkılmış | 13.227 |
| Sınıflandırılmamış | 2.993 |

Sınıflandırılmamış bina pikselleri lokalizasyon etiketinde tutuluyor ve dört sınıflı hasar eğitiminde yok sayılıyor. Paket ve etiket özetleri manifestte doğrulanıyor. Kendi rasterleştirmemizle resmî PNG’ler arasındaki farkı ölçtük ve xView2 uyumlu piksel değerlendirmesinde resmî hedefleri kullandık. [Veri denetimi ve kaynak özetleri](g0.md) · [Referans puanlayıcı](https://github.com/DIUx-xView/xView2_scoring/blob/ea0793da6f66a71236f2c4a34536d51beff483ab/xview2_metrics.py)

## Bölme

| Bölüm | Olay | Çift | Bağımsız grup |
| --- | --- | ---: | ---: |
| Eğitim | Birden çok olay, eğitim sahneleri | 1.691 | 9 |
| Doğrulama | Hurricane Florence | 309 | 1 |
| ID kalibrasyon | Midwest Flooding | 233 | 1 |
| ID test | Hurricane Matthew | 223 | 2 |
| OOD test | Hurricane Michael | 343 | 1 |

Sahne kimlikleri, coğrafi örtüşme denetimi, kaynak yolları ve görüntü SHA-256 değerleri birlikte kullanıldı. Birbiriyle bağlı görüntüler bütün hâlinde aynı bölüme atandı. Hurricane Michael eğitimden tamamen ayrıldı ve aynı `wind` afet türü eğitimde temsil edildi. Tier3 ve Challenge’ın ayrı test ile holdout arşivleri bu sürümün kapsamı dışında. [Bölme gerekçesi ve bölüm başına sınıf desteği](g0.md#dondurulan-id-ve-ood-bölmesi)

## Kullanım ve sınırlamalar

DIU, xBD’yi **CC BY-NC-SA 4.0** ile sağlıyor. Arşivi edinmek için xView2 portalında kayıt olup veri kullanım koşullarını incele. Ham görüntüler, lisanslı kırpımlar ve veri indirme bağlantıları depoda tutulmuyor. [Veri koşulları](https://xview2.org/terms) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Hasar sınıfları dengesiz ve görüntü üzerinde görünür hasara dayanıyor. Örtü, çekim geometrisi, görüntü kalitesi ve zaman farkı etiketlenebilen hasarı etkileyebilir. 516 görüntü çiftinde coğrafi bina sınırları bulunmadığından gruplama için katalog sahnesi kullanıldı. Testler sınırlı sayıda sahneyi kapsıyor. [Model kartı ve sonuçların sınırları](model-card.md#sınırlamalar)
