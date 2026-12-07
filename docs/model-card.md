# Model kartı

AERIS VISION’ın G4’te dondurulan modeli, hizalanmış afet öncesi ve sonrası RGB görüntü çiftinde görünür bina hasarını araştırmak için kullanılır.

> AERIS VISION araştırma amaçlı bir görüntü analizi prototipidir. Tahminler yalnızca uydu görüntülerinde gözlemlenebilen hasar göstergelerine dayanır. Yapısal güvenlik veya sahada müdahale kararı için kullanılmamalıdır.

## Model ve eğitim

| Aşama | Mimari ve girdi | Eğitim ve seçim |
| --- | --- | --- |
| Bina lokalizasyonu | ImageNet başlangıçlı ResNet18 U-Net, afet öncesinden 256 × 256 piksel yamalar | 320 eğitim görüntüsünden 5.120 yama, BCE + Dice, AdamW. Checkpoint ve 0,40 piksel eşiği doğrulama F1’iyle seçildi. |
| Görünür hasar | ImageNet başlangıçlı ResNet18, afet sonrasından 160 × 160 piksel bina kırpımları | Eğitim bölümünden 21.149 kırpım, sınıf başına 6.000 üst sınır ve ağırlıklı çapraz entropi. Checkpoint doğrulamada gerçek bina sınırlarıyla harmonik F1’e göre seçildi. |

Lokalizasyon maskesinde temas eden pikseller bağlı bileşenlere ayrılır. 32 pikselden küçük adaylar elenir. Hasar sınıflandırıcısı, adayın afet sonrası görüntüdeki kutusunu çevresinde %25 payla kırpar. Dört çıktı sınıfı hasarsız, hafif hasarlı, ağır hasarlı ve yıkılmış. Aday kutuları görüntü piksel koordinatlarındadır. [Lokalizasyon eğitimi](localization-baseline.md) · [Hasar eğitimi](damage-baseline.md) · [Mimari ve plan](geli%C5%9Ftirme%20plan%C4%B1%20v1.1.md)

## Dondurulan çıkarım ayarları

Gerçek bina kırpımlarıyla ID kalibrasyonunda `T = 0,979330823` seçildi. En yüksek sıcaklık ölçeklenmiş sınıf olasılığı `0,469238181` değerinin altındaysa aday incelemeye ayrılıyor. Eşik üzerindeki adaylar otomatik kabul grubunda puanlandı. Gerçek bina sınırları verilen değerlendirmede ayrı `0,477218919` eşiği kullanıldı. [Kalibrasyon ve eşik protokolü](g4.md#sıcaklık-ve-eşiklerin-dondurulması)

| Yerel dosya | SHA-256 |
| --- | --- |
| `outputs/localization/nov26-baseline/best.pt` | `e70486b8cdc33bced6982994a789a3f5205764c5262c02ea9d3f44faf461dd35` |
| `outputs/damage/nov28-class-cap/best.pt` | `40ffae49272fde7faf54f4fef5c9e7f1f1a8080a3f068dc11f5ee2d41d49fe6c` |
| `outputs/g4/calibration/freeze.json` | `bcbe68f47b2a253bf93140db5ab890f777b5bec88757860182f371264a2a25eb` |

Bu koşuya ait ağırlıklar yerel deney dizininde saklanıyor. Depodaki eğitim komutlarıyla yeniden üretilen ağırlıklar için kalibrasyonu kendi ID kalibrasyon bölümünde çalıştır. Demo doğrulama kaydı checkpoint ve ayar eşleşmesini kontrol ediyor. [Yerel demo kurulumu](demo.md) · [Veri kartı](data-card.md)

## Nihai sonuçlar

| Test | Bina piksel F1 | Aday hasar F1 | Gerçek sınır hasar F1 | Aday kapsama | Kabul edilen adaylarda hata |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID · Hurricane Matthew, 223 çift | 0,6360 | 0,0693 | 0,1357 | %77,9 | %87,4 |
| OOD · Hurricane Michael, 343 çift | 0,7584 | 0,1126 | 0,1611 | %81,1 | %64,8 |

Hasar F1 dört sınıfın xView2 uyumlu harmonik piksel skorudur. Kabul edilen adaylarda gerçek binayla eşleşmeyenler hata olarak sayıldı. Geçersiz hasar etiketli eşleşmeler bu risk hesabının dışında. Ham ve kalibre ECE/NLL, sınıf bazlı sonuçlar ve bina hata tabloları deney raporunda. [Nihai değerlendirme](g4.md)

## Sınırlamalar

- Bina eşiği ve aday çıkarma küçük binaları kaçırabiliyor. Birbirine yakın binalar tek adayda birleşebiliyor. Hiç bulunmayan binalar inceleme eşiğine ulaşmıyor.
- Model ağır hasarlı binaları hasarsız tahmin edebiliyor. Sabit eşik yaklaşık %80 kapsama sağladı. Kabul edilen adaylarda hata yüksek kaldı ve sıcaklık ölçekleme iki testte de ECE ile NLL’yi artırdı.
- Kalibrasyon bir sel sahnesine, testler iki kasırgaya dayanıyor. Sınıf dağılımları farklı. ID’de iki, OOD’da bir bağımsız grup bulunduğundan sahne düzeyinde güven aralığı raporlanmadı.
- Görüntü bulanıklığı, hizalama, görüş açısı ve çözünürlük sonuçları etkileyebilir. Bina dışındaki hasar, görüntüden görünmeyen hasar ve yapısal güvenlik bu etiketlerin kapsamı dışında.
- Süreler tek dizüstünde ölçüldü. E1’de farklı girişlerle yapılan Siamese deneyi tek doğrulama sahnesinde keşif amaçlıydı. [Performans ve duyarlılık](performans-ve-duyarlilik.md) · [E1 sonuçları](siamese-e1.md)

[Sınırlamaların özeti](limitations.md) · [Değerlendirme protokolü](evaluation-protocol.md)
