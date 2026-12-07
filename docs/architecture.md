# Mimari

Bir çıkarımda iki görüntü aynı piksel ızgarasında okunur. Lokalizasyon ağı afet öncesi RGB görüntüde çalışır. Hasar ağı, elde edilen adayların afet sonrası görüntüdeki kırpımlarını sınıflandırır.

```mermaid
flowchart LR
    pre[Afet öncesi RGB] --> unet[ResNet18 U-Net]
    unet --> mask[Bina piksel maskesi]
    mask --> components[Bağlı bileşenler]
    post[Afet sonrası RGB] --> crop[Bina kırpımları]
    components --> crop
    crop --> damage[ResNet18 dört sınıf]
    damage --> review[Sabit sıcaklık ve aday eşiği]
    review --> output[JSON ve PNG maskeleri]
    output --> demo[Yerel demo ve CSV]
```

| Katman | Uygulama |
| --- | --- |
| Veri | `aeris.data` PNG ve WKT etiketlerini doğrular, hedefleri okur, manifest oluşturur ve kaynak dosyalarını özetler. `aeris.splits` sahne ve mekânsal bileşenleri birlikte atar. |
| Eğitim | `aeris.train` lokalizasyon için BCE + Dice, hasar için ağırlıklı çapraz entropi kullanır. Doğrulamada ölçülen F1 ile checkpoint seçilir. |
| Çıkarım | `aeris.infer` 256 × 256 yamaları işler, 0,40 eşikli maske üretir ve en az 32 piksel alanlı adayları çıkarır. Hasar ağına 160 × 160 piksellik kırpımlar gider. |
| Kalibrasyon | `aeris.calibration` ID kalibrasyon katsayısını ve aday eşiğini okur. `freeze.json`, iki checkpoint ve çıkarım ayarlarının kimliğini doğrular. |
| Değerlendirme | `aeris.eval` gerçek ve tahmin edilen sınırları aynı hedeflerle karşılaştırır, bina hatalarını sayar ve sabit eşik davranışını raporlar. |
| Kullanım | `aeris infer` JSON ve maskeleri yazar. `aeris demo` aynı tahmin işlevini kullanır ve ZIP içinde CSV’yi de sunar. |

Model ve eşik kimlikleriyle birlikte piksel koordinatları kullanılan JSON sözleşmesi yerel kılavuzda. [Yerel kullanım](yerel-kullanim.md) · [Model kartı](model-card.md) · [Değerlendirme protokolü](evaluation-protocol.md)
