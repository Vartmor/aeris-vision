# E1 · Afet öncesi görüntünün katkısı

7–8 Aralık deneyinde aynı paylaşımlı ResNet18’i iki girişle eğittim. `post/post` kolunda aynı afet sonrası kırpımı iki kez verdim. `pre/post` kolunda aynı koordinatlardan afet öncesi ve sonrası kırpım aldım. Her iki koşulda da sınıflandırma başlığı, iki özellik vektörünü ve farklarını birlikte aldı.

Eğitim için 2026 tohumuyla her sınıftan 3.000 bina seçtim. Dört koşunun tamamında bu 12.000 kırpımı kullandım. Doğrulama, Hurricane Florence sahnesine ait 5.508 geçerli bina kırpımını içeriyor. Her tohumda iki koşu aynı ağırlıklarla başladı. Her koşuda 8 çiftlik gruplarla 5 tur, çapraz entropi ve AdamW kullandım. Sınıf örnek sayıları eşit olduğundan kayıp ağırlıklarının tamamı 1 çıktı. Yatay ve düşey çevirmeleri iki görüntüye birlikte uyguladım. Eğitim ve doğrulamada 160 × 160 kırpım kullandım.

Her koşunun ağırlık dosyasını doğrulamada en yüksek dört sınıflı harmonik F1’e göre seçtim. Eşitlikte önce makro F1’e, sonra daha erken tura baktım.

| Tohum | Post/post tur | Post/post harmonik | Post/post makro | Pre/post tur | Pre/post harmonik | Pre/post makro | Δ harmonik | Δ makro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | 5 | 0,07585 | 0,2429 | 2 | 0,07216 | 0,2493 | -0,00369 | 0,0064 |
| 2027 | 2 | 0,09766 | 0,2622 | 1 | 0,09764 | 0,2493 | -0,00002 | -0,0129 |

Afet öncesi görüntüyü eklediğimde ilk tohumda harmonik F1 0,00369, ikinci tohumda 0,00002 daha düşük çıktı. Makro F1 farkı tohumlar arasında yön değiştirdi. Ağır hasar sınıfının F1’i iki tohumda da düştü. Bu ölçümler, ağırlıkları seçmek için kullandığım tek doğrulama sahnesine ait ve keşifsel sonuçlar. [G4 protokolü](g4.md)

| Tohum | Hasar sınıfı | Destek | Post/post F1 | Pre/post F1 |
| --- | --- | --- | --- | --- |
| 2026 | Hasarsız | 4079 | 0,5844 | 0,6826 |
| 2026 | Hafif hasar | 130 | 0,0349 | 0,0436 |
| 2026 | Ağır hasar | 1245 | 0,2996 | 0,2337 |
| 2026 | Yıkılmış | 54 | 0,0525 | 0,0374 |
| 2027 | Hasarsız | 4079 | 0,6714 | 0,7203 |
| 2027 | Hafif hasar | 130 | 0,0543 | 0,0596 |
| 2027 | Ağır hasar | 1245 | 0,2653 | 0,1564 |
| 2027 | Yıkılmış | 54 | 0,0579 | 0,0610 |

Her koşunun karışıklık matrisi, sınıf metrikleri, eğitim turu kayıtları ve doğrulama logits değerleri `outputs/dec08/temporal/` altında. Dört koşuda da PyTorch tepe bellek rezervi 322 MiB. Seçilen ağırlıklar ve logits dosyaları SHA-256 ile kayıtlı. Sonuç grafiği `e1-f1.png` dosyasında.

## Tekrar çalıştırma

Dondurulmuş veri bölmesi ve PyTorch ortamı hazır olmalı. Yeni bir çıktı dizini kullan.

```bash
.venv-ml/bin/python -m aeris compare-temporal --config configs/damage_temporal.yaml \
  --output-dir outputs/dec08/temporal-repeat
```
