# Dondurulmuş modelin gecikmesi ve duyarlılığı

6 Aralık tesliminde G4’te dondurulan lokalizasyon ve hasar ağırlıklarını kullandım. Bu deneyler için kalibrasyon tekrar yapılmadı. [G4 protokolü ve sonuçları](g4.md)

## CPU ve GPU gecikmesi

Dört 1.024 × 1.024 görüntü çiftini, doğrulama kümesindeki afet sonrası etiketli bina sayılarına göre sıralanmış örneklerin %25, %50, %75 ve %100 konumlarından önceden seçtim. Her cihaz aynı girişleri aynı sırayla, görüntü çifti başına bir çıkarımla işledi. Modeli yükledikten ve PNG’leri RAM’e aldıktan sonra 20 ısınma ve 200 ölçüm yaptım.

Zamanlamaya yama hazırlama, bina lokalizasyonu, bağlı bileşen adayları, hasar sınıflandırması, maskeler, kalibre güven ve inceleme kararı dâhil. Diskten okuma ve diske çıktı yazma süreleri ölçüm dışında. CUDA’da başlangıç ve bitiş sınırlarında senkronizasyon kullandım. Bellek tepe değerlerini PyTorch’un tahsis ve rezerv sayaçlarından aldım. İşletim sisteminin toplam GPU kullanımı bu metrikten farklı olabilir.

| Cihaz | Hesap biçimi | p50 (ms) | p95 (ms) | Tepe tahsis (MiB) | Tepe rezerv (MiB) |
| --- | --- | --- | --- | --- | --- |
| CUDA | FP16 AMP | 79,6 | 200,5 | 138,1 | 154,0 |
| CPU | FP32 | 1001,9 | 2475,8 | — | — |

CPU AMD Ryzen 7 6800H with Radeon Graphics, GPU NVIDIA GeForce RTX 3050 Ti Laptop GPU. PyTorch 2.12.0+cu126, torchvision 0.27.0+cu126, Python 3.13.5, CUDA derlemesi 12.6. PyTorch CPU iş parçacığı sayısı 4.

| Girdi | Etiketli bina | CPU aday | CUDA aday |
| --- | --- | --- | --- |
| 1 | 5 | 3 | 3 |
| 2 | 11 | 11 | 11 |
| 3 | 24 | 19 | 19 |
| 4 | 144 | 119 | 119 |

## Bulanıklık, JPEG ve hizalama

E7 ve E8 için seed 2026 ile doğrulama kümesinden 64 görüntü seçtim. Bu görüntülerde piksel puanlaması öncesi manifestte dört sınıfın bina sayıları sırasıyla 925 hasarsız, 13 hafif hasarlı, 193 ağır hasarlı ve 30 yıkılmış olarak kayıtlı. Bu sayılar piksel desteğinden farklıdır. Koşulları puanlamaya başlamadan önce `protocol.json` dosyasına yazdım.

- E7’de Gauss bulanıklığını ve JPEG sıkıştırmasını hem afet öncesi hem afet sonrası görüntüye uyguladım. Gauss için Pillow GaussianBlur yarıçapları 1, 2 ve 3 piksel. JPEG kalite değerleri 80, 50 ve 25, krominans alt örneklemesi 4:2:0.
- E8’de yalnızca afet sonrası görüntüyü yatay ve düşey eksenlerde ayrı ayrı ±2, ±4 ve ±8 piksel kaydırdım. Etiketler ve afet öncesi görüntü koordinatları sabit kaldı. Açılan kenarlar sabit bir RGB değeriyle dolduruldu.
- Temiz koşul dâhil bütün ölçümlerde her kenardan 8 pikseli puanlama dışında bıraktım. Hasar F1, resmî hedef maskelere karşı xView2 uyumlu harmonik piksel F1’idir. Buradaki temiz koşul G4 sonuçlarından ayrı bir doğrulama alt kümesine aittir.

| Koşul | Hasar F1 | Δ Hasar F1 | Lokalizasyon F1 | Δ Lokalizasyon F1 | xView2 skor |
| --- | --- | --- | --- | --- | --- |
| Temiz | 0,0128 | 0,0000 | 0,8075 | 0,0000 | 0,2512 |
| Gauss σ=1 | 0,0212 | 0,0083 | 0,7325 | -0,0750 | 0,2346 |
| Gauss σ=2 | 0,0000 | -0,0128 | 0,2192 | -0,5883 | 0,0658 |
| Gauss σ=3 | 0,0000 | -0,0128 | 0,0645 | -0,7429 | 0,0194 |
| JPEG Q=80 | 0,0108 | -0,0021 | 0,8081 | 0,0006 | 0,2500 |
| JPEG Q=50 | 0,0151 | 0,0023 | 0,7977 | -0,0098 | 0,2499 |
| JPEG Q=25 | 0,0082 | -0,0046 | 0,7685 | -0,0390 | 0,2363 |
| Kaydırma x=-2, y=+0 px | 0,0000 | -0,0128 | 0,8075 | 0,0000 | 0,2422 |
| Kaydırma x=+2, y=+0 px | 0,0060 | -0,0069 | 0,8075 | 0,0000 | 0,2464 |
| Kaydırma x=+0, y=-2 px | 0,0076 | -0,0052 | 0,8075 | 0,0000 | 0,2476 |
| Kaydırma x=+0, y=+2 px | 0,0192 | 0,0063 | 0,8075 | 0,0000 | 0,2557 |
| Kaydırma x=-4, y=+0 px | 0,0075 | -0,0054 | 0,8075 | 0,0000 | 0,2475 |
| Kaydırma x=+4, y=+0 px | 0,0079 | -0,0050 | 0,8075 | 0,0000 | 0,2478 |
| Kaydırma x=+0, y=-4 px | 0,0092 | -0,0037 | 0,8075 | 0,0000 | 0,2487 |
| Kaydırma x=+0, y=+4 px | 0,0180 | 0,0051 | 0,8075 | 0,0000 | 0,2548 |
| Kaydırma x=-8, y=+0 px | 0,0000 | -0,0128 | 0,8075 | 0,0000 | 0,2422 |
| Kaydırma x=+8, y=+0 px | 0,0073 | -0,0055 | 0,8075 | 0,0000 | 0,2474 |
| Kaydırma x=+0, y=-8 px | 0,0072 | -0,0056 | 0,8075 | 0,0000 | 0,2473 |
| Kaydırma x=+0, y=+8 px | 0,0000 | -0,0128 | 0,8075 | 0,0000 | 0,2422 |

Gauss yarıçapı 3 piksel olduğunda lokalizasyon F1 **0,8075’ten 0,0645’e** düştü. Hasar F1, 2 ve 3 piksel yarıçapında ve 12 kaydırma koşulunun üçünde sıfıra yaklaştı. Kaydırma yalnızca hasar aşamasının görüntüsüne uygulandığından lokalizasyon F1 bütün kaydırmalarda sabit kaldı. Bu sonuçlar tek doğrulama sahnesinden seçilmiş 64 görüntüye ait. Hafif hasar sınıfının 13 binayla sınırlı olması, hasar F1’deki küçük farkların yorumunu güçleştiriyor.

Yerel örnekte afet sonrası görüntüyü 2 piksel sola kaydırınca aynı adayın tahmini **hasarsızdan yıkılmışa** döndü. Görselde solda temiz, sağda kaydırılmış afet sonrası kırpım var. Kutular aynı adayın konumunu gösteriyor. Görüntü ve örnek kimliği yerel `outputs/dec06/robustness/` dizininde.

## Tekrar çalıştırma

G4 ağırlıkları ile `freeze.json` hazır olmalı. Yeni bir çıktı yolu kullan.

```bash
.venv-ml/bin/python -m aeris benchmark --freeze outputs/g4/calibration/freeze.json \
  --output outputs/dec06/benchmark-repeat.json
.venv-ml/bin/python -m aeris evaluate-robustness --freeze outputs/g4/calibration/freeze.json \
  --output-dir outputs/dec06/robustness-repeat
```

Ham gecikmeler, giriş kimlikleri, model özetleri ve örnek başına aday sayıları `benchmark.json` dosyasında. Koşulların tüm sınıf skorları `robustness/results.json` dosyasında, grafik `robustness/f1-deltas.png` dosyasında.
