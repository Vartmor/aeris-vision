# E10 · PyTorch ve ONNX Runtime

G4’te dondurulan U-Net’i ve hasar ResNet18’ini ONNX opset 18’e aktardım. CPU Execution Provider ile çalışan iki grafiği mevcut piksel işleme, aday çıkarma, kırpım ve kalibrasyon adımlarına bağladım. Grafikleri ONNX checker ile doğruladım. İki ağ da sabit yama boyutuyla ve değişken batch boyutuyla dışa aktarıldı. [PyTorch ONNX dışa aktarımı](https://docs.pytorch.org/docs/stable/onnx_export.html) · [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)

## Çıktı karşılaştırması

Önceki kaynak ölçümünde kullandığım, bina yoğunlukları farklı dört 1.024 × 1.024 doğrulama çiftini aynı dosya özetleriyle kullandım. Her görüntüde lokalizasyon ve hasar maskelerini piksel piksel karşılaştırdım. Adayların kimliği, kutusu, bileşen pikselleri, hasar sınıfı ve sabit güven eşiğiyle inceleme kararı eşleşti. Ham hasar logitleri için mutlak tolerans `0,001`, kalibre edilmiş güven için `0,0001` olarak belirlendi. [G4 ayarları](g4.md) · [Önceki donanım ölçümü](performans-ve-duyarlilik.md)

| Girdi | Her iki koşuda aday | Farklı lokalizasyon pikseli | Farklı hasar pikseli | Farklı inceleme kararı |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 0 | 0 |
| 2 | 11 | 0 | 0 | 0 |
| 3 | 19 | 0 | 0 | 0 |
| 4 | 119 | 0 | 0 | 0 |

152 adayda en büyük mutlak hasar logiti farkı `3,68 × 10⁻⁶`, kalibre edilmiş güven farkı `6,62 × 10⁻⁷` oldu.

## CPU gecikmesi

Ryzen 7 6800H üzerinde iki motor da FP32 ve dört CPU iş parçacığıyla çalıştı. Her biri aynı dört görüntü çiftinde 20 ısınma ve 200 ölçüm yaptı. Motor sırası aynı kareler boyunca dönüşümlü uygulandı. Ağırlık yükleme ve PNG okuma ölçüm öncesinde yapıldı. Yama hazırlama, iki ağ, aday çıkarma, maskeler ve inceleme kararı ölçüme dâhil. Bu ölçüm PyTorch 2.12.0 CPU, ONNX 1.23.2 ve ONNX Runtime 1.32.0 ile alındı.

| Motor | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| PyTorch | 1.032,7 | 2.554,0 |
| ONNX Runtime | 621,0 | 1.585,9 |

Bu dört doğrulama çiftinde ONNX Runtime’ın ortanca süresi yaklaşık %40 daha kısa çıktı. Sürümün CLI ve demo çalışma yolu PyTorch. ONNX sonuçları bu CPU ve dört doğrulama çiftiyle sınırlı uyumluluk ve süre ölçümüdür.

## Tekrar çalıştırma

CPU PyTorch ortamı kurulduktan sonra depo kökünde çalıştır. G4 ağırlıkları, ilgili `freeze.json` ve doğrulama görüntüleri yerelde hazır olmalı. [CPU kurulumu](demo.md#kurulum)

```sh
UV_PROJECT_ENVIRONMENT=.venv-cpu uv sync --locked --group onnx --inexact
.venv-cpu/bin/aeris compare-onnx --freeze outputs/g4/calibration/freeze.json \
  --output-dir outputs/m1/onnx-repeat
```

Ham süreler, dört çiftteki karşılaştırmalar ve dosya özetleri `results.json` içinde. Ağ yapısı ve ağırlıkları içeren iki ONNX dosyası yerel deney dizinine yazılır.
