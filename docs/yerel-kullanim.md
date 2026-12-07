# Yerel kullanım

Afet öncesi ve sonrası uydu görüntülerinden binaları ve görünür hasarı incelemek için geliştirilen bir araştırma projesi. İlk geliştirme aşamasında Python paketi, konfigürasyon dosyaları ve veri indirmeden çalışan testler hazır.

## Yerel kurulum

Python 3.11 veya üstü ve `uv` ile proje dizininde çalıştır.

```bash
uv sync --locked
uv run --locked aeris --help
uv run --locked python -m aeris config check --config configs/data.yaml
uv run --locked pytest
```

`config check` bir YAML dosyasının okunabildiğini ve kökte metin anahtarları olan bir eşleme içerdiğini doğrular. Aşama bazlı konfigürasyon kuralları, ilgili veri ve model komutlarıyla birlikte eklenecek.

## Veri denetimi

xView2 **Challenge training set** paketini kaydından sonra `data/downloads/` dizinine indir. `data prepare` arşivi doğrulayıp `data/raw/xbd/` altına açar ve SHA-256 kaydını bırakır. Paket zaten bu dizine açıldıysa doğrudan `data audit` çalıştır. [xView2 veri portalı](https://xview2.org/dataset) · [G0 veri kaydı](g0.md)

```bash
uv run --locked aeris data prepare --config configs/data.yaml --archive data/downloads/train_images_labels_targets.tar.gz
uv run --locked aeris data audit --config configs/data.yaml --check-targets
uv run --locked aeris data verify --config configs/data.yaml
```

Komut, konfigürasyondaki yolları çalıştırıldığı dizine göre çözer ve iki dosya yazar:

- `data/processed/manifest.jsonl`: Her görüntü çifti için bir kayıt. Kayıtta olay, sahne ve mekânsal grup, dosya yolları ve SHA-256 değerleri, çekim metadatası, hasar sınıfı sayıları, `validation_status` ve sorun kodları bulunur.
- `data/processed/audit.json`: Olay bazında sınıf desteği, sorun sayıları, metadata kapsamı, gruplama özeti ve manifest hash'i. `--check-targets` verildiğinde AERIS maskelerinin paketteki resmî target PNG'leriyle uyumu da raporlanır.

Bir pikselin binaya ait sayılması için merkezinin poligonun içinde ya da sınırında olması gerekir. Hasar etiketi eksik, tanımsız veya `un-classified` olan binalar 255 (ignore) değerini alır; hiçbiri `no damage` sayılmaz.

## Veri bölme

`data audit` çalıştıktan sonra veri bölmesini üret ve doğrula.

```bash
uv run --locked aeris split make --config configs/data.yaml
uv run --locked aeris split verify --config configs/data.yaml
```

Proje konfigürasyonu Hurricane Michael'ı OOD olarak, incelenmiş sahne gruplarını da validation, kalibrasyon ve ID test için sabitler. Bu atamalarda her ID değerlendirme olayı farklı bir grupla eğitimde de temsil edilir. ID bölümlerinde sahne, mekânsal grup ve mevcut görüntü SHA-256 bağlantıları birlikte tutulur. OOD olayıyla bir grubu paylaşan diğer olay örnekleri varsa dağıtım dışı olarak raporlanır. [Bölme gerekçesi ve sınıf desteği](g0.md#dondurulan-id-ve-ood-bölmesi)

`data/processed/splits.json` dosyası örnek ve grup üyeliğini, sınıf desteğini, manifest ve bölme hash'lerini kaydeder. `test` ID testini, `ood_test` eğitimden tamamen ayrılmış olayı gösterir. Eğitim ve doğrulamada dört hasar sınıfının da desteği aranır. Aynı girdiyle komut tekrar çalıştırılabilir. Manifest veya konfigürasyon değiştiğinde yeni bir çıktı yolu kullanılır.

## Piksel değerlendirmesi

xView2 biçimindeki tahmin ve hedef PNG dizinlerini puanlamak için çalıştır.

```bash
uv run --locked aeris evaluate --predictions outputs/predictions --targets outputs/targets --output outputs/scores.json
```

Her görüntü için 1024×1024, 8 bitlik lokalizasyon ve hasar maskesi gerekir. Dosya adları `test_localization_00001_prediction.png` ve `test_damage_00001_prediction.png` biçimindedir. Hedef dosyaları `_target.png` ile biter. PNG değerleri 0–4 aralığındadır. Sınıflandırılmamış bina pikselleri hasar hedefinde 0 olarak yazılır ve lokalizasyon hedefinde bina olarak kalır. JSON, xView2 uyumlu yerel skoru, sınıf desteğini ve piksel karışıklık matrisini içerir.

## Lokalizasyon eğitimi

Dondurulmuş veri bölmesi ve PyTorch ortamı hazırsa 32 eğitim yamasıyla GPU smoke ve overfit testi çalıştırılabilir. Koşu için yeni bir yerel çıktı dizini kullan. [PyTorch kurulumu](environment.md) · [25 Kasım ölçümleri](localization-smoke.md) · [26 Kasım modeli](localization-baseline.md)

```bash
.venv-ml/bin/python -m aeris train --task localization \
  --config configs/localization.yaml --device cuda --tiny --epochs 48 \
  --cache-dir data/cache/localization --run-dir outputs/localization/tiny-repeat
```

`--tiny` eğitim bölümündeki aynı 32 yamada ölçüm yapar. Bu seçenek çıkarıldığında komut train yamalarında eğitir ve validation F1 ile checkpoint seçer. `--train-tiles` seed’e bağlı bir train alt kümesi seçer. `--thresholds` validation eşiklerini birlikte değerlendirir. `--validation-masks` seçilen checkpoint’in tam görüntü maskelerini üretir. Koşu dizininde `metrics.json` ve `best.pt` bulunur.

## Hasar sınıflandırması

`aeris train --task damage` afet sonrası bina kırpımlarında ağırlıklı çapraz entropiyle dört sınıflı ResNet18’i eğitir. Seçilen checkpoint, validation karışıklık matrisi ve bina kimlikleriyle birlikte ham logits yerel koşu dizinine yazılır. Eğitim komutları, alt küme seçimi ve sonuçlar deney kaydında yer alır. [Hasar eğitimi raporu](damage-baseline.md)

## Uçtan uca değerlendirme

İki yerel checkpoint hazır olduğunda validation’da bina adaylarını, oracle karşılaştırmasını ve xView2 PNG’lerini üret. Checkpoint yolları `configs/inference.yaml` içindedir. [Validation raporu](end-to-end-validation.md)

```bash
.venv-ml/bin/python -m aeris evaluate-pipeline --device cuda \
  --output-dir outputs/pipeline/validation-repeat
```

## Etiketsiz görüntü çiftinden çıkarım

Linux’ta CPU kurulumunu proje dizininde yap. `configs/inference.yaml` içindeki iki checkpoint yolu yerel ağırlıkları göstermeli. Checkpoint’ler eğitim raporlarındaki komutlarla üretilebilir. [CPU PyTorch paketi](https://pytorch.org/get-started/previous-versions/) · [Model A eğitimi](localization-baseline.md) · [Model B eğitimi](damage-baseline.md)

```bash
UV_PROJECT_ENVIRONMENT=.venv-cpu uv sync --locked --inexact
uv pip install --python .venv-cpu/bin/python --index https://download.pytorch.org/whl/cpu \
  'torch==2.12.0+cpu' 'torchvision==0.27.0+cpu'
.venv-cpu/bin/aeris infer --config configs/inference.yaml --device cpu \
  --pre path/to/pre.png --post path/to/post.png --output outputs/sample
```

Aynı piksel ızgarasına hizalanmış, eşit boyutta RGB görüntüler kullan. `infer` yeni bir çıktı dizinine `prediction.json`, `localization.png` ve `damage.png` yazar. JSON’daki `bbox_xyxy` kutularında sağ ve alt sınır hariçtir. Maskelerde 0 arka plan, hasar maskesinde 1–4 proje sınıflarıdır. `confidence` ham softmax olasılığıdır. M0 çıktısında kalibrasyon öncesi `manual_review` değeri `null` olarak yazılır. [M0 doğrulama kaydı](m0.md)

## Kalibrasyon ve nihai değerlendirme

`aeris calibrate` sadece ID kalibrasyon bölümünü kullanır. `aeris evaluate-final` kayıtlı eşikleri, checkpoint ve veri özeti doğrulandıktan sonra nihai ID ve OOD testlerine uygular. `aeris report-g4` kaydedilen puanlardan iki grafik ve yerel hata galerisi üretir. `infer --calibration outputs/g4/calibration/freeze.json` kalibre güveni ve manuel inceleme kararını JSON’a ekler. [G4 sonuçları ve komutlar](g4.md)

## Performans ve ek deneyler

`aeris benchmark` G4 modelinin gecikmesini ve GPU bellek kullanımını ölçer. `aeris evaluate-robustness` doğrulama görüntülerinde bulanıklık, JPEG sıkıştırması ve hizalama duyarlılığını ölçer. `aeris compare-temporal` aynı Siamese modelini iki girdi koşuluyla eğitir ve doğrulama sonuçlarını kaydeder. [Performans ve duyarlılık raporu](performans-ve-duyarlilik.md) · [E1 raporu](siamese-e1.md)

`aeris train --task damage --unweighted`, sınıf ağırlığını kaldıran E2 kontrol koşusunu çalıştırır. `aeris compare-onnx`, G4 ağırlıklarını ONNX’e aktarır ve CPU’da aynı doğrulama çiftlerinde çıktı ile gecikmeyi karşılaştırır. [E2 karşılaştırması](e2.md) · [ONNX karşılaştırması](onnx.md)

## Yerel demo

`aeris demo` ile hizalı iki RGB görüntü yükle, maske ve adayları incele, tahmin JSON’u, CSV ve PNG maskelerini bir ZIP dosyasında indir. Demo dondurulmuş eşik ve ağırlıklarla yerel çalışır. [Kurulum ve demo adımları](demo.md) · [Model kartı](model-card.md) · [Veri kartı](data-card.md)

## Geliştirme

- `configs/` veri, eğitim ve değerlendirme için v1.1 başlangıç ayarlarını içerir.
- `src/aeris/` içinde veri, bölme, model, eğitim, değerlendirme ve çıkarım modülleri için paket yapısı bulunur.
- `tests/` konfigürasyon okuma, komut satırı ve kurulum kontrollerini içerir.
- İndirilen xBD arşivleri `data/downloads/`, açılmış veri `data/raw/`, yerel model ağırlıkları `checkpoints/` altında tutulur.

[Geliştirme planı v1.1](geli%C5%9Ftirme%20plan%C4%B1%20v1.1.md) · [Yerel ortam kaydı](environment.md)
