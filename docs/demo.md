# Yerel demo

Demo, yüklediğin iki görüntüde modelin bulduğu bina adaylarını, görünür hasar sınıflarını ve incelemeye ayrılan adayları gösterir. Tarayıcı sunucuya `127.0.0.1` üzerinden bağlanır. Çıkarım yerel PyTorch ile çalışır ve yüklenen görüntüler oturum belleğinde işlenir.

## Kurulum

Komutları depo kökünden çalıştır. Python 3.11 veya üstü ve `uv` gerekli. CPU ortamı için:

```sh
UV_PROJECT_ENVIRONMENT=.venv-cpu uv sync --locked --group demo --inexact
uv pip install --python .venv-cpu/bin/python --index https://download.pytorch.org/whl/cpu \
  'torch==2.12.0+cpu' 'torchvision==0.27.0+cpu'
```

`configs/inference.yaml` yerel lokalizasyon ve hasar checkpoint’lerinin yollarını gösterir. Demo bu ağırlıklarla eşleşen `freeze.json` dosyasını da gerektirir. Checkpoint’leri yerel eğitim komutlarıyla üret. Ağırlıkları yeniden eğittiğinde ID kalibrasyon bölümünde yeni bir `freeze.json` üret ve `--freeze` ile göster. [Veri ve eğitim adımları](yerel-kullanim.md) · [Kalibrasyon komutu](g4.md#komutlar) · [PyTorch CPU paketleri](https://pytorch.org/get-started/previous-versions/)

```sh
.venv-cpu/bin/aeris demo --device cpu --freeze outputs/g4/calibration/freeze.json
```

Terminaldeki `http://127.0.0.1:8501/` adresini aç. CUDA ortamın varsa `UV_PROJECT_ENVIRONMENT=.venv-ml uv sync --locked --group demo --inexact` ile demo bağımlılıklarını ekleyip `.venv-ml/bin/aeris demo --device cuda` çalıştırabilirsin. Port kullanımda ise `--port 8502` gibi boş bir yerel port seç. [CUDA kurulumu](environment.md#pytorch-doğrulaması) · [Streamlit yerel ayarları](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)

## Görüntüleri inceleme

1. Aynı alanı ve piksel ızgarasını kullanan afet öncesi ve sonrası RGB PNG veya JPEG dosyalarını seç. Her dosya 20 MiB ve 4.194.304 piksel sınırına uymalı. Demo biçimi ve eşit boyutu denetler. Coğrafi hizalamayı sen doğrularsın.
2. Hizalama kutusunu işaretle ve **Bina hasarını incele** düğmesine bas. Görüntü çiftini yan yana, bina ve hasar maskelerini afet sonrası görüntünün üstünde görebilirsin. Beyaz kutular incelemeye ayrılan adayları işaretler.
3. **Bina tablosu** sekmesinde aday seç. Afet sonrası kırpımı, dört sınıfın olasılıklarını ve inceleme durumunu gör. İnceleme filtresi yalnızca tabloda gösterilen adayları değiştirir.
4. **JSON, CSV ve PNG maskelerini indir** ile bütün adayları dışa aktar. ZIP içinde `prediction.json`, `buildings.csv`, `localization.png` ve `damage.png` bulunur. Maskelerde 0 arka plandır. Lokalizasyon 1 ile bina pikselini, hasar 1–4 ile dört sınıfı gösterir. Kutularda sağ ve alt piksel sınırı hariçtir.

Sonuçlar görüntüde seçilebilen hasara ilişkin araştırma tahminleridir. Kaçırılan bir bina tabloda yer almaz ve bir tahminin eşik üstünde kalması güvenlik kararı anlamına gelmez. [Model kartı](model-card.md)
