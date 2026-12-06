<picture>
  <source media="(prefers-color-scheme: dark)" srcset="site/public/brand/horizontal-reversed.svg">
  <img src="site/public/brand/horizontal.svg" alt="AERIS VISION" width="320">
</picture>

Afet sonrası bina hasarını uydu görüntülerinden incelemek için geliştirdiğim bir bilgisayarlı görü projesi. U-Net afet öncesi görüntüde bina adaylarını buluyor. ResNet18, adayların afet sonrası kırpımlarında dört hasar sınıfı için puan üretiyor.

[Proje günlüğü](https://vartmor.github.io/aeris-vision/) · [Yerel demo](docs/demo.md) · [Model kartı](docs/model-card.md) · [Veri kartı](docs/data-card.md) · [Kurulum ve kullanım](docs/yerel-kullanim.md)

## Güven eşiği deneyi

233 görüntülük kalibrasyon bölümünde iki güven eşiği seçtim. Dondurduğum eşikleri Hurricane Matthew’dan 223 görüntüde ve eğitimden tamamen ayırdığım Hurricane Michael’dan 343 görüntüde denedim. Kapsama, incelemeye ayırmadan kabul ettiğim tahminlerin oranı.

| Test | Bina lokalizasyon F1 | Aday hasar F1 | Gerçek sınır hasar F1 |
| --- | ---: | ---: | ---: |
| ID · Hurricane Matthew | 0,6360 | 0,0693 | 0,1357 |
| OOD · Hurricane Michael | 0,7584 | 0,1126 | 0,1611 |

Hasar F1 değerleri dört sınıfın harmonik piksel skorudur.

| Bina sınırları | Matthew kapsama | Matthew kabul edilenlerde hata | Michael kapsama | Michael kabul edilenlerde hata |
| --- | ---: | ---: | ---: | ---: |
| Gerçek sınırlar | %79,3 | %74,9 | %82,9 | %40,6 |
| Modelin bulduğu sınırlar | %77,9 | %87,4 | %81,1 | %64,8 |

Sabit eşikler iki testte de yaklaşık %80 kapsama sağladı. Kabul edilen tahminlerde hata yüksek kaldı. Sıcaklık ölçeklemesinden sonra her iki testte de ECE ve NLL yükseldi. [Deney yöntemi ve bina hata dökümü](docs/g4.md)

![Gerçek bina sınırlarıyla kapsama ve hata eğrileri. Sabit eşikte Matthew’da %79,3 kapsama ve %74,9 hata, Michael’da %82,9 kapsama ve %40,6 hata.](site/public/media/gunluk/06-gercek-bina-sinirlari.png)

## Deney görselleri

<!-- journal-gallery:start -->
<table>
<tr>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/09-yerel-demo.png"><img src="site/public/media/gunluk/09-yerel-demo.png" alt="Yerel demo ekranında afet öncesi ve sonrası için iki dosya alanı, hizalama onayı ve inceleme düğmesi." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=9">9. Hasar tahminlerini yerel demoda açtım</a>
  <br>Görüntü yüklemeden önce yerel demo böyle görünüyor.
</td>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/09-inceleme-sayimi.png"><img src="site/public/media/gunluk/09-inceleme-sayimi.png" alt="Tahmin edilen sınıflarda hasarsız 78 adayın 4’ü, hafif hasarlı 2 adayın 2’si, ağır hasarlı 4 adayın 3’ü ve yıkılmış 13 adayın 3’ü incelemeye ayrıldı." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=9">9. Hasar tahminlerini yerel demoda açtım</a>
  <br>Tek görüntü çiftinden çıkan 97 adayın tahmin edilen sınıfı ve inceleme durumu.
</td>
</tr>
<tr>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/08-siamese-f1.png"><img src="site/public/media/gunluk/08-siamese-f1.png" alt="Harmonik F1, 2026 tohumunda post/post 0,07585 ve pre/post 0,07216. 2027 tohumunda post/post 0,09766 ve pre/post 0,09764." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=8">8. Afet öncesi görüntüyü de kullanarak eğittim</a>
  <br>Her koşunun beş eğitim turu içindeki en yüksek doğrulama skoru.
</td>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/08-agir-hasar-f1.png"><img src="site/public/media/gunluk/08-agir-hasar-f1.png" alt="Ağır hasar F1 değeri 2026’da post/post 0,2996 ve pre/post 0,2337. 2027’de post/post 0,2653 ve pre/post 0,1564." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=8">8. Afet öncesi görüntüyü de kullanarak eğittim</a>
  <br>1.245 ağır hasar etiketli bina içeren doğrulama sahnesindeki sınıf skoru.
</td>
</tr>
</table>
<!-- journal-gallery:end -->

## Çalıştırma

Python 3.11 veya üzeri ve `uv` ile veri indirmeden aşağıdaki kontrolleri çalıştırabilirsin.

```sh
uv sync --locked
uv run --locked aeris --help
uv run --locked pytest
```

Veriyi hazırlama, modelleri eğitme ve kalibrasyon komutları yerel kullanım rehberinde. xBD verisini kendi hesabınla edinip `data/` altında tutabilirsin. [Yerel kullanım](docs/yerel-kullanim.md) · [xView2 veri koşulları](https://xview2.org/terms)

Site için Node.js 24 kullan.

```sh
cd site
npm ci
npm run dev
```

Yazılar ve görseller `site/src/content/journal.ts` üzerinden güncellenir. Site galerisi aynı kayıttan üretilir. README önizlemelerini yenilemek için `site/` dizininde `npm run readme:gallery` çalıştır. [Site ve yayın ayarları](site/README.md)
