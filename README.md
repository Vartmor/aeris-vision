<picture>
  <source media="(prefers-color-scheme: dark)" srcset="site/public/brand/horizontal-reversed.svg">
  <img src="site/public/brand/horizontal.svg" alt="AERIS VISION" width="320">
</picture>

Afet sonrası bina hasarını uydu görüntülerinden incelemek için geliştirdiğim bir bilgisayarlı görü projesi. U-Net afet öncesi görüntüde bina adaylarını buluyor. ResNet18, adayların afet sonrası kırpımlarında dört hasar sınıfı için puan üretiyor.

[100 saniyelik demo videosu](https://github.com/Vartmor/aeris-vision/releases/download/v0.1.0/aeris-vision-v0.1.0-demo.mp4) · [Projeyi bitirirken](https://vartmor.github.io/aeris-vision/gunluk/projeyi-bitirirken/) · [v0.1.0 sürüm dosyaları](https://github.com/Vartmor/aeris-vision/releases/tag/v0.1.0)

- **Yerelde denemek için** CPU kurulumunu yap ve eğitimde üretilen iki checkpoint ile eşleşen kalibrasyon dosyasını hazırla. Demo, bina adaylarını, maskeleri ve inceleme kararlarını gösterir. [Yerel demo ve kurulum](docs/demo.md)
- **Deneyi incelemek için** sabit eşiğin iki kasırgada nasıl davrandığına ve modelin hangi binaları kaçırdığına bak. [Deney raporu](docs/g4.md) · [Model kartı](docs/model-card.md) · [Veri kartı](docs/data-card.md)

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
  <a href="site/public/media/gunluk/11-esik-sonucu.png"><img src="site/public/media/gunluk/11-esik-sonucu.png" alt="Model adaylarında tüm adaylar ve eşik üstü hata oranları Matthew’da yüzde 88,3 ve 87,4, Michael’da yüzde 69,1 ve 64,8. Eşikte kapsama yüzde 77,9 ve 81,1." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=11">11. Projeyi kapatırken ölçümlere tekrar baktım</a>
  <br>Hata oranını iki kez hesapladım. Önce puanlayabildiğim tüm adaylarda, sonra bu adaylardan eşiği karşılayanlarda.
</td>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/11-demo-maskesi.webp"><img src="site/public/media/gunluk/11-demo-maskesi.webp" alt="Narrowsburg hava fotoğrafı üzerinde modelin renkli bina maskeleri ve incelemeye ayırdığı adayların beyaz kutuları." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=11">11. Projeyi kapatırken ölçümlere tekrar baktım</a>
  <br>Demo için aynı Narrowsburg hava fotoğrafını iki girişe yükledim. Renkler model tahminlerini gösteriyor. Fotoğraf USDA NAIP kaynaklı.
</td>
</tr>
<tr>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/10-onnx-gecikmesi.png"><img src="site/public/media/gunluk/10-onnx-gecikmesi.png" alt="PyTorch CPU p50 1.032,7 ve p95 2.554,0 ms. ONNX Runtime CPU p50 621,0 ve p95 1.585,9 ms." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=10">10. İlk sürümü temiz ortamda çalıştırdım</a>
  <br>Aynı dört görüntü çifti, iki motorda dörder CPU iş parçacığı ve motor başına 200 ölçüm.
</td>
<td width="50%" valign="top">
  <a href="site/public/media/gunluk/10-ce-f1.png"><img src="site/public/media/gunluk/10-ce-f1.png" alt="İki eğitim tohumunda ağırlıklı ve düz çapraz entropi için doğrulama harmonik F1 değerleri." width="480"></a>
  <br><a href="https://vartmor.github.io/aeris-vision/galeri/?yazi=10">10. İlk sürümü temiz ortamda çalıştırdım</a>
  <br>Her tohumda beş eğitim turundan seçilen checkpoint’lerin harmonik F1 kıyası.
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

[Mimari](docs/architecture.md) · [Değerlendirme protokolü](docs/evaluation-protocol.md) · [Sınırlamalar](docs/limitations.md) · [Sürüm doğrulaması](docs/m1.md)

Site için Node.js 24 kullan.

```sh
cd site
npm ci
npm run dev
```

Yazılar ve görseller `site/src/content/journal.ts` üzerinden güncellenir. Site galerisi aynı kayıttan üretilir. README önizlemelerini yenilemek için `site/` dizininde `npm run readme:gallery` çalıştır. [Site ve yayın ayarları](site/README.md)

## Lisans ve kaynaklar

Projeye ait özgün kaynak kodu MIT lisansıyla yayımlanır. xBD verisi ve görüntüleri, model ağırlıkları, üçüncü taraf içerik ve marka görselleri kendi kullanım koşullarına tabidir. [MIT lisansı](LICENSE) · [Veri ve üçüncü taraf kaynakları](docs/sources.md)
