# Sınırlamalar

AERIS VISION, uydu görüntülerinde görünür bina hasarını incelemek için araştırma amaçlı bir prototiptir. Yapısal güvenlik değerlendirmesi ve sahada müdahale kararı için kullanılmamalıdır.

| Gözlem | Sonuçların yorumuna etkisi |
| --- | --- |
| Küçük binalar kaçırılıyor ve bitişik binalar tek adayda birleşebiliyor. | Aday tablosu bütün gerçek binaları kapsamıyor. Görüntüde aday olmaması hasar olmadığı anlamına gelmiyor. |
| Model ağır hasarlı binaları hasarsız tahmin edebiliyor. | Dört sınıfın özellikle düşük F1’li sınıfları ve ağır hasar hata tablosu birlikte incelenmeli. |
| Yaklaşık %80 kapsamaya ayarlanan eşik, ID’de kabul edilen model adaylarının %87,4’ünde, OOD’da %64,8’inde hata verdi. | Aday puanı bir güvenlik kararı için yeterli değil. Yüksek puanlı yanlış tahminler mevcut. |
| Kalibrasyon ve testler farklı afet ve sınıf dağılımlarına sahip. | Olaylar arasındaki farkı sadece görülmemiş bir olay olmasına bağlamak mümkün değil. Az sayıdaki bağımsız grup, genelleme iddiasını sınırlıyor. |
| Bulanıklık ve küçük kaydırmalar sonuçları bozabiliyor. | Görüntülerin hizası ve çekim kalitesi sonuçla birlikte incelenmeli. Geometrik hizalama demoda kullanıcı tarafından doğrulanıyor. |

PyTorch CPU/GPU süreleri bir dizüstünde ve dört seçilmiş görüntü çiftiyle ölçüldü. ONNX karşılaştırması CPU’da belirli doğrulama çiftlerinden alınan bir uyumluluk denemesidir. [Nihai test ve hata galerisi](g4.md) · [Performans ve duyarlılık](performans-ve-duyarlilik.md)
