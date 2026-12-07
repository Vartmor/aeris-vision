# Aeris Vision v0.1.0

İlk portföy sürümü, hizalı afet öncesi ve sonrası RGB görüntülerden bina adaylarını ve dört görünür hasar sınıfını tahmin eder. CPU çıkarımı ve Streamlit demosu yerelde çalışır. Demo, sabit güven eşiğinin altında kalan adayları işaretler ve JSON, CSV ile PNG maskelerini dışa aktarır.

- Dondurulan model Hurricane Matthew’da 223, eğitimden ayrılan Hurricane Michael’da 343 görüntüyle değerlendirildi. Gerçek bina sınırlarıyla sabit eşik sırasıyla %79,3 ve %82,9 kapsama verdi. Kabul edilenlerde hata sırasıyla %74,9 ve %40,6 oldu. [Deney sonuçları ve hata dökümü](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/g4.md)
- CPU ve GPU gecikmesi, bulanıklık, JPEG, kaydırma ve iki zamanlı giriş deneyleri kaydedildi. ONNX CPU karşılaştırmasında dört doğrulama çiftinde maskeler ve inceleme kararları birebir eşleşti. PyTorch sürümün çıkarım motorudur. [Performans raporu](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/performans-ve-duyarlilik.md) · [ONNX raporu](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/onnx.md)
- Yayın dosyalarında Python wheel, kaynak paketi, 100 saniyelik demo videosu ve SHA-256 listesi bulunur. Demo ve eğitimi yerelde çalıştırmak için gerekli veri, ağırlık ve kalibrasyon adımları kılavuzda. Videodaki Narrowsburg sahnesi, arayüzü göstermek için iki kez yüklenen bir USDA NAIP görüntüsüdür. [Yerel kurulum](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/demo.md) · [Görsel kaynakları](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/site/README.md#görseller)

Özgün kaynak kodu MIT lisansıyla yayımlanır. xBD veri paketi, eğitilmiş ağırlıklar ve ONNX ağırlıkları yerel çalışma dizinlerinde tutulur. Tahminler yalnızca görüntülerde görünür hasar göstergeleri içindir. [Lisans ve üçüncü taraf kaynakları](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/sources.md) · [Sınırlamalar](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/limitations.md)

[Sürüm doğrulaması](https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/m1.md) · [Proje günlüğü](https://vartmor.github.io/aeris-vision/)
