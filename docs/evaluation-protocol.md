# Değerlendirme protokolü

Tüm deneyler xBD Challenge training set’ten dondurulan sahne bölmesini kullanır. Validation checkpoint seçimi ve keşif deneyleri içindir. Kalibrasyon bölümü sıcaklık ve aday eşiklerini seçmek içindir. İki nihai test bu seçimler bittikten sonra değerlendirilir. Hurricane Matthew eğitimde farklı sahnesi olan ID olayı, Hurricane Michael tümüyle ayrılan OOD olayıdır. [Bölme ve sınıf desteği](g0.md#dondurulan-id-ve-ood-bölmesi)

## İki bina konumu koşulu

- **Gerçek sınırlar.** Hasar ağına etiketli sınır kutularından alınan kırpımlar verilir. Bina başına sınıf F1 ve kalibrasyon, kullanılabilir dört hasar etiketinden birini taşıyan kırpımlarda ölçülür.
- **Model adayları.** Lokalizasyon modelinin bağlı bileşenlerinden kırpım üretilir. Bu koşul hem lokalizasyon hem hasar hatalarını içerir. Her iki koşulda da piksel değerlendirmesi aynı resmî hedef maskelere karşı yapılır.

xView2 toplam skoru `0,3 × lokalizasyon F1 + 0,7 × harmonik hasar F1` biçiminde hesaplanır. Hasar F1 dört sınıfın piksel F1 değerleriyle hesaplanır. Bina düzeyindeki hasar F1 kırpım başına tek etiket kullanan ayrı bir ölçümdür. [Referans xView2 puanlayıcı](https://github.com/DIUx-xView/xView2_scoring/blob/ea0793da6f66a71236f2c4a34536d51beff483ab/xview2_metrics.py)

## Bina eşleştirmesi

Eşleşme `IoU ≥ 0,50` ile ve en yüksek IoU’dan başlayarak bire bir yapılır. Bir aday, en az iki gerçek binanın her birinin alanının yarısından fazlasını kaplıyorsa birleşik olarak sayılır. Ağır hasar tablosu her gerçek ağır hasarlı veya yıkılmış binayı önce birleşik aday, sonra bulunamadı veya tahmin edilen sınıf sırasıyla bir kez sayar. [Eşleştirme testleri](../tests/unit/test_building_evaluation.py)

## Kalibrasyon ve eşik

ID kalibrasyonunda gerçek bina kırpımlarının NLL’si tek bir sıcaklık katsayısıyla en aza indirilir. `max(softmax(logits / T)) ≥ τ` olduğunda tahmin kabul grubuna girer. Gerçek sınır ve aday koşullarında ayrı ayrı %80’e en yakın kapsama seçilir. Eşit uzaklıkta daha yüksek kapsama tercih edilir ve eşit güven puanlı örnekler ayrılmaz. Eşikler ID ve OOD testlerinde sabit tutulur.

Kapsama kabul edilenlerin tüm örneklere oranı, risk ise puanlanabilen kabul grubu içindeki hata oranıdır. Aday koşulunda eşleşmeyen kabul edilmiş aday hata sayılır. Sınıfsız binayla eşleşen aday kapsamada kalır ve hasar riski paydasından çıkar. Kaçırılan gerçek binalar aday kapsaması dışında ayrıca raporlanır. Ham ve kalibre ECE, 15 eşit genişlikli kutuda ve NLL ile birlikte ölçülür. [Dondurulan ayarlar ve sonuçlar](g4.md)

ID’de iki, OOD’da bir bağımsız sahne grubu olduğu için sahne bootstrap güven aralığı verilmedi. Ek deneylerde validation kullanıldı. [Siamese](siamese-e1.md) · [Görüntü bozulmaları](performans-ve-duyarlilik.md)
