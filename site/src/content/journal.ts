type Figure = {
  file: string;
  alt: string;
  caption: string;
  size?: { width: number; height: number };
};

type Section = {
  title: string;
  paragraphs: string[];
  figure?: Figure;
  code?: string;
  links?: { label: string; url: string }[];
};

export type Entry = {
  number: number;
  slug: string;
  title: string;
  intro: string;
  sections: Section[];
};

export const journal: Entry[] = [
  {
    number: 11,
    slug: 'projeyi-bitirirken',
    title: 'Projeyi kapatırken ölçümlere tekrar baktım',
    intro: 'İki uydu görüntüsünden bina adayı çıkaran bir sistem kurdum. Projeyi kapatırken, inceleme eşiğinin hangi hataları azalttığına ve hangilerine ulaşamadığına tekrar baktım.',
    sections: [
      {
        title: 'İlk başta neyi merak ettim?',
        paragraphs: [
          'Afet öncesi görüntüde binaları bulup afet sonrası görüntüde her birinin görünür hasarını sınıflandırmak istedim. Bir adayın güven puanı düşükse onu incelemeye ayırdım. Sonra bir veri bölümünde seçtiğim bu eşiği, modelin eğitimde hiç görmediği bir afette de denedim.',
          'Bir modelin bulduğu bina sınırı yanlışsa hasar sınıflandırıcısı da yanlış bölgeye bakabiliyor. Bunun etkisini görmek için deneyleri iki şekilde koştum. Birinde gerçek bina sınırlarını verdim, diğerinde modelin bulduğu adayları kullandım.',
        ],
      },
      {
        title: 'Eşik hataları ne kadar azalttı?',
        paragraphs: [
          'Modelin bulduğu adaylarda Hurricane Matthew’da eşik uygulanmadan önce hata oranı %88,3, eşiği karşılayanlarda %87,4 çıktı. Hurricane Michael’da bu oranlar %69,1 ve %64,8 oldu. Bu eşikle iki olayda da adayların yaklaşık beşte dördünü incelemeye ayırmadan kabul ettim.',
          'Burada eşleşmeyen adayı hata saydım. Hasar etiketi olmayan bir binayla eşleşen adayın sınıfını puanlamadım. İki olayın sınıf dağılımları farklı olduğu için aralarındaki farkı tek başına olayın eğitimde görülüp görülmediğine bağlayamıyorum.',
        ],
        figure: {
          file: '11-esik-sonucu.png',
          alt: 'Model adaylarında tüm adaylar ve eşik üstü hata oranları Matthew’da yüzde 88,3 ve 87,4, Michael’da yüzde 69,1 ve 64,8. Eşikte kapsama yüzde 77,9 ve 81,1.',
          caption: 'Hata oranını iki kez hesapladım. Önce puanlayabildiğim tüm adaylarda, sonra bu adaylardan eşiği karşılayanlarda.',
          size: { width: 1224, height: 720 },
        },
      },
      {
        title: 'Hangi hatalar tablonun dışında kaldı?',
        paragraphs: [
          'Model bir binayı kaçırınca o bina aday tablosuna hiç gelmiyor. Eşik yalnızca üretilen adayları incelemeye ayırabiliyor. Bu yüzden kaçırılan ve tek adayda birleşen binaları ayrı saydım. Yüksek güvenle yanlış sınıf verilen örnekleri de hata galerisinde topladım.',
          'Bu çalışmada öğrendiğim şey, modelin kaç tahminini kabul ettiğimi ve kabul ettiklerimin kaçında yanıldığını birlikte okumak oldu. Sonuçları uydu görüntüsünde görünür hasar üzerine bir araştırma olarak kullanıyorum.',
        ],
        links: [
          { label: 'İki kasırgadaki eşik deneyi', url: 'https://vartmor.github.io/aeris-vision/gunluk/guven-esigi/' },
          { label: 'Bina hata sayımları', url: 'https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/g4.md' },
        ],
      },
      {
        title: 'İlk sürümü nerede bıraktım?',
        paragraphs: [
          'Aeris Vision’ı v0.1.0 olarak yayımladım. Videoda görüntüleri yükleme, maskeleri açma ve bir adayın tahminini inceleme adımlarını gösterdim. Yerelde çalıştırmak için gereken ağırlıkları ve kalibrasyon dosyasını nasıl hazırladığımı kurulum rehberine yazdım.',
        ],
        figure: {
          file: '11-demo-maskesi.webp',
          alt: 'Narrowsburg hava fotoğrafı üzerinde modelin renkli bina maskeleri ve incelemeye ayırdığı adayların beyaz kutuları.',
          caption: 'Demo için aynı Narrowsburg hava fotoğrafını iki girişe yükledim. Renkler model tahminlerini gösteriyor. Fotoğraf USDA NAIP kaynaklı.',
          size: { width: 1448, height: 1086 },
        },
        links: [
          { label: '100 saniyelik demo videosu', url: 'https://github.com/Vartmor/aeris-vision/releases/download/v0.1.0/aeris-vision-v0.1.0-demo.mp4' },
          { label: 'v0.1.0 sürüm dosyaları', url: 'https://github.com/Vartmor/aeris-vision/releases/tag/v0.1.0' },
          { label: 'Yerel demo ve kurulum', url: 'https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/demo.md' },
        ],
      },
    ],
  },
  {
    number: 10,
    slug: 'ilk-surum',
    title: 'İlk sürümü temiz ortamda çalıştırdım',
    intro: 'Aeris Vision’ın ilk Python paketini kurdum, komut satırıyla demoyu karşılaştırdım ve CPU’da iki çıkarım motoru denedim.',
    sections: [
      {
        title: 'Paketi proje klasörünün dışında denedim',
        paragraphs: [
          'Python 3.13 ile yeni bir ortam oluşturdum. Hazırladığım wheel’i bu ortama kurdum ve projeyi ayrı bir çalışma klasöründen açtım. Çıkarım için iki RGB görüntü, yerel ağırlıklar ve daha önce sabitlediğim kalibrasyon dosyası yeterli oldu.',
          'Aynı çiftte komut satırı ve demo 97 aday üretti, 12 adayı incelemeye ayırdı. Tarayıcıdan indirdiğim tahmin dosyası ve iki maske komut satırı çıktısıyla eşleşti.',
        ],
      },
      {
        title: 'ONNX ile aynı çıktıyı alabildim mi?',
        paragraphs: [
          'İki ağı ONNX’e aktardım. Önceki hız ölçümünde kullandığım dört görüntü çiftini aynı CPU’da tekrar çalıştırdım. İki motorun bina ve hasar maskelerinde piksel farkı çıkmadı. 152 bina adayının sınıfı ve inceleme kararı eşleşti.',
          'Motor başına 200 ölçümde ortanca süre PyTorch’ta 1.032,7 ms, ONNX Runtime’da 621,0 ms oldu. Ön işleme, iki ağ ve sonuçları hazırlama süreye dâhil. Bu sayıların kapsamı dört doğrulama çifti ve kullandığım dizüstüyle sınırlı.',
        ],
        figure: {
          file: '10-onnx-gecikmesi.png',
          alt: 'PyTorch CPU p50 1.032,7 ve p95 2.554,0 ms. ONNX Runtime CPU p50 621,0 ve p95 1.585,9 ms.',
          caption: 'Aynı dört görüntü çifti, iki motorda dörder CPU iş parçacığı ve motor başına 200 ölçüm.',
          size: { width: 1224, height: 720 },
        },
      },
      {
        title: 'Hasar sınıflarına ağırlık vermeyi tekrar denedim',
        paragraphs: [
          'Aynı ResNet18’de düz ve ağırlıklı çapraz entropiyi iki başlangıç tohumunda karşılaştırdım. Her tohumda iki koşu aynı eğitim kırpımlarını kullandı. Dördünü de Hurricane Florence’ın aynı 5.508 bina kırpımında ölçtüm.',
          'Düz çapraz entropiyle doğrulama harmonik F1’i ilk tekrarda 0,0769’dan 0,0824’e, ikincisinde 0,0934’ten 0,1138’e çıktı. Ağır hasar F1’i iki tekrarda da yükseldi, yıkılmış bina F1’i düştü. Bu kıyas checkpoint seçtiğim tek doğrulama sahnesine ait.',
        ],
        figure: {
          file: '10-ce-f1.png',
          alt: 'İki eğitim tohumunda ağırlıklı ve düz çapraz entropi için doğrulama harmonik F1 değerleri.',
          caption: 'Her tohumda beş eğitim turundan seçilen checkpoint’lerin harmonik F1 kıyası.',
          size: { width: 1224, height: 720 },
        },
      },
      {
        title: 'Sürüm dosyalarını nasıl hazırladım?',
        paragraphs: [
          'GitHub sürümüne Python paketini, kaynak arşivini ve kısa demo videosunu ekledim. Videoda arayüzü göstermek için Narrowsburg’dan aynı USDA NAIP görüntüsünü iki girişe verdim. Kasırga sonuçları bölümünde xBD deneylerinin toplu ölçümlerini gösterdim.',
          'Modelin kaçırdığı bina aday tablosunda görünmüyor. Güven eşiği yüksek hata oranlarını ortadan kaldırmadı. Görüntülerde seçilebilen hasarı araştırmak, bu projenin kullanım sınırı.',
        ],
        links: [
          { label: 'v0.1.0 ve sürüm dosyaları', url: 'https://github.com/Vartmor/aeris-vision/releases/tag/v0.1.0' },
          { label: 'Kısa demo videosu', url: 'https://github.com/Vartmor/aeris-vision/releases/download/v0.1.0/aeris-vision-v0.1.0-demo.mp4' },
          { label: 'ONNX deney kaydı', url: 'https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/onnx.md' },
          { label: 'Kayıp fonksiyonu kıyası', url: 'https://github.com/Vartmor/aeris-vision/blob/v0.1.0/docs/e2.md' },
        ],
      },
    ],
  },
  {
    number: 9,
    slug: 'yerel-demo',
    title: 'Hasar tahminlerini yerel demoda açtım',
    intro: 'İki uydu görüntüsünü yükleyip bina maskelerini, modelin hasar tahminlerini ve incelemeye ayrılan adayları görebildiğim bir arayüz yaptım.',
    sections: [
      {
        title: 'İki görüntüyle başladım',
        paragraphs: [
          'Arayüzü Streamlit’le kurdum. İlk kutuya afet öncesi, ikincisine afet sonrası görüntüyü yükledim. Kod, dosyaların RGB ve aynı boyutta olduğunu kontrol ediyor. İki görüntünün aynı alanı aynı piksel ızgarasında gösterdiğini ben doğruluyorum.',
          'Komut satırında kullandığım iki modeli arayüze bağladım. Afet öncesi görüntüden bina adaylarını çıkardım. Bu adayların afet sonrası kırpımlarını dört hasar sınıfında puanladım. Görüntüler ve çıkarım yerel bilgisayarda kaldı.',
        ],
        figure: {
          file: '09-yerel-demo.png',
          alt: 'Yerel demo ekranında afet öncesi ve sonrası için iki dosya alanı, hizalama onayı ve inceleme düğmesi.',
          caption: 'Görüntü yüklemeden önce yerel demo böyle görünüyor.',
          size: { width: 1350, height: 747 },
        },
      },
      {
        title: 'Hangi adaylar incelemeye ayrıldı?',
        paragraphs: [
          'Güven puanı sabitlediğim 0,469238 eşiğinin altına düşen adaylara maskede beyaz kutu çizdim. Bina tablosundan bir adayı seçince afet sonrası kırpımını, dört sınıfın puanını ve inceleme durumunu görebiliyorum.',
          'Hurricane Florence’dan bir görüntü çiftini arayüzde denedim. Model 97 bina adayı üretti ve 12’sini incelemeye ayırdı. Aynı çifti komut satırında da çalıştırıp arayüzün indirdiği JSON ve iki maskeyle karşılaştırdım. CSV’yi aday tablosunu açabilmek için ekledim.',
        ],
        figure: {
          file: '09-inceleme-sayimi.png',
          alt: 'Tahmin edilen sınıflarda hasarsız 78 adayın 4’ü, hafif hasarlı 2 adayın 2’si, ağır hasarlı 4 adayın 3’ü ve yıkılmış 13 adayın 3’ü incelemeye ayrıldı.',
          caption: 'Tek görüntü çiftinden çıkan 97 adayın tahmin edilen sınıfı ve inceleme durumu.',
          size: { width: 1224, height: 720 },
        },
      },
      {
        title: 'Sonuçları nasıl belgeledim?',
        paragraphs: [
          'Model kartına eğitim ayarlarını, sabit eşiği ve kasırga testlerindeki sonuçları yazdım. Veri kartında kullandığım xBD paketini ve sahneleri nasıl böldüğümü anlattım.',
          'Modelin bulamadığı binalar tabloda görünmüyor. Eşik üstünde kalması da bir tahminin doğru olduğunu garanti etmiyor. Bu yüzden arayüzü görünür hasar tahminlerini incelemek için kullanıyorum.',
        ],
        links: [
          { label: 'Yerel demo kurulumu', url: 'https://github.com/Vartmor/aeris-vision/blob/main/docs/demo.md' },
          { label: 'Model kartı', url: 'https://github.com/Vartmor/aeris-vision/blob/main/docs/model-card.md' },
          { label: 'Veri kartı', url: 'https://github.com/Vartmor/aeris-vision/blob/main/docs/data-card.md' },
        ],
      },
    ],
  },
  {
    number: 8,
    slug: 'afet-oncesi-goruntu',
    title: 'Afet öncesi görüntüyü de kullanarak eğittim',
    intro: 'Afet öncesi görüntünün hasar sınıflandırmasına katkısını ölçtüm. İki eğitim tekrarında da harmonik F1 artmadı.',
    sections: [
      {
        title: 'İki koşuyu nasıl eşitledim?',
        paragraphs: [
          'Aynı ResNet18’i iki görüntüyü işlemek için kullandım. Bu mimariye Siamese deniyor. İlk koşuda afet sonrası bina kırpımını iki kez verdim (post/post). İkincisinde aynı koordinatların afet öncesi ve sonrası kırpımlarını verdim (pre/post). Sınıflandırma katmanı iki görüntünün özelliklerini ve aralarındaki farkı birlikte aldı.',
          'Her sınıftan 3.000 bina seçtim. Aynı 12.000 kırpımı her koşuda beş tur kullandım. Karşılaştırmayı iki başlangıç tohumuyla tekrarladım ve her tohumda iki modeli aynı ağırlıklarla başlattım.',
        ],
      },
      {
        title: 'Harmonik F1 değişti mi?',
        paragraphs: [
          'Hurricane Florence’tan 5.508 etiketli bina kırpımıyla ölçtüm. Dört hasar sınıfının F1 değerlerini harmonik ortalamayla birleştirdim. Bir sınıfta F1 çok düşükse bu ortalama da düşüyor.',
          'İlk tohumda en iyi skorlar post/post ile 0,07585, pre/post ile 0,07216 çıktı. İkinci tohumda 0,09766 ve 0,09764’ü ölçtüm. İkinci fark yaklaşık 0,00002. Bu değerler, her koşunun en iyi eğitim turunu seçtiğim aynı doğrulama sahnesine ait.',
        ],
        figure: {
          file: '08-siamese-f1.png',
          alt: 'Harmonik F1, 2026 tohumunda post/post 0,07585 ve pre/post 0,07216. 2027 tohumunda post/post 0,09766 ve pre/post 0,09764.',
          caption: 'Her koşunun beş eğitim turu içindeki en yüksek doğrulama skoru.',
          size: { width: 1247, height: 696 },
        },
      },
      {
        title: 'Ağır hasar sınıfında ne oldu?',
        paragraphs: [
          'Afet öncesi görüntüyü eklediğimde ağır hasar sınıfının F1’i ilk tohumda 0,2996’dan 0,2337’ye, ikincisinde 0,2653’ten 0,1564’e düştü. Hasarsız ve hafif hasarlı sınıfların F1’i ise iki tekrarda da yükseldi. Sınıf skorlarının aritmetik ortalaması bir tekrarda yükseldi, diğerinde düştü.',
          'Bu deneyde tek bir doğrulama sahnesi ve sınıf başına 3.000 eğitim örneği kullandım. Sonuç, başka afetlerde veya farklı eğitim koşullarında afet öncesi görüntünün katkısını ölçmüyor.',
        ],
        figure: {
          file: '08-agir-hasar-f1.png',
          alt: 'Ağır hasar F1 değeri 2026’da post/post 0,2996 ve pre/post 0,2337. 2027’de post/post 0,2653 ve pre/post 0,1564.',
          caption: '1.245 ağır hasar etiketli bina içeren doğrulama sahnesindeki sınıf skoru.',
          size: { width: 1224, height: 720 },
        },
      },
    ],
  },
  {
    number: 7,
    slug: 'hiz-ve-goruntu-kalitesi',
    title: 'Modelin hızını ve görüntüye duyarlılığını ölçtüm',
    intro: 'Dondurduğum modeli CPU ve GPU’da çalıştırdım. Sonra 64 doğrulama görüntüsünde bulanıklık, JPEG sıkıştırması ve kaydırma denedim.',
    sections: [
      {
        title: 'Bir görüntü çifti ne kadar sürdü?',
        paragraphs: [
          'Farklı bina yoğunluklarından dört adet 1.024 × 1.024 görüntü çifti seçtim. Modeli ve görüntüleri belleğe aldıktan sonra her cihazda 20 ısınma ve 200 ölçüm yaptım. Süreye bina maskesi, aday çıkarma, hasar sınıflandırması ve inceleme kararı dâhil.',
          'Ryzen 7 6800H’de ortanca süre 1.001,9 ms, RTX 3050 Ti dizüstü GPU’sunda 79,6 ms oldu. Ölçümlerin yüzde 95’inin altında kaldığı süre CPU’da 2.475,8 ms, GPU’da 200,5 ms çıktı. PyTorch GPU’da en fazla 154 MiB bellek rezerve etti.',
        ],
        figure: {
          file: '07-cpu-gpu-gecikmesi.png',
          alt: 'GPU p50 79,6 ve p95 200,5 milisaniye. CPU p50 1.001,9 ve p95 2.475,8 milisaniye.',
          caption: 'Her cihaz 200 kez aynı dört çifti sırayla işledi. GPU’da FP16 karma hassasiyet, CPU’da FP32 kullandım.',
          size: { width: 1224, height: 720 },
        },
      },
      {
        title: 'Bulanıklık ve sıkıştırma bina maskesini nasıl etkiledi?',
        paragraphs: [
          'Hurricane Florence doğrulama sahnesinden seçtiğim 64 örneğin iki görüntüsüne de üç düzeyde Gauss bulanıklığı ve üç düzeyde JPEG sıkıştırması uyguladım. Temiz görüntülerde lokalizasyon F1’i 0,8075’ti. Gauss yarıçapı 3 piksele çıktığında 0,0645’e, JPEG kalitesi 25’e indiğinde 0,7685’e düştü.',
        ],
        figure: {
          file: '07-bulaniklik-ve-jpeg.png',
          alt: 'Lokalizasyon F1 temiz görüntüde 0,8075, 3 piksel yarıçaplı Gauss bulanıklığında 0,0645 ve JPEG 25’te 0,7685.',
          caption: 'Bütün koşullarda aynı 64 görüntüyü ve her kenardan 8 piksel çıkarılmış aynı alanı puanladım.',
          size: { width: 1224, height: 720 },
        },
      },
      {
        title: 'Görüntüler birbirine oturmazsa ne oldu?',
        paragraphs: [
          'Yalnızca afet sonrası görüntüyü sağa, sola, yukarı ve aşağı 2, 4 ve 8 piksel kaydırdım. Bina sınırları afet öncesi görüntüden geldiği için bu koşuda lokalizasyon skoru sabit kaldı. Hasar sınıflandırıcısı farklı pikselleri gördü. Üç kaydırmada harmonik piksel hasar F1’i sıfıra yaklaştı. Bir adayda afet sonrası görüntüyü 2 piksel sola kaydırınca tahmin hasarsızdan yıkılmışa döndü.',
          'Temiz örneklerde hasar F1’i 0,0128’di ve alt kümede hafif hasarlı yalnızca 13 bina vardı. Bu yüzden küçük skor farklarını yorumlamak zor. Temiz koşul dâhil 19 koşunun tamamını aynı görüntülerde ölçtüm.',
        ],
      },
    ],
  },
  {
    number: 6,
    slug: 'guven-esigi',
    title: 'Güven eşiğini iki kasırgada denedim',
    intro: 'Hangi tahminleri incelemeye ayıracağımı 233 görüntüyle belirledim. Aynı eşikleri iki kasırgada denediğimde kabul edilen tahminlerdeki hata oranı değişti.',
    sections: [
      {
        title: 'Eşikleri nasıl seçtim?',
        paragraphs: [
          'Midwest Flooding’den ayırdığım 233 görüntüde, geçerli hasar etiketi olan 3.302 binanın kırpımını kullandım. Ağırlıkları yeniden eğitmeden modelin ham puanlarına sıcaklık ölçekleme uyguladım. Sıcaklık 0,9793 çıktı. Bu işlem olasılık değerlerini değiştirdi, her binanın seçilen hasar sınıfı aynı kaldı.',
          'Kalibrasyon verisinde tahminlerin yaklaşık yüzde 80’ini otomatik kabul edip kalanını incelemeye ayırmak istedim. Gerçek bina sınırlarıyla 0,4772, modelin bulduğu adaylarla 0,4692 güven eşiğini seçtim. Her iki eşiği de test görüntülerini çalıştırmadan önce sabitledim.',
        ],
      },
      {
        title: 'Gerçek bina sınırlarıyla ne gördüm?',
        paragraphs: [
          'İlk testte Hurricane Matthew’dan 223 görüntü kullandım. Bu olayın farklı bir sahnesi eğitimde vardı. İkinci testte ise eğitimden tamamen ayırdığım Hurricane Michael’ın 343 görüntüsünü kullandım. Grafiklerde Matthew’u ID, Michael’ı OOD olarak gösterdim.',
          'Gerçek bina sınırlarını verdiğimde, aynı eşik Matthew’da örneklerin yüzde 79,3’ünü, Michael’da yüzde 82,9’unu kabul etti. Kabul ettiklerimin sırasıyla yüzde 74,9’u ve yüzde 40,6’sı hatalıydı. Bütün örnekleri kabul etseydim hata oranları yüzde 75,0 ve yüzde 44,7 olacaktı.',
        ],
        figure: {
          file: '06-gercek-bina-sinirlari.png',
          alt: 'Gerçek bina sınırlarıyla sabit eşikte Matthew’da yüzde 79,3 kapsama ve yüzde 74,9 hata, Michael’da yüzde 82,9 kapsama ve yüzde 40,6 hata.',
          caption: 'Her noktada kabul ettiğim bina oranı ve kabul edilenlerdeki hata görülüyor. İki işaret, testlerden önce seçtiğim aynı eşiği gösteriyor.',
          size: { width: 1230, height: 720 },
        },
      },
      {
        title: 'Bina sınırlarını model bulunca ne oldu?',
        paragraphs: [
          'Bu kez gerçek bina sınırlarını sınıflandırıcıya vermedim. İlk ağın bulduğu adayları kullandım. Matthew’da adayların yüzde 77,9’unu, Michael’da yüzde 81,1’ini kabul ettim. Puanlayabildiğim kabul edilmiş adayların hata oranı yüzde 87,4 ve yüzde 64,8 oldu.',
          'Gerçek bir binayla eşleşmeyen adayı hata saydım. Hasar etiketi bulunmayan bir binayla eşleşen adayın sınıfını puanlamadım. Hiçbir adayla eşleşmeyen gerçek binaları ayrıca saydım. Matthew’da bu oran yüzde 79,9, Michael’da yüzde 43,4 çıktı.',
        ],
        figure: {
          file: '06-modelin-bina-adaylari.png',
          alt: 'Modelin bulduğu adaylarda sabit eşikte Matthew’da yüzde 77,9 kapsama ve yüzde 87,4 hata, Michael’da yüzde 81,1 kapsama ve yüzde 64,8 hata.',
          caption: 'Kapsama hesabına modelin ürettiği bütün adaylar girdi. İşaretler, adaylar için ayrı seçtiğim sabit eşiği gösteriyor.',
          size: { width: 1230, height: 720 },
        },
      },
      {
        title: 'Kalibrasyon testte neye yaradı?',
        paragraphs: [
          'Modelin söylediği güven ile gerçekleşen doğruluk arasındaki farkı ECE ile ölçtüm. Gerçek sınıfa düşük olasılık verildiğinde artan NLL’yi de hesapladım. Kalibrasyon verisinde ikisi de biraz düştü. Testlerde ikisi de yükseldi. Örneğin ECE, Matthew’da 0,4304’ten 0,4353’e, Michael’da 0,1461’den 0,1511’e çıktı.',
          'Michael’daki daha düşük hatayı tek başına yeni afete bağlayamam. Matthew’daki bina kırpımlarının çoğu hafif hasarlı, Michael’dakilerin çoğu hasarsızdı. İki testte sırasıyla iki ve bir bağımsız sahne grubum olduğu için güven aralığı raporlamadım. Bu iki koşuda her beş tahminden yaklaşık dördünü kabul etmek mümkün oldu, ama kabul edilenlerdeki hata oranları yüksek kaldı.',
        ],
      },
    ],
  },
  {
    number: 5,
    slug: 'm0-cekirdek',
    title: 'Çıkarım komutunu temiz bir kurulumda denedim',
    intro: 'Projeyi yeni bir Python ortamına kurdum ve CPU’da iki görüntüyle çalıştırdım. Komut 97 bina adayı ve üç çıktı dosyası verdi.',
    sections: [
      {
        title: 'Komutu nasıl çalıştırdım?',
        paragraphs: [
          'Paketi kendi geliştirme klasörümün dışında kurdum. Böylece komutun o klasördeki dosyalara yanlışlıkla bağlı olup olmadığını kontrol edebildim. CPU için PyTorch kurdum ve ayar dosyasında eğittiğim iki modelin ağırlıklarını gösterdim.',
          'Komuta aynı boyutta ve birbirine hizalanmış iki RGB görüntü verdim. Biri afet öncesine, diğeri sonrasına ait. Alttaki komutta kullandığım dosya yollarını örnek adlarla gösterdim.',
        ],
        code: 'aeris infer --config configs/inference.yaml --device cpu \\\n  --pre once.png --post sonra.png --output cikti/',
      },
      {
        title: 'Çıktıda ne vardı?',
        paragraphs: [
          'prediction.json dosyasında 97 adayın kutusu, piksel alanı ve hasar tahmini vardı. localization.png bina piksellerini, damage.png ise aynı adayların tahmin edilen hasar sınıflarını gösteriyor. JSON’daki kutuları ve sınıf numaralarını iki PNG ile karşılaştırdım.',
          'Bu görüntü çiftinde model 78 adayı hasarsız, 2 adayı hafif hasarlı, 4 adayı ağır hasarlı ve 13 adayı yıkılmış olarak işaretledi. Grafikteki sayılar modelin verdiği etiketler. Bu denemede doğruluğu ölçmek için gerçek etiket kullanmadım.',
        ],
        figure: {
          file: '05-cpu-tahminleri.png',
          alt: 'CPU denemesinde 78 hasarsız, 2 hafif hasarlı, 4 ağır hasarlı ve 13 yıkılmış tahmini.',
          caption: 'Tek görüntü çiftinden gelen 97 adayın tahmin edilen sınıfları.',
        },
      },
      {
        title: 'Önceki ölçümleri yeniden alabildim mi?',
        paragraphs: [
          'Hurricane Florence doğrulama bölümündeki 309 görüntüyü tekrar çalıştırdım. Toplam 1.854 maske ve skorlar önceki koşuyla eşleşti. Testleri de yeniden koştum. PyTorch ortamında 92 test geçti.',
          'Piksel düzeyinde harmonik hasar F1’i, modelin bulduğu sınırlarla 0,090, gerçek sınırlarla 0,118 çıktı. Hasar sınıflandırıcısının iyileştirmeye ihtiyacı var. Sonraki adımda modelin ham güven puanlarının hangi durumlarda yanıltıcı olduğunu inceleyeceğim.',
        ],
        figure: {
          file: '05-hasar-f1.png',
          alt: '0 ile 1 ölçeğinde harmonik hasar F1, modelin bulduğu sınırlarla 0,090 ve gerçek sınırlarla 0,118.',
          caption: 'Aynı 309 görüntü ve hedef maskelerle yaptığım iki ölçüm. Grafiğin ölçeği 0–1.',
        },
      },
    ],
  },
  {
    number: 4,
    slug: 'uctan-uca',
    title: 'İki modeli birleştirip hataları saydım',
    intro: 'İlk ağın bulduğu binaları hasar modeline verdim. Bina sınırları değişince sonuçların ne kadar değiştiğine baktım.',
    sections: [
      {
        title: 'Piksel maskesinden bina adayına',
        paragraphs: [
          'Bir önceki denemede hasar modeline gerçek bina sınırlarını vermiştim. Bu kez afet öncesi görüntüden çıkan U-Net maskesini kullandım. Köşeden veya kenardan birbirine değen bina piksellerini aynı adayda topladım, sonra bu alanı afet sonrası görüntüden kırptım.',
          'Maskede birkaç pikselden oluşan adaylar da vardı. En küçük aday alanını 1, 4, 8, 16 ve 32 piksel olarak denedim. En yüksek piksel F1’i 32 ile geldi, ama fark çok küçüktü. Aday sayısı 5.989’dan 5.554’e düştü.',
        ],
        figure: {
          file: '04-alan-filtresi.png',
          alt: 'Alan alt sınırı 1, 4, 8, 16 ve 32 pikselken sırasıyla 5.989, 5.968, 5.894, 5.763 ve 5.554 aday kalıyor.',
          caption: 'Beş alan alt sınırıyla kaç aday kaldığını saydım.',
        },
      },
      {
        title: 'Hatalar nerede birikiyor?',
        paragraphs: [
          'Adayları gerçek binalarla bire bir eşleştirdim. Kesişim alanı bölü birleşim alanı (IoU) en az 0,50 olan çiftleri, en yüksek IoU’dan başlayarak eşleştirdim. 5.770 etiketli binanın 3.561’i bu kuralla eşleşti. Ayrıca tek bir adayın birden çok binayı kapladığı 330 birleşme buldum.',
          'Özellikle ağır hasarlı ve yıkılmış binalara baktım. 1.299 binanın 301’i bulunamadı, 172’si birleşik adaya girdi ve 661’i hasarsız tahmin edildi. Bu üç durumu ayrı saymak, hatanın hangi aşamada ortaya çıktığını görmeme yardım etti.',
          'Aynı hedef maskelerle iki koşuyu xView2 puanlayıcısında karşılaştırdım. Harmonik piksel hasar F1’i modelin sınırlarıyla 0,0898, gerçek sınırlarla 0,1177 çıktı.',
        ],
        figure: {
          file: '04-agir-hasar.png',
          alt: '1.299 ağır hasarlı veya yıkılmış binada 301 bulunamadı, 172 birleşik adayda kaldı, 661 hasarsız, 58 hafif, 28 ağır ve 79 yıkılmış olarak tahmin edildi.',
          caption: 'Gerçekte ağır hasarlı veya yıkılmış 1.299 binanın her birini bir kez saydım.',
        },
      },
    ],
  },
  {
    number: 3,
    slug: 'hasar-siniflandirma',
    title: 'Hasar modeli için iki eğitim denedim',
    intro: 'ResNet18’i bina kırpımlarıyla eğittim. İlk denemede hasarsız örnekler baskındı, ikinci denemede sınıf başına örnek sayısını sınırladım.',
    sections: [
      {
        title: 'Bina görüntülerini nasıl hazırladım?',
        paragraphs: [
          'Afet sonrası görüntüden, gerçek bina sınırlarını kullanarak 160 × 160 piksellik parçalar hazırladım. Binanın hemen çevresi de görünsün diye sınırlayıcı kutunun her kenarına yüzde 25 pay bıraktım. Model bu parçaları hasarsız, hafif hasarlı, ağır hasarlı veya yıkılmış olarak ayırmaya çalışıyor.',
          'İlk eğitimde rastgele 24.000 bina seçtim ve az örneği olan sınıflara kayıp hesabında daha fazla ağırlık verdim. Buna rağmen 19.390 örnek hasarsız, yalnızca 656 örnek hafif hasarlıydı. İkinci eğitimde sınıf başına 6.000 üst sınırı koydum. Eğitimdeki 3.149 uygun hafif hasar örneğinin tamamı bu kez seçildi.',
        ],
        figure: {
          file: '03-ornekleme.png',
          alt: 'İlk eğitimde sınıf sayıları sırasıyla 19.390, 656, 1.885 ve 2.069. İkinci eğitimde 6.000, 3.149, 6.000 ve 6.000.',
          caption: 'Rastgele seçimle sınıf başına üst sınır koyduğum koşuda eğitime giren örnekler.',
        },
      },
      {
        title: 'Hangi sınıfları karıştırdı?',
        paragraphs: [
          'İki koşuyu aynı 5.508 bina kırpımında ölçtüm. Sınıfların F1 değerlerini harmonik ortalamayla birleştirdiğimde skor 0,0545’ten 0,0769’a çıktı. Bu ortalamada sınıflardan birinin F1’i çok düşükse toplam skor da düşük kalıyor.',
          'En çok ağır hasar satırı dikkatimi çekti. 1.245 ağır hasarlı binadan 918’ine hasarsız dedi. Hafif hasarlı örneklerde de 130 binadan yalnızca 12’sini doğru buldu. İkinci eğitimdeki küçük artışa rağmen bu iki sınıfı ayırmak hâlâ zor.',
        ],
        figure: {
          file: '03-karisiklik-matrisi.png',
          alt: 'Gerçek sınıfların satır, tahminlerin sütun olduğu matris. Ağır hasar satırında 918 hasarsız tahmin karşısında 53 doğru ağır hasar tahmini var.',
          caption: 'İkinci eğitimin karışıklık matrisi. Hücrede bina sayısı, renkte o satırdaki oran var.',
        },
      },
    ],
  },
  {
    number: 2,
    slug: 'lokalizasyon',
    title: 'Bina maskesi için ilk U-Net’i eğittim',
    intro: 'Önce 32 görüntü parçasıyla eğitim kodunu kontrol ettim. Sonra 320 görüntüyle eğittiğim modeli ayrı bir sahnede ölçtüm.',
    sections: [
      {
        title: '32 parçayla başladım',
        paragraphs: [
          'İlk olarak modelin aynı 32 örneği öğrenip öğrenemediğine baktım. Başta F1 sıfırdı. Aynı parçaları tekrar gösterince 0,931’e ulaştı. Bu skor yalnızca o 32 parçaya ait. Amacım ağın etiketleri ve kayıp hesabını düzgün okuyabildiğini görmekti.',
          'Görüntüleri her eğitim turunda tekrar açmanın zaman aldığını görünce görüntü ve maskeleri yerel önbelleğe aldım. Küçük denemede bir turun ortanca süresi 0,605 saniyeden 0,351 saniyeye indi.',
        ],
      },
      {
        title: 'Beş eğitim turunda ne değişti?',
        paragraphs: [
          'ResNet18 ile başlayan bir U-Net kullandım. Afet öncesi 320 görüntüyü 256 × 256 piksellik 5.120 parçaya böldüm. Modelden her piksel için bina olasılığı vermesini istedim. Kontrol için Hurricane Florence’tan ayrı tuttuğum 309 görüntüyü kullandım.',
          'Her turun sonunda dokuz eşikle F1 hesapladım. F1, doğru bulduğum bina piksellerinin yanında hem fazla hem de eksik işaretleri hesaba katıyor. Aşağıdaki çizgide her tur için o turun en iyi eşiğindeki F1 yer alıyor.',
        ],
        figure: {
          file: '02-egitim.png',
          alt: 'Beş eğitim turu boyunca doğrulama F1 eğrisi. En yüksek değer beşinci turda yaklaşık 0,778.',
          caption: 'Her tur için denediğim eşikler arasındaki en yüksek doğrulama F1’i. Y ekseni 0,65’ten başlıyor.',
        },
      },
      {
        title: '0,40 eşiğini neden seçtim?',
        paragraphs: [
          'Beşinci turun ağırlıklarında en iyi F1 değeri 0,40 eşiğinde 0,7778 çıktı. Aynı ağırlıklar ve 0,50 eşikle skor 0,7765’ti. Aradaki fark küçük. Bu seçimi yaptığım sahne, skoru ölçtüğüm sahneyle aynı.',
          'Seçtiğim ağırlıkları tekrar yükledim, 309 tam görüntü için bina maskelerini yazdım ve PNG’lerden piksel sayımlarını yeniden yaptım. Kayıtlı sonuçlarla eşleşti.',
        ],
        figure: {
          file: '02-esikler.png',
          alt: 'Beşinci eğitim turunda 0,30 ile 0,70 arasındaki dokuz eşik. En yüksek piksel F1 0,40 eşiğinde.',
          caption: 'Tek ağırlık dosyasıyla dokuz farklı eşik denedim. Y ekseni 0,70’ten başlıyor.',
        },
      },
    ],
  },
  {
    number: 1,
    slug: 'veri-ve-bolme',
    title: 'xBD verisini kontrol edip böldüm',
    intro: 'Afet öncesi ve sonrası 2.799 görüntü çiftini açtım, etiketlerini kontrol ettim ve aynı sahneye ait görüntüleri bir arada tuttum.',
    sections: [
      {
        title: 'Arşivden hangi dosyalar çıktı?',
        paragraphs: [
          'xView2’nin eğitim paketini kullandım. Bir görüntü çiftinde afet öncesi ve sonrası iki PNG var. JSON dosyaları bina sınırlarını ve hasar etiketini, hedef PNG’ler ise eğitimde kullanılacak piksel değerlerini taşıyor. Dosya adlarını eşleştirip 5.598 görüntünün açıldığını ve hepsinin 1.024 × 1.024 piksel olduğunu kontrol ettim.',
          'Bina sınırlarını kendim de piksel maskesine çevirdim. İki yöntem arasında piksellerin yaklaşık yüzde 0,37’sinde fark vardı. xView2 ile aynı koşulda puan almak için değerlendirmede arşivin kendi hedef maskelerini kullandım.',
          'Etiketleri saydığımda hasarsız binaların açık ara fazla olduğunu gördüm. Dört eğitim sınıfının yanında 2.993 sınıfsız kayıt vardı. Bunları hasar sınıflandırıcısının dört sınıfına katmadım.',
        ],
        figure: {
          file: '01-etiketler.png',
          alt: '117.426 hasarsız, 14.980 hafif hasarlı, 14.161 ağır hasarlı, 13.227 yıkılmış ve 2.993 sınıfsız etiket.',
          caption: 'Eğitim paketini bölmeden önce saydığım bina etiketleri.',
        },
      },
      {
        title: 'Aynı sahneyi iki bölüme koymamaya çalıştım',
        paragraphs: [
          'Görüntüleri tek tek karıştırmak yerine kaynak çekim kimliklerini ve mevcut konum bilgilerini kullandım. 14 sahne grubu oluşturdum. Benzer parçaların hem eğitimde hem testte bulunmasını önlemek için her grubu bir bütün olarak atadım.',
          'Yeni olay testi için Hurricane Michael’ı tamamen ayırdım. Benzer türde başka afetler eğitimde kaldı. Grafikte ID testi, eğitimde de farklı sahnesi bulunan bir olaydan geliyor. OOD testi ise eğitimde hiç kullanılmayan olay. Bu ayrım eğitim başlamadan önce sabitlendi.',
        ],
        figure: {
          file: '01-veri-bolmesi.png',
          alt: 'Eğitim 1.691, doğrulama 309, kalibrasyon 233, ID testi 223 ve OOD testi 343 görüntü çifti.',
          caption: 'Bir görüntü çifti yalnızca bir bölüme ait. Toplam 2.799 çift var.',
        },
      },
    ],
  },
];

export const latestEntry = journal[0];
export const journalFigures = journal.flatMap((entry) =>
  entry.sections.flatMap(({ figure }) => figure ? [{ entry, figure }] : []),
);
