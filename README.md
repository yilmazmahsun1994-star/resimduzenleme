# BirleşUlan, Dikişsiz Birleştirici ve HEIF Birleştirici (Android)

Telefonla çekilen HEIF/HEIC fotoğrafları birleştirip daha büyük, yüksek çözünürlüklü görseller yapan üç ayrı uygulama:

| | HEIF Birleştirici | Dikişsiz Birleştirici | BirleşUlan |
|---|---|---|---|
| Yan yana / üst üste, kayıpsız | ✓ | ✓ | ✓ |
| Düz yüzeyi (poster, belge) parça parça çekip tek görsel yapma | – | ✓ | ✓ |
| Derinliği olan sahneyi (masa üstü, raf) esnetip birleştirme | – | – | ✓ |
| İndirme | [`HEIF-Birlestirici.apk`](apk/HEIF-Birlestirici.apk) (8 MB) | [`Dikissiz-Birlestirici.apk`](apk/Dikissiz-Birlestirici.apk) (21 MB) | [`BirlesUlan.apk`](apk/BirlesUlan.apk) (21 MB) |

BirleşUlan ötekilerin bütün özelliklerini içerir. Üçü yan yana kurulabilir. Android 10 ve üzerinde çalışır, internet dahil hiçbir izin istemez; fotoğraflar
telefondan çıkmaz.

<img src="docs/ekran.jpg" width="270" alt="Uygulama ekranı: iki fotoğraf yan yana, 7.056 × 4.032 piksel">

## Kurulum

1. Telefonda yukarıdaki APK'lardan birini indirip açın.
2. Android sorarsa tarayıcınız için "bilinmeyen uygulama yükleme" iznini verin.

## Kullanım: dikişsiz birleştirme

1. Nesneyi örtüşen parçalar halinde çekin, **Dikişsiz Birleştirici**'de fotoğrafları seçin. Sıra önemli değildir.
2. **Hizala ve önizle**: ortak noktalar bulunur, ölçülen ortalama kayma piksel olarak gösterilir.
3. **Tüm alan** (boş köşeler dolgulu) ya da **Kenarları kırp** seçip **Birleştir ve kaydet** deyin.

Çekim için:

- Komşu kareler en az üçte bir örtüşsün.
- Telefonu yüzeye paralel tutup **kaydırın**; olduğunuz yerde dönmeyin.
- Uzaklığı ve yakınlaştırmayı değiştirmeyin.
- Duvar, poster, belge, harita, devre kartı gibi **düz yüzeylerde** en iyi sonucu verir. Derinlikli nesnede her
  kare arkadakini başka açıdan görür (paralaks); bunu hiçbir hizalama tam gideremez, dikiş yeri görünebilir.

### Neler yapılıyor?

| Aşama | Yöntem |
|---|---|
| Ortak noktalar | SIFT özellikleri, iki yönlü eşleme, MAGSAC ile hatalı eşleşmelerin ayıklanması |
| İnce ayar | Noktalar tam çözünürlükteki piksellerle piksel altı hassasiyete getirilir; bütün fotoğraflar birlikte optimize edilir. İşe yarıyorsa ortak mercek bozulması (k1, k2) da çözülür |
| Işık | Pozlama, beyaz dengesi, köşe kararması ve gölge farkları yumuşak çarpan haritalarıyla eşitlenir |
| Dikiş yolu | İki karenin en az farklı olduğu yoldan geçen en ucuz kesit (graph cut) |
| Karıştırma | 5 basamaklı çok bantlı karıştırma: ince ayrıntı keskin, geniş ton farkı yumuşak geçer |

Yan yana/üst üste birleştirmeden farklı olarak burada pikseller **birebir korunamaz**: eğik ya da farklı uzaklıktan
çekilmiş kareleri tek düzleme oturtmak yeniden örnekleme gerektirir (Lanczos-4). Kareler küçültülmez (en yakından
çekilenin %10'dan fazla küçüleceği durumda tuval büyütülür), 10 bit kaynak 16 bit yazılır, kayıt yine kayıpsız PNG'dir.

Doğru cevabı bilinen sanal çekimlerde (eğim ±5°, uzaklık ±%8, pozlama farkı, gürültü, köşe kararması, mercek
bozulması) ölçülen sonuç: aslına göre yerel kayma ortanca 0,1, en kötü bölgede 0,6 piksel; keskinlik %94–98.

## BirleşUlan: derinlikli sahneler

Telefon yana kayınca yakındaki nesne uzaktakinden daha çok yer değiştirir (paralaks). Fotoğrafı tek bir düz levha gibi
hizalamak bu yüzden dikişte kayma bırakır. BirleşUlan fotoğrafları bölge bölge esnetir; kusursuz çekim istemez.

| Aşama | Yöntem |
|---|---|
| Kaba konum | Önce yalnızca benzersiz ayrıntılar (yazı, damar) eşlenir; kareli örtü gibi tekrar eden desenler sonra o konumun yakınında aranır, bir kare yandakiyle karışmaz |
| Yüzeyler | Eşleşmelerden sahnedeki düzlemler (masa, kutunun üstü) tek tek çıkarılır |
| Kayma haritası | Her nokta için iki yönlü yoğun optik akış; gidip dönünce aynı yere gelmeyen ölçüm atılır, yeri çevresinden doldurulur |
| Dikiş | Nesne kenarlarından ve kuşkulu yerlerden kaçınır |
| Sabitleme | Elektronik görüntü sabitlemedeki (EIS) gibi, kaymanın ortak bölümü her fotoğrafa tek bir düzgün hareket olarak uygulanır; düz çizgiler düz kalır |
| Temas kenarında esnetme | Artan fark yalnızca iki fotoğrafın birbirine değdiği kenarda, yarı yarıya paylaşılarak esnetilir; uzaklaştıkça söner. Haritanın kendi üstüne katlanması engellenir |

Yüzey gerçekten düzse esnetme hiç yapılmaz, Dikişsiz Birleştirici'nin hassas yöntemi kullanılır.

Kareli örtü, ahşap, paket ve taşlardan oluşan sanal masa üstünde kopuk ya da çift görünen alan (`verify_stitch.py`
içindeki `cuts` ölçüsü):

| Çekim | Dikişsiz Birleştirici | BirleşUlan |
|---|---|---|
| 2 kare, 11 cm kaydırma | %2,84 | %0,01 |
| 2 kare, 18 cm kaydırma | %1,30 | %0,26 |
| 3 kare, 13 cm kaydırma | birleştiremedi | %0,10 |
| 4 kare, 10 cm kaydırma | %8,53 | %0,08 |

Sınırları: yalnızca bir karede görünen yer (nesnenin arkası) ötekine uydurulamaz; yakın nesnelerin hemen kenarında
çizgiler hafif kıvrılabilir. Çekim arasında kıpırdayan nesneler yarım ya da çift çıkabilir. Pikseller yeniden örneklenir
(Lanczos-4), ama fotoğraf küçültülmez ve kayıt kayıpsız PNG'dir.

## Kullanım: yan yana / üst üste

1. **Galeriden ekle** ile fotoğrafları seçin ya da Galeri'de seçip **Paylaş → HEIF Birleştirici** deyin.
2. **Yan yana** ya da **Üst üste** seçin; ↑ ↓ ile sırayı değiştirin.
3. **Birleştir ve kaydet**: sonuç Galeri'de `Pictures/HEIF Birleştirici` klasörüne kaydedilir.

Fotoğrafların boyutları farklıysa iki seçenek çıkar:

| Seçenek | Ne yapar | Pikseller |
|---|---|---|
| **1:1 bırak** (varsayılan) | Kısa kalanı ortalar, çevresini beyaz/siyah doldurur | Hiç değişmez |
| **Küçüğü büyüt** | Küçük fotoğrafı en büyüğe eşitler (Lanczos-3) | Yalnızca küçük olanınki yeniden örneklenir |

Hiçbir durumda fotoğraf küçültülmez.

Örnek: 12 MP'lik (4032 × 3024) iki yatay fotoğraf yan yana 8064 × 3024 (24,4 MP), üst üste 4032 × 6048 olur.
Kamera uygulamasında 48/50 MP kipi varsa daha da büyük sonuç alırsınız.

## "Kayıpsız" tam olarak ne demek?

| Aşama | Yapılan |
|---|---|
| HEIC çözme | Standarda birebir uyan yazılım çözücü (libheif + libde265) |
| Renk | Fotoğrafın kendi renk uzayı ve ICC profili (ör. Display P3) korunur; sRGB'ye dönüştürülmez |
| Bit derinliği | 8 bit → 8 bit; 10 bit → 16 bit PNG. Aşağı yuvarlama yok |
| Birleştirme | Pikseller olduğu gibi kopyalanır |
| Kayıt | PNG: kayıpsız sıkıştırma. HEIC/JPEG yeniden sıkıştırırdı |

Bilinmesi gerekenler:

- HEIC'in kendisi kayıplı bir biçimdir; uygulama çekim anında kaybolan ayrıntıyı geri getiremez, yalnızca
  üzerine yeni kayıp eklemez. Dosyadaki YCbCr değerleri her görüntüleyicide olduğu gibi RGB'ye çevrilir;
  bunun yuvarlaması en çok yarım seviyedir (255'te 0,5).
- PNG dosyası asıl fotoğraflardan epey büyüktür (denemede 1,3 MB'lik iki HEIC → 8,5 MB; ayrıntılı sahnelerde daha fazla).
- Fotoğrafların renk profilleri farklıysa sonuç ilkinin profilini taşır; uygulama bu durumda uyarır.
- EXIF (konum, çekim bilgisi), hareketli fotoğraf ve HDR parlaklık haritası (gain map) sonuca aktarılmaz.
- WhatsApp gibi uygulamalar görselleri küçültür; kaliteyi korumak için "belge" olarak gönderin.
- 200 MP'lik tek bir fotoğraf 1,4 GB bellek ister ve belleği az telefonlarda açılmayabilir.

## Hız: CPU, RAM ve GPU

| İş (4 çekirdekli sunucuda, GPU'suz) | Önce | Şimdi |
|---|---|---|
| 2 × 12 MP yan yana | 10,2 sn | 1,6 sn |
| 6 × 12 MP dikişsiz → 37 MP | 40,5 sn (ilk taslak) | 11,5 sn |
| 2 × 12 MP esnek (BirleşUlan) → 14 MP | – | 13 sn |

- **CPU:** Fotoğraf çözme, eşleme, karo işleme ve PNG sıkıştırma bütün çekirdeklere dağıtılır.
- **RAM:** Boş belleğin %60'ına kadarı kullanılır; sığdığı kadar fotoğraf aynı anda çözülür. Dikişsiz birleştirmede
  çözülmüş fotoğraflar sığarsa RAM'de, sığmazsa geçici dosyada tutulur.
- **GPU (yalnızca dikişsiz):** Eğip bükme ve karıştırma OpenGL ES 3.1 hesaplama gölgelendiricileriyle GPU'da da yapılır;
  CPU çekirdekleri ve GPU aynı kuyruktan karo alır. İş başında gerçek bir karo ikisinde de hesaplanır: sonuç
  uyuşmazsa ya da GPU bir çekirdekten yavaşsa yalnızca CPU ile sürdürülür. Kayıttan sonra GPU'nun payı gösterilir.
- Yan yana/üst üste birleştirmede GPU kullanılmaz: orada süre HEVC çözme ve sıkıştırmaya gider, pikseller yalnızca
  kopyalanır; GPU'ya taşınacak hesap yoktur.

## Nasıl çalışır?

```
app/src/main/java/…    Kotlin + Jetpack Compose arayüz, yerleşim hesabı, Galeri'ye kayıt
app/src/dikissiz/      Dikişsiz Birleştirici'nin adı ve simgesi
app/src/birlesulan/    BirleşUlan'ın adı, simgesi ve metinleri
app/src/main/cpp/      C++ motor ve JNI köprüleri
  engine.cpp             HEIF çözme, Lanczos, yan yana/üst üste birleştirme
  png_writer.h           çok çekirdekli, akışlı PNG yazıcı
  stitch.cpp, gpu.cpp    dikişsiz birleştirme ve GPU yolu (HEIF Birleştirici dışında)
  elastic.cpp            esnek hizalama (BirleşUlan)
third_party/           libheif 1.23.7 ve libde265 1.1.3 kaynak arşivleri (değiştirilmemiş)
tests/                 Motor doğrulaması ve test fotoğrafları
```

Üç uygulama aynı koddan, Gradle'ın `temel`, `dikissiz` ve `birlesulan` ürün çeşitleri olarak derlenir.

PNG bant bant doğrudan Galeri dosyasına yazılır; fotoğraflar yalnızca gerektikleri sürece bellekte durur.
Sonucun tamamı hiçbir an bellekte olmadığından Android'in Bitmap boyut sınırları burada geçerli değildir.

Geliştirirken ölçülen ve tasarımı belirleyen iki bulgu:

- libheif'in **tarayıcı (WASM) derlemesi** hız için HEVC'nin blok kenarı filtrelerini (deblocking, SAO) kapatıyor.
  Gerçek bir telefon fotoğrafında parlaklık piksellerinin yaklaşık %4'ü yanlış çıktı. Uygulama bu yüzden yerel kod kullanıyor.
- libheif varsayılan olarak rengi **sRGB'ye dönüştürüyor** ve geniş gamlı değerleri kırpıyor. Motor bunu kapatır
  (`output_image_nclx_profile_passthrough`).

## Derleme

Android Studio ile projeyi açın ya da (JDK 17+, Android SDK 36, NDK 28.2, CMake 3.31.6):

```
./gradlew assembleTemelRelease       # app/build/outputs/apk/temel/release/
./gradlew assembleDikissizRelease    # app/build/outputs/apk/dikissiz/release/
./gradlew assembleBirlesulanRelease  # app/build/outputs/apk/birlesulan/release/
```

Emülatör için son ikisine `-Pabi=x86_64` ekleyin; OpenCV'nin boyutu yüzünden APK yalnızca ARM içerir.

APK hata ayıklama anahtarıyla imzalanır. Kendi bilgisayarınızda derlediğiniz sürümü kurmadan önce depodaki APK'yı
kaldırmanız gerekir (imza farklı olur). Play Store için `app/build.gradle.kts` içinde kendi anahtarınızı tanımlayın.

## Testler

```
./gradlew testTemelDebugUnitTest                 # yerleşim hesabı
./gradlew connectedBirlesulanDebugAndroidTest    # köprüler, CPU/GPU karşılaştırması; telefonda ya da emülatörde

# Masaüstünde (OpenCV, EGL ve OpenGL ES geliştirme paketleri gerekir; yalnız merge_cli için WITH_STITCH'i çıkarın)
cmake -S app/src/main/cpp -B build/host -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST_CLI=ON -DWITH_STITCH=ON
cmake --build build/host --target merge_cli stitch_cli -j
pip install numpy pillow av pillow-heif opencv-python-headless
python3 tests/verify.py build/host/merge_cli [kendi_fotografiniz.heic ...]
python3 tests/verify_stitch.py build/host/stitch_cli
ELASTIC=1 python3 tests/verify_stitch.py build/host/stitch_cli      # aynı senaryolar BirleşUlan kipinde
```

`verify.py`, kayıpsız kodlanmış test fotoğraflarını birleştirip PNG'deki her değeri özgün piksellerle karşılaştırır.
Kendi fotoğrafınızı verirseniz çözümü ayrıca bağımsız bir çözücüyle (FFmpeg) karşılaştırır. `verify_stitch.py`
sanal çekimler üretir, sonucu sahnenin aslıyla ve GPU yolunu CPU yoluyla karşılaştırır.

## Lisanslar

APK'lar, [libheif](https://github.com/strukturag/libheif) ve [libde265](https://github.com/strukturag/libde265)
kitaplıklarını (LGPL-3.0) içerir. Kaynakları `third_party/` içindedir; proje bunlardan yeniden derlenebilir.
Dikişsiz Birleştirici ve BirleşUlan ayrıca [OpenCV](https://opencv.org) 4.12 (Apache-2.0) içerir; Gradle bunu Maven Central'dan indirir.
