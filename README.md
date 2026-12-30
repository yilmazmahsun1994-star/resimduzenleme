# HEIF Birleştirici (Android)

Telefonla çekilen HEIF/HEIC fotoğrafları **yan yana** ya da **üst üste**, tam çözünürlükte ve kalite kaybı
olmadan tek görselde birleştirir. Android 10 ve üzerinde çalışır. İnternet dahil hiçbir izin istemez;
fotoğraflar telefondan çıkmaz.

<img src="docs/ekran.jpg" width="270" alt="Uygulama ekranı: iki fotoğraf yan yana, 7.056 × 4.032 piksel">

## Kurulum

1. Telefonda [`apk/HEIF-Birlestirici.apk`](apk/HEIF-Birlestirici.apk) dosyasını indirip açın.
2. Android sorarsa tarayıcınız için "bilinmeyen uygulama yükleme" iznini verin.

## Kullanım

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
- 12 MP'lik fotoğraflarda motorun bellek kullanımı 150 MB dolayındadır; 200 MP'lik tek bir fotoğraf ise 1,4 GB ister ve
  belleği az telefonlarda açılmayabilir.
- Örtüşen kareleri hizalayan bir panorama uygulaması değildir; fotoğrafları kenar kenara koyar.

## Nasıl çalışır?

```
app/src/main/java/…    Kotlin + Jetpack Compose arayüz, yerleşim hesabı, Galeri'ye kayıt
app/src/main/cpp/      C++ motor: HEIF çözme, Lanczos, akışlı PNG yazıcı (engine.cpp) ve JNI köprüsü
third_party/           libheif 1.23.7 ve libde265 1.1.3 kaynak arşivleri (değiştirilmemiş)
tests/                 Motor doğrulaması ve test fotoğrafları
```

PNG satır satır doğrudan Galeri dosyasına yazılır; fotoğraflar yalnızca gerektikleri sürece bellekte durur.
Sonucun tamamı hiçbir an bellekte olmadığından Android'in Bitmap boyut sınırları burada geçerli değildir.

Geliştirirken ölçülen ve tasarımı belirleyen iki bulgu:

- libheif'in **tarayıcı (WASM) derlemesi** hız için HEVC'nin blok kenarı filtrelerini (deblocking, SAO) kapatıyor.
  Gerçek bir telefon fotoğrafında parlaklık piksellerinin yaklaşık %4'ü yanlış çıktı. Uygulama bu yüzden yerel kod kullanıyor.
- libheif varsayılan olarak rengi **sRGB'ye dönüştürüyor** ve geniş gamlı değerleri kırpıyor. Motor bunu kapatır
  (`output_image_nclx_profile_passthrough`).

## Derleme

Android Studio ile projeyi açın ya da (JDK 17+, Android SDK 36, NDK 28.2, CMake 3.31.6):

```
./gradlew assembleRelease        # app/build/outputs/apk/release/app-release.apk
```

APK hata ayıklama anahtarıyla imzalanır. Kendi bilgisayarınızda derlediğiniz sürümü kurmadan önce depodaki APK'yı
kaldırmanız gerekir (imza farklı olur). Play Store için `app/build.gradle.kts` içinde kendi anahtarınızı tanımlayın.

## Testler

```
./gradlew testDebugUnitTest              # yerleşim hesabı
./gradlew connectedDebugAndroidTest      # Kotlin–C++ köprüsü, telefonda ya da emülatörde

cmake -S app/src/main/cpp -B build/host -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST_CLI=ON
cmake --build build/host --target merge_cli -j
pip install numpy pillow av
python3 tests/verify.py build/host/merge_cli [kendi_fotografiniz.heic ...]
```

`verify.py`, kayıpsız kodlanmış test fotoğraflarını birleştirip PNG'deki her değeri özgün piksellerle karşılaştırır.
Kendi fotoğrafınızı verirseniz çözümü ayrıca bağımsız bir çözücüyle (FFmpeg) karşılaştırır.

## Lisanslar

APK, [libheif](https://github.com/strukturag/libheif) ve [libde265](https://github.com/strukturag/libde265)
kitaplıklarını (LGPL-3.0) içerir. Kaynakları `third_party/` içindedir; proje bunlardan yeniden derlenebilir.
