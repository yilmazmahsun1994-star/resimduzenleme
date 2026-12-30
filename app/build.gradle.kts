plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.heifbirlestirici"
    compileSdk = 36
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "com.heifbirlestirici"
        minSdk = 29 // MediaStore'a izin istemeden kaydetme Android 10 ile geldi
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        externalNativeBuild {
            cmake {
                // Hata ayıklama derlemesinde de hızlı çözüm için motor her zaman iyileştirilmiş derlenir.
                arguments += "-DCMAKE_BUILD_TYPE=Release"
                targets += "heifmerge"
            }
        }
    }

    // Aynı koddan iki ayrı uygulama:
    //   temel    – HEIF Birleştirici: yan yana / üst üste
    //   birlesulan – BirleşUlan: dikişsize ek olarak derinlikli sahnelerde fotoğrafları esnetip birbirine uydurur
    //   dikissiz – Dikişsiz Birleştirici: bunlara ek olarak örtüşen parça fotoğrafları hizalar (OpenCV ile)
    flavorDimensions += "uygulama"
    productFlavors {
        create("temel") {
            dimension = "uygulama"
            buildConfigField("boolean", "SEAMLESS", "false")
            buildConfigField("boolean", "ELASTIC", "false")
            ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64") }
            externalNativeBuild { cmake { arguments += listOf("-DANDROID_STL=c++_static", "-DWITH_STITCH=OFF") } }
        }
        for (name in listOf("dikissiz", "birlesulan")) create(name) {
            dimension = "uygulama"
            applicationIdSuffix = ".$name"
            buildConfigField("boolean", "SEAMLESS", "true")
            buildConfigField("boolean", "ELASTIC", "${name == "birlesulan"}")
            // OpenCV mimari başına onlarca MB: APK yalnızca telefonları kapsar. Emülatör için: -Pabi=x86_64
            ndk { abiFilters += (findProperty("abi") as String? ?: "arm64-v8a,armeabi-v7a").split(",") }
            // OpenCV, C++ kitaplığını paylaşımlı kullanıyor; aynı kopyayı kullanmak zorunlu.
            externalNativeBuild { cmake { arguments += listOf("-DANDROID_STL=c++_shared", "-DWITH_STITCH=ON") } }
        }
    }
    packaging { jniLibs { pickFirsts += "**/libc++_shared.so" } }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // Kişisel kurulum içindir. Play Store'a yüklemek için kendi imza anahtarınızı tanımlayın.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
        prefab = true
    }
    sourceSets["androidTest"].assets.srcDir(rootProject.file("tests/fixtures"))
    for (name in listOf("androidTestDikissiz", "androidTestBirlesulan"))
        sourceSets[name].assets.srcDir(rootProject.file("tests/stitch_fixtures"))
    sourceSets["androidTestBirlesulan"].java.srcDir("src/androidTestDikissiz/java")
}

androidComponents {
    // Yerel kitaplıklar APK içinde sıkıştırılır: dikişsiz uygulamaların indirmesi yarıya iner.
    for (name in listOf("dikissiz", "birlesulan"))
        onVariants(selector().withFlavor("uygulama" to name)) { it.packaging.jniLibs.useLegacyPackaging.set(true) }
}

kotlin { compilerOptions { jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17 } }

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.10.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.4")
    "dikissizImplementation"("org.opencv:opencv:4.12.0")
    "birlesulanImplementation"("org.opencv:opencv:4.12.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
}
