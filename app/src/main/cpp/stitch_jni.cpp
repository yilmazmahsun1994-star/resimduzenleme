// Dikişsiz birleştirme köprüsü (Stitch.kt). Yalnızca "dikissiz" uygulamasında derlenir.
#include "jni_util.h"
#include "stitch.h"

using namespace bridge;

namespace {

engine::Progress reporter(JNIEnv* env, jobject progress) {
    jmethodID report = env->GetMethodID(env->GetObjectClass(progress), "report", "(I)Z");
    return [=](int percent) {
        const bool go_on = env->CallBooleanMethod(progress, report, jint(percent));
        return go_on && !env->ExceptionCheck();
    };
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_heifbirlestirici_Stitch_nativeAlign(JNIEnv* env, jclass, jintArray fds, jstring cache, jboolean elastic, jobject progress) {
    return guarded(env, [&]() -> jlong {
        std::vector<jint> fd(size_t(env->GetArrayLength(fds)));
        env->GetIntArrayRegion(fds, 0, jsize(fd.size()), fd.data());
        const char* text = env->GetStringUTFChars(cache, nullptr);
        if (!text) return 0;
        const std::string dir = text;
        env->ReleaseStringUTFChars(cache, text);
        std::vector<engine::Reader> files;
        for (const jint f : fd) files.push_back([f] { return read_fd(f); });
        return reinterpret_cast<jlong>(engine::Stitcher::align(files, dir, reporter(env, progress), elastic).release());
    });
}

// [genişlik, yükseklik, kırpma x, y, g, y, bit, önizleme g, y, kayma (1/1000 piksel), esnetildi]
extern "C" JNIEXPORT jintArray JNICALL
Java_com_heifbirlestirici_Stitch_nativeInfo(JNIEnv* env, jobject, jlong handle) {
    const auto& i = reinterpret_cast<engine::Stitcher*>(handle)->info();
    const jint v[11] = {i.width, i.height, i.inner.x, i.inner.y, i.inner.width, i.inner.height,
                        i.bits, i.preview.width, i.preview.height, jint(i.error * 1000), i.bent};
    jintArray a = env->NewIntArray(11);
    if (a) env->SetIntArrayRegion(a, 0, 11, v);
    return a;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_heifbirlestirici_Stitch_nativePreview(JNIEnv* env, jobject, jlong handle) {
    return to_java(env, reinterpret_cast<engine::Stitcher*>(handle)->info().preview.rgba);
}

// GPU'da işlenen karoların yüzdesini döndürür.
extern "C" JNIEXPORT jint JNICALL
Java_com_heifbirlestirici_Stitch_nativeRender(JNIEnv* env, jobject, jlong handle, jint x, jint y, jint width, jint height,
                                              jint background, jint out_fd, jint gpu, jobject progress) {
    return guarded(env, [&]() -> jint {
        const uint8_t bg[3] = {uint8_t(background >> 16), uint8_t(background >> 8), uint8_t(background)};
        engine::RenderStats stats;
        reinterpret_cast<engine::Stitcher*>(handle)->render(
            {x, y, width, height}, bg, [&](const void* p, size_t n) { write_fd(out_fd, p, n); },
            reporter(env, progress), engine::GpuUse(gpu), &stats);
        return 100 * stats.gpu_tiles / std::max(1, stats.gpu_tiles + stats.cpu_tiles);
    });
}

extern "C" JNIEXPORT void JNICALL
Java_com_heifbirlestirici_Stitch_nativeFree(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<engine::Stitcher*>(handle);
}
