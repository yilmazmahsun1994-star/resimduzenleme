// Kotlin (Engine.kt) ile motor arasındaki köprü.
#include "jni_util.h"

using namespace bridge;

// Dönen dizi: [IntArray(genişlik, yükseklik, bit, önizleme g, önizleme y), String renk adı,
//              ByteArray renk kimliği, ByteArray önizleme RGBA]
extern "C" JNIEXPORT jobjectArray JNICALL
Java_com_heifbirlestirici_Engine_nativeInspect(JNIEnv* env, jobject, jint fd, jint max_side) {
    return guarded(env, [&]() -> jobjectArray {
        const auto image = engine::decode(read_fd(fd));
        const auto thumb = engine::thumbnail(image, max_side);
        const auto& info = image.info;
        const jint numbers[5] = {info.width, info.height, info.bits, thumb.width, thumb.height};
        jintArray ints = env->NewIntArray(5);
        if (!ints) return nullptr;
        env->SetIntArrayRegion(ints, 0, 5, numbers);
        jobjectArray result = env->NewObjectArray(4, env->FindClass("java/lang/Object"), nullptr);
        if (!result) return nullptr;
        env->SetObjectArrayElement(result, 0, ints);
        env->SetObjectArrayElement(result, 1, env->NewStringUTF(engine::color_label(info.color).c_str()));
        env->SetObjectArrayElement(result, 2, to_java(env, engine::color_key(info.color)));
        env->SetObjectArrayElement(result, 3, to_java(env, thumb.rgba));
        return result;
    });
}

extern "C" JNIEXPORT jint JNICALL
Java_com_heifbirlestirici_Engine_nativeMerge(JNIEnv* env, jobject, jintArray fds, jintArray rects, jint width,
                                             jint height, jint background, jint out_fd, jobject progress) {
    return guarded(env, [&]() -> jint {
        const jsize count = env->GetArrayLength(fds);
        std::vector<jint> fd(count), r(size_t(count) * 4);
        env->GetIntArrayRegion(fds, 0, count, fd.data());
        env->GetIntArrayRegion(rects, 0, count * 4, r.data());
        if (env->ExceptionCheck()) return 0;
        std::vector<engine::Reader> files;
        std::vector<engine::Rect> places;
        for (jsize i = 0; i < count; i++) {
            files.push_back([f = fd[i]] { return read_fd(f); });
            places.push_back({r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]});
        }
        const uint8_t bg[3] = {uint8_t(background >> 16), uint8_t(background >> 8), uint8_t(background)};
        jmethodID report = env->GetMethodID(env->GetObjectClass(progress), "report", "(I)Z");
        return engine::merge(
            files, places, width, height, bg,
            [&](const void* p, size_t n) { write_fd(out_fd, p, n); },
            [&](int percent) {
                const bool go_on = env->CallBooleanMethod(progress, report, jint(percent));
                return go_on && !env->ExceptionCheck();
            });
    });
}

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM*, void*) { return JNI_VERSION_1_6; }
