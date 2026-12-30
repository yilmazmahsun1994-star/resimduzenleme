// Kotlin (Engine.kt) ile motor arasındaki köprü.
#include "engine.h"

#include <jni.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <new>

namespace {

using engine::Error;
using engine::ErrorCode;

engine::Bytes read_fd(int fd) {
    engine::Bytes data;
    size_t used = 0;
    lseek(fd, 0, SEEK_SET);
    for (;;) {
        if (data.size() - used < (1 << 20)) data.resize(std::max<size_t>(data.size() * 2, 8 << 20));
        const ssize_t n = read(fd, data.data() + used, data.size() - used);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw Error(ErrorCode::Io, "read");
        if (n == 0) break;
        used += size_t(n);
    }
    data.resize(used);
    return data;
}

void write_fd(int fd, const void* data, size_t size) {
    auto p = static_cast<const char*>(data);
    while (size) {
        const ssize_t n = write(fd, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Error(ErrorCode::Io, "write");
        p += n;
        size -= size_t(n);
    }
}

void raise(JNIEnv* env, ErrorCode code, const char* detail) {
    if (env->ExceptionCheck()) return;
    jclass type = env->FindClass("com/heifbirlestirici/EngineException");
    jmethodID init = env->GetMethodID(type, "<init>", "(ILjava/lang/String;)V");
    env->Throw(static_cast<jthrowable>(env->NewObject(type, init, jint(code), env->NewStringUTF(detail))));
}

template <class F>
auto guarded(JNIEnv* env, F body) -> decltype(body()) {
    try {
        return body();
    } catch (const Error& e) {
        raise(env, e.code, e.what());
    } catch (const std::bad_alloc&) {
        raise(env, ErrorCode::Memory, "");
    } catch (const std::exception& e) {
        raise(env, ErrorCode::Decode, e.what());
    }
    return {};
}

jbyteArray to_java(JNIEnv* env, const std::vector<uint8_t>& v) {
    jbyteArray a = env->NewByteArray(jsize(v.size()));
    if (a) env->SetByteArrayRegion(a, 0, jsize(v.size()), reinterpret_cast<const jbyte*>(v.data()));
    return a;
}

}  // namespace

// Dönen dizi: [IntArray(genişlik, yükseklik, bit, önizleme g, önizleme y), String renk adı,
//              ByteArray renk kimliği, ByteArray önizleme RGBA]
extern "C" JNIEXPORT jobjectArray JNICALL
Java_com_heifbirlestirici_Engine_nativeInspect(JNIEnv* env, jobject, jint fd, jint max_side) {
    return guarded(env, [&]() -> jobjectArray {
        const auto image = engine::decode(read_fd(fd));
        const auto thumb = engine::thumbnail(image, max_side);
        const auto& info = image.info;
        auto key = info.color.icc;
        key.push_back(uint8_t(info.color.primaries));
        key.push_back(uint8_t(info.color.transfer));

        const jint numbers[5] = {info.width, info.height, info.bits, thumb.width, thumb.height};
        jintArray ints = env->NewIntArray(5);
        if (!ints) return nullptr;
        env->SetIntArrayRegion(ints, 0, 5, numbers);
        jobjectArray result = env->NewObjectArray(4, env->FindClass("java/lang/Object"), nullptr);
        if (!result) return nullptr;
        env->SetObjectArrayElement(result, 0, ints);
        env->SetObjectArrayElement(result, 1, env->NewStringUTF(engine::color_label(info.color).c_str()));
        env->SetObjectArrayElement(result, 2, to_java(env, key));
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
