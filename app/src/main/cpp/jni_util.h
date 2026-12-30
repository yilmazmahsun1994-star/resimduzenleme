// JNI köprülerinin ortak yardımcıları.
#pragma once

#include "engine.h"

#include <jni.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <new>

namespace bridge {

using engine::Error;
using engine::ErrorCode;

// pread: aynı dosya birkaç iş parçacığından aynı anda okunabilir.
inline engine::Bytes read_fd(int fd) {
    engine::Bytes data;
    size_t used = 0;
    for (;;) {
        if (data.size() - used < (1 << 20)) data.resize(std::max<size_t>(data.size() * 2, 8 << 20));
        const ssize_t n = pread(fd, data.data() + used, data.size() - used, off_t(used));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw Error(ErrorCode::Io, "read");
        if (n == 0) break;
        used += size_t(n);
    }
    data.resize(used);
    return data;
}

inline void write_fd(int fd, const void* data, size_t size) {
    auto p = static_cast<const char*>(data);
    while (size) {
        const ssize_t n = write(fd, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Error(ErrorCode::Io, "write");
        p += n;
        size -= size_t(n);
    }
}

inline void raise(JNIEnv* env, ErrorCode code, const char* detail) {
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

inline jbyteArray to_java(JNIEnv* env, const std::vector<uint8_t>& v) {
    jbyteArray a = env->NewByteArray(jsize(v.size()));
    if (a) env->SetByteArrayRegion(a, 0, jsize(v.size()), reinterpret_cast<const jbyte*>(v.data()));
    return a;
}

}  // namespace bridge
