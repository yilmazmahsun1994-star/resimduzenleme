// İşi bütün çekirdeklere dağıtan ve boş belleği ölçen yardımcılar.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace engine {

inline int cores() { return std::clamp(int(std::thread::hardware_concurrency()), 1, 32); }

// Başka uygulamalar kapatılmadan kullanılabilecek bellek (bayt).
inline uint64_t available_memory() {
    unsigned long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof line, f) && std::sscanf(line, "MemAvailable: %llu", &kb) != 1) {}
        std::fclose(f);
    }
    return kb ? uint64_t(kb) * 1024 : uint64_t(1) << 30;
}

// Her biri `bytes` bellek isteyen işlerden kaçı aynı anda yürüyebilir? Boş belleğin en çok %60'ı kullanılır.
inline int fitting(uint64_t bytes, int limit) {
    return int(std::clamp<uint64_t>(available_memory() / 10 * 6 / std::max<uint64_t>(bytes, 1), 1, uint64_t(std::max(limit, 1))));
}

// body(0..count-1) işlerini en çok `workers` iş parçacığında yürütür. tick(biten) çağıranın iş parçacığında,
// en az 0,1 saniyede bir çağrılır (JNI ilerleme bildirimi için); hata fırlatırsa kalan işler başlatılmaz.
template <class Body, class Tick>
void parallel(int count, int workers, const Body& body, const Tick& tick) {
    std::atomic<int> next{0}, finished{0};
    std::mutex lock;
    std::condition_variable changed;
    std::exception_ptr failure;
    int running = std::clamp(workers, 1, std::max(count, 1));
    std::vector<std::thread> threads;
    const auto work = [&] {
        for (int i; (i = next++) < count;) {
            try {
                body(i);
            } catch (...) {
                std::lock_guard guard(lock);
                if (!failure) failure = std::current_exception();
                next = count;
            }
            finished++;
            changed.notify_one();
        }
        std::lock_guard guard(lock);
        running--;
        changed.notify_one();
    };
    for (int i = 0, n = running; i < n; i++) {
        try {
            threads.emplace_back(work);
        } catch (...) {  // iş parçacığı açılamadı: olanlarla sürdür
            std::lock_guard guard(lock);
            running -= n - i;
            if (threads.empty()) failure = std::current_exception();
            break;
        }
    }
    for (std::unique_lock guard(lock); running > 0;) {
        changed.wait_for(guard, std::chrono::milliseconds(100));
        guard.unlock();
        try {
            tick(int(finished));
        } catch (...) {
            std::lock_guard again(lock);
            if (!failure) failure = std::current_exception();
            next = count;
        }
        guard.lock();
    }
    for (auto& t : threads) t.join();
    if (failure) std::rethrow_exception(failure);
}

template <class Body>
void parallel(int count, const Body& body) {
    if (count == 1 || cores() == 1) {
        for (int i = 0; i < count; i++) body(i);
    } else {
        parallel(count, cores(), body, [](int) {});
    }
}

}  // namespace engine
