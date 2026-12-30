// Dikişsiz birleştirmeyi Android olmadan sınamak için araç.
//   [ELASTIC=1] [GPU=off|only] stitch_cli ÇIKTI.png full|inner GEÇİCİ_KLASÖR DOSYA...
#include "stitch.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

int main(int argc, char** argv) try {
    if (argc < 6) return 2;
    std::vector<engine::Reader> files;
    for (int i = 4; i < argc; i++)
        files.push_back([path = std::string(argv[i])] {
            std::ifstream f(path, std::ios::binary);
            return engine::Bytes{std::istreambuf_iterator<char>(f), {}};
        });
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t0 = now();
    const auto stitcher = engine::Stitcher::align(files, argv[3], [](int) { return true; }, std::getenv("ELASTIC") != nullptr);
    const double t1 = now();
    const auto& i = stitcher->info();
    const engine::Rect area = std::string(argv[2]) == "inner" ? i.inner : engine::Rect{0, 0, i.width, i.height};
    const std::string mode = std::getenv("GPU") ? std::getenv("GPU") : "";
    const auto use = mode == "off" ? engine::GpuUse::Off : mode == "only" ? engine::GpuUse::Only : engine::GpuUse::Auto;
    engine::RenderStats stats;
    std::ofstream out(argv[1], std::ios::binary);
    const uint8_t white[3] = {255, 255, 255};
    const int depth = stitcher->render(area, white, [&](const void* p, size_t n) {
        out.write(static_cast<const char*>(p), std::streamsize(n));
    }, [](int) { return true; }, use, &stats);
    std::printf("%d %d %d %d %d %d %d %.4f %.2f %.2f %d %d %s\n", i.width, i.height, area.x, area.y, area.width, area.height, depth,
                i.error, t1 - t0, now() - t1, stats.cpu_tiles,
                stats.gpu_tiles, stats.gpu.c_str());
    return out.flush() ? 0 : 1;
} catch (const engine::Error& e) {
    std::fprintf(stderr, "HATA %d %s\n", int(e.code), e.what());
    return 10 + int(e.code);
}
