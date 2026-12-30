// Motoru Android olmadan sınamak için küçük komut satırı aracı.
//   merge_cli info DOSYA
//   merge_cli raw DOSYA ÇIKTI            (çözülen pikseller; 10 bitte özgün ölçekte)
//   merge_cli merge ÇIKTI GENİŞLİK YÜKSEKLİK R G B [DOSYA X Y W H]...
#include "engine.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

static engine::Bytes read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

int main(int argc, char** argv) try {
    if (argc == 3) {
        const auto image = engine::decode(read_file(argv[2]));
        std::printf("%d %d %d %s\n", image.info.width, image.info.height, image.info.bits,
                    engine::color_label(image.info.color).c_str());
        for (const uint8_t b : engine::color_key(image.info.color)) std::printf("%02x", b);
        std::printf("\n");
        return 0;
    }
    if (argc == 4) {
        const auto image = engine::decode(read_file(argv[2]));
        auto deep = image.px16;
        const uint32_t max = (1u << image.info.bits) - 1;
        for (auto& v : deep) v = uint16_t((v * max + 32767) / 65535);
        std::ofstream out(argv[3], std::ios::binary);
        out.write(reinterpret_cast<const char*>(image.px8.data()), std::streamsize(image.px8.size()));
        out.write(reinterpret_cast<const char*>(deep.data()), std::streamsize(deep.size() * 2));
        return out.flush() ? 0 : 1;
    }
    if (argc < 13) return 2;
    std::vector<engine::Reader> files;
    std::vector<engine::Rect> rects;
    for (int i = 8; i + 4 < argc; i += 5) {
        files.push_back([path = std::string(argv[i])] { return read_file(path); });
        rects.push_back({std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4])});
    }
    const uint8_t bg[3] = {uint8_t(std::atoi(argv[5])), uint8_t(std::atoi(argv[6])), uint8_t(std::atoi(argv[7]))};
    std::ofstream out(argv[2], std::ios::binary);
    engine::merge(files, rects, std::atoi(argv[3]), std::atoi(argv[4]), bg,
                  [&](const void* p, size_t n) { out.write(static_cast<const char*>(p), std::streamsize(n)); },
                  [](int) { return true; });
    return out.flush() ? 0 : 1;
} catch (const engine::Error& e) {
    std::fprintf(stderr, "HATA %d %s\n", int(e.code), e.what());
    return 10 + int(e.code);
}
