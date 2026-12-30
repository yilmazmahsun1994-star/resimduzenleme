// HEIF çözme, kayıpsız yerleştirme ve akışlı PNG yazımı. Android'e bağımlı değildir;
// aynı kod test aracında (tests/merge_cli.cpp) masaüstünde de derlenir.
#pragma once

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine {

enum class ErrorCode : int { NotHeif = 1, Jpeg = 2, Decode = 3, Memory = 4, Io = 5, Cancelled = 6,
                              NoOverlap = 7, Tilted = 8 };  // son ikisi: dikişsiz birleştirme

struct Error : std::runtime_error {
    ErrorCode code;
    Error(ErrorCode c, const std::string& detail) : std::runtime_error(detail), code(c) {}
};

struct Color {
    std::vector<uint8_t> icc;  // gömülü profil, varsa
    int primaries = 0;         // yalnızca ICC yoksa ve sRGB değilse dolu (H.273 kodları)
    int transfer = 0;
};

struct Info {
    int width = 0, height = 0, bits = 8;
    Color color;
};

// 8 bit kaynak px8'de; 10/12 bit kaynak tam 16 bit ölçeğe yayılmış olarak px16'da durur.
struct Image {
    Info info;
    std::vector<uint8_t> px8;
    std::vector<uint16_t> px16;
};

struct Rect { int x, y, width, height; };

using Bytes = std::vector<uint8_t>;
using Reader = std::function<Bytes()>;
using Sink = std::function<void(const void*, size_t)>;
using Progress = std::function<bool(int percent)>;  // false: iptal

Info probe(const Bytes& file);
uint64_t decode_cost(const Info& info);  // decode() sırasında gereken yaklaşık bellek (bayt)
Image decode(const Bytes& file);
Image enlarge(Image image, int width, int height);
std::string color_label(const Color& color);
// Renkleri aynı yorumlatan profillerde aynı olan bayt dizisi (ad, telif gibi alanlar sayılmaz).
Bytes color_key(const Color& color);

struct Thumbnail { int width, height; std::vector<uint8_t> rgba; };
Thumbnail thumbnail(const Image& image, int max_side);

// Fotoğrafları verilen dikdörtgenlere yerleştirip PNG olarak yazar; kanal başına bit sayısını döndürür.
// Boyutu dikdörtgenle aynı olan fotoğrafın pikselleri değişmeden geçer.
int merge(const std::vector<Reader>& files, const std::vector<Rect>& rects, int width, int height,
          const uint8_t background[3], const Sink& sink, const Progress& progress);

}  // namespace engine
