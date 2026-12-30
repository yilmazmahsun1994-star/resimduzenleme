#include "engine.h"

#include <libheif/heif.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>

namespace engine {
namespace {

// ------------------------------------------------------------------ HEIF

struct ContextFree { void operator()(heif_context* p) const { heif_context_free(p); } };
struct HandleFree { void operator()(heif_image_handle* p) const { heif_image_handle_release(p); } };
struct ImageFree { void operator()(heif_image* p) const { heif_image_release(p); } };
struct OptionsFree { void operator()(heif_decoding_options* p) const { heif_decoding_options_free(p); } };

void check(const heif_error& e) {
    if (e.code == heif_error_Ok) return;
    const bool memory = e.code == heif_error_Memory_allocation_error;
    throw Error(memory ? ErrorCode::Memory : ErrorCode::Decode, e.message ? e.message : "");
}

struct Source {
    std::unique_ptr<heif_context, ContextFree> context;
    std::unique_ptr<heif_image_handle, HandleFree> handle;
    Info info;
};

Color read_color(const heif_image_handle* handle) {
    Color color;
    if (const size_t size = heif_image_handle_get_raw_color_profile_size(handle); size >= 128) {
        color.icc.resize(size);
        check(heif_image_handle_get_raw_color_profile(handle, color.icc.data()));
        if (std::memcmp(color.icc.data() + 16, "RGB ", 4) == 0) return color;
        color.icc.clear();  // gri tonlama profili RGB PNG'ye gömülemez
    }
    heif_color_profile_nclx* nclx = nullptr;
    if (heif_image_handle_get_nclx_color_profile(handle, &nclx).code == heif_error_Ok && nclx) {
        const int p = nclx->color_primaries, t = nclx->transfer_characteristics;
        heif_nclx_color_profile_free(nclx);
        const bool srgb = p == 1 && (t == 1 || t == 6 || t == 13);
        if (p != 2 && t != 2 && !srgb) { color.primaries = p; color.transfer = t; }
    }
    return color;
}

// Biçim denetimi dosya uzantısına değil içeriğe bakar.
Source open(const Bytes& file) {
    if (file.size() > 2 && file[0] == 0xff && file[1] == 0xd8) throw Error(ErrorCode::Jpeg, "");
    if (file.size() < 12 || std::memcmp(file.data() + 4, "ftyp", 4) != 0) throw Error(ErrorCode::NotHeif, "");

    Source s;
    s.context.reset(heif_context_alloc());
    check(heif_context_read_from_memory_without_copy(s.context.get(), file.data(), file.size(), nullptr));
    heif_image_handle* handle = nullptr;
    check(heif_context_get_primary_image_handle(s.context.get(), &handle));
    s.handle.reset(handle);
    s.info.width = heif_image_handle_get_width(handle);
    s.info.height = heif_image_handle_get_height(handle);
    s.info.bits = std::max(8, heif_image_handle_get_luma_bits_per_pixel(handle));
    s.info.color = read_color(handle);
    return s;
}

uint32_t u32(const Bytes& d, size_t p) {
    return p + 4 <= d.size() ? uint32_t(d[p]) << 24 | d[p + 1] << 16 | d[p + 2] << 8 | d[p + 3] : 0;
}

// ICC profilindeki etiketin içeriği; yoksa ya da bozuksa boş.
Bytes icc_tag(const Bytes& icc, const char* name) {
    for (size_t i = 0, p = 132; i < std::min<uint32_t>(u32(icc, 128), 100); i++, p += 12) {
        if (p + 12 > icc.size() || std::memcmp(&icc[p], name, 4) != 0) continue;
        const size_t at = u32(icc, p + 4), size = u32(icc, p + 8);
        if (at > icc.size() || size > icc.size() - at) return {};
        return {icc.begin() + ptrdiff_t(at), icc.begin() + ptrdiff_t(at + size)};
    }
    return {};
}

// ------------------------------------------------------------------ Lanczos-3

struct Taps { int index[6]; float weight[6]; };

std::vector<Taps> lanczos(int from, int to) {
    const auto sinc = [](double x) { return x == 0 ? 1.0 : std::sin(M_PI * x) / (M_PI * x); };
    std::vector<Taps> taps(to);
    for (int i = 0; i < to; i++) {
        const double center = (i + 0.5) * from / to - 0.5;
        const int first = static_cast<int>(std::floor(center)) - 2;
        double w[6], sum = 0;
        for (int k = 0; k < 6; k++) {
            const double d = center - (first + k);
            w[k] = std::abs(d) < 3 ? sinc(d) * sinc(d / 3) : 0;
            sum += w[k];
        }
        for (int k = 0; k < 6; k++) {
            taps[i].index[k] = std::clamp(first + k, 0, from - 1);
            taps[i].weight[k] = static_cast<float>(w[k] / sum);
        }
    }
    return taps;
}

template <class T>
std::vector<T> enlarge_pixels(const std::vector<T>& src, int w, int h, int W, int H, float max) {
    std::vector<T> out(size_t(W) * H * 3);
    const auto tx = lanczos(w, W), ty = lanczos(h, H);
    std::map<int, std::vector<float>> rows;  // yatayda büyütülmüş son birkaç satır
    const auto row = [&](int y) -> const float* {
        auto [it, fresh] = rows.try_emplace(y);
        if (fresh) {
            it->second.resize(size_t(W) * 3);
            const T* s = src.data() + size_t(y) * w * 3;
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++) {
                    float v = 0;
                    for (int k = 0; k < 6; k++) v += s[size_t(tx[x].index[k]) * 3 + c] * tx[x].weight[k];
                    it->second[size_t(x) * 3 + c] = v;
                }
        }
        return it->second.data();
    };
    for (int y = 0; y < H; y++) {
        const Taps& t = ty[y];
        rows.erase(rows.begin(), rows.lower_bound(t.index[0]));
        const float* r[6];
        for (int k = 0; k < 6; k++) r[k] = row(t.index[k]);
        T* o = out.data() + size_t(y) * W * 3;
        for (size_t i = 0; i < size_t(W) * 3; i++) {
            float v = 0;
            for (int k = 0; k < 6; k++) v += r[k][i] * t.weight[k];
            o[i] = static_cast<T>(std::clamp(v, 0.f, max) + 0.5f);
        }
    }
    return out;
}

// ------------------------------------------------------------------ PNG

class PngWriter {
public:
    PngWriter(const Sink& sink, int width, int height, bool deep, int bits, const Color& color)
        : sink_(sink), bpp_(deep ? 6 : 3), row_bytes_(size_t(width) * bpp_), prev_(row_bytes_), out_(1 << 20) {
        for (int f = 0; f < 5; f++) { lines_[f].resize(row_bytes_ + 1); lines_[f][0] = uint8_t(f); }
        sink_("\x89PNG\r\n\x1a\n", 8);
        uint8_t header[13] = {};
        put32(header, uint32_t(width));
        put32(header + 4, uint32_t(height));
        header[8] = deep ? 16 : 8;
        header[9] = 2;  // RGB
        chunk("IHDR", header, sizeof header);
        if (deep) {
            const uint8_t depth[3] = {uint8_t(bits), uint8_t(bits), uint8_t(bits)};
            chunk("sBIT", depth, 3);
        }
        if (!color.icc.empty()) {
            uLongf size = compressBound(color.icc.size());
            Bytes data(5 + size);
            std::memcpy(data.data(), "ICC\0\0", 5);
            if (compress(data.data() + 5, &size, color.icc.data(), color.icc.size()) != Z_OK)
                throw std::bad_alloc();
            chunk("iCCP", data.data(), 5 + size);
        } else if (color.primaries) {
            const uint8_t cicp[4] = {uint8_t(color.primaries), uint8_t(color.transfer), 0, 1};
            chunk("cICP", cicp, 4);
        } else {
            const uint8_t intent = 0;
            chunk("sRGB", &intent, 1);
        }
        if (deflateInit(&zip_, 6) != Z_OK) throw std::bad_alloc();
        zip_.next_out = out_.data();
        zip_.avail_out = uInt(out_.size());
    }
    ~PngWriter() { deflateEnd(&zip_); }
    PngWriter(const PngWriter&) = delete;
    PngWriter& operator=(const PngWriter&) = delete;

    size_t row_bytes() const { return row_bytes_; }

    void row(const uint8_t* cur) {
        const Bytes& line = lines_[filter(cur)];
        zip_.next_in = const_cast<uint8_t*>(line.data());
        zip_.avail_in = uInt(line.size());
        while (zip_.avail_in) {
            deflate(&zip_, Z_NO_FLUSH);
            if (!zip_.avail_out) flush();
        }
        std::memcpy(prev_.data(), cur, row_bytes_);
    }

    void finish() {
        while (deflate(&zip_, Z_FINISH) != Z_STREAM_END) flush();
        flush();
        chunk("IEND", nullptr, 0);
    }

private:
    static void put32(uint8_t* p, uint32_t v) {
        for (int i = 0; i < 4; i++) p[i] = uint8_t(v >> (24 - 8 * i));
    }

    void chunk(const char* type, const uint8_t* data, size_t size) {
        uint8_t head[8], tail[4];
        put32(head, uint32_t(size));
        std::memcpy(head + 4, type, 4);
        uLong crc = crc32(0, head + 4, 4);
        if (size) crc = crc32(crc, data, uInt(size));
        put32(tail, uint32_t(crc));
        sink_(head, 8);
        if (size) sink_(data, size);
        sink_(tail, 4);
    }

    void flush() {
        if (const size_t used = out_.size() - zip_.avail_out) chunk("IDAT", out_.data(), used);
        zip_.next_out = out_.data();
        zip_.avail_out = uInt(out_.size());
    }

    // PNG'nin beş kayıpsız satır filtresini dener, en iyi sıkışacak olanı seçer.
    int filter(const uint8_t* cur) {
        const uint8_t* prev = prev_.data();
        uint8_t* out[5];
        for (int f = 0; f < 5; f++) out[f] = lines_[f].data() + 1;
        uint64_t sum[5] = {};
        for (size_t i = 0; i < row_bytes_; i++) {
            const int v = cur[i], b = prev[i];
            const int a = i >= bpp_ ? cur[i - bpp_] : 0, c = i >= bpp_ ? prev[i - bpp_] : 0;
            const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
            const int paeth = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
            const int guess[5] = {0, a, b, (a + b) >> 1, paeth};
            for (int f = 0; f < 5; f++) {
                const uint8_t d = uint8_t(v - guess[f]);
                out[f][i] = d;
                sum[f] += d < 128 ? d : 256 - d;
            }
        }
        return int(std::min_element(sum, sum + 5) - sum);
    }

    const Sink& sink_;
    size_t bpp_, row_bytes_;
    Bytes prev_, out_, lines_[5];
    z_stream zip_{};
};

// Kaynak satırını PNG bayt düzenine (16 bitte büyük-uçlu) yazar.
void copy_row(const Image& img, int y, uint8_t* target, bool deep) {
    const size_t n = size_t(img.info.width) * 3, from = y * n;
    if (!deep) {
        std::memcpy(target, img.px8.data() + from, n);
    } else if (!img.px16.empty()) {
        for (size_t i = 0; i < n; i++) {
            const uint16_t v = img.px16[from + i];
            target[2 * i] = uint8_t(v >> 8);
            target[2 * i + 1] = uint8_t(v);
        }
    } else {
        for (size_t i = 0; i < n; i++) target[2 * i] = target[2 * i + 1] = img.px8[from + i];  // v * 257
    }
}

}  // namespace

// -------------------------------------------------------------------- Dışa açık işlevler

Info probe(const Bytes& file) { return open(file).info; }

Image decode(const Bytes& file) {
    Source s = open(file);
    const bool deep = s.info.bits > 8;

    std::unique_ptr<heif_decoding_options, OptionsFree> options(heif_decoding_options_alloc());
    if (!options) throw std::bad_alloc();
    // Varsayılan davranış rengi sRGB'ye dönüştürüp geniş gamı/HDR'yi kırpar; özgün renk uzayında kal.
    options->output_image_nclx_profile_passthrough = 1;
    options->autocorrect_broken_input = 1;
    // Renk örneklerini en yakın komşuyla değil, her zaman ara değerle genişlet.
    options->color_conversion_options.preferred_chroma_upsampling_algorithm = heif_chroma_upsampling_bilinear;
    options->color_conversion_options.only_use_preferred_chroma_algorithm = 1;

    heif_image* raw = nullptr;
    check(heif_decode_image(s.handle.get(), &raw, heif_colorspace_RGB,
                            deep ? heif_chroma_interleaved_RRGGBB_LE : heif_chroma_interleaved_RGB, options.get()));
    std::unique_ptr<heif_image, ImageFree> image(raw);

    size_t stride = 0;
    const uint8_t* data = heif_image_get_plane_readonly2(raw, heif_channel_interleaved, &stride);
    const int width = heif_image_get_width(raw, heif_channel_interleaved);
    const int height = heif_image_get_height(raw, heif_channel_interleaved);
    if (!data || width != s.info.width || height != s.info.height)
        throw Error(ErrorCode::Decode, "unexpected image size");

    Image out;
    out.info = std::move(s.info);
    const size_t n = size_t(width) * 3;
    if (!deep) {
        out.px8.resize(n * height);
        for (int y = 0; y < height; y++) std::memcpy(&out.px8[y * n], data + y * stride, n);
        return out;
    }
    // max -> 65535 ölçeklemesi yuvarlamayla birebir geri döndürülebilir; bilgi kaybı yoktur.
    const uint32_t max = (1u << heif_image_get_bits_per_pixel_range(raw, heif_channel_interleaved)) - 1;
    out.px16.resize(n * height);
    for (int y = 0; y < height; y++) {
        const uint8_t* p = data + y * stride;
        for (size_t i = 0; i < n; i++) {
            const uint32_t v = p[2 * i] | p[2 * i + 1] << 8;
            out.px16[y * n + i] = uint16_t((v * 65535u + max / 2) / max);
        }
    }
    return out;
}

Image enlarge(Image image, int width, int height) {
    const int w = image.info.width, h = image.info.height;
    if (w == width && h == height) return image;
    if (width < w || height < h) throw Error(ErrorCode::Decode, "refusing to shrink");
    if (!image.px8.empty()) image.px8 = enlarge_pixels(image.px8, w, h, width, height, 255.f);
    else image.px16 = enlarge_pixels(image.px16, w, h, width, height, 65535.f);
    image.info.width = width;
    image.info.height = height;
    return image;
}

std::string color_label(const Color& color) {
    if (!color.icc.empty()) {
        const Bytes d = icc_tag(color.icc, "desc");
        const bool unicode = d.size() >= 28 && std::memcmp(d.data(), "mluc", 4) == 0;
        const size_t from = unicode ? size_t(u32(d, 24)) + 1 : 12;
        const size_t size = std::min<size_t>(unicode ? u32(d, 20) : u32(d, 8), 128);
        std::string name;
        for (size_t q = from; q < from + size && q < d.size(); q += unicode ? 2 : 1)
            if (d[q] >= 32 && d[q] < 127) name += char(d[q]);
        return name.empty() ? "ICC" : name;
    }
    if (!color.primaries) return "sRGB";
    std::string name = color.primaries == 1 ? "BT.709" : color.primaries == 9 ? "BT.2020"
                     : color.primaries == 11 ? "DCI-P3" : color.primaries == 12 ? "Display P3" : "CICP";
    if (color.transfer == 16) name += " HDR (PQ)";
    if (color.transfer == 18) name += " HDR (HLG)";
    return name;
}

Bytes color_key(const Color& color) {
    if (color.icc.empty()) return {uint8_t(color.primaries), uint8_t(color.transfer)};
    if (color_label(color).rfind("sRGB", 0) == 0) return {0, 0};  // etiketsiz sRGB ile aynı
    if (!icc_tag(color.icc, "A2B0").empty()) return color.icc;  // tablolu profil: tamamı önemli
    Bytes key;
    for (const char* name : {"rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC"}) {
        const Bytes tag = icc_tag(color.icc, name);
        if (tag.empty()) return color.icc;
        key.insert(key.end(), tag.begin(), tag.end());
    }
    return key;
}

Thumbnail thumbnail(const Image& image, int max_side) {
    const int w = image.info.width, h = image.info.height;
    const int step = std::max(1, (std::max(w, h) + max_side - 1) / max_side);
    Thumbnail t{std::max(1, w / step), std::max(1, h / step), {}};
    t.rgba.resize(size_t(t.width) * t.height * 4, 255);
    const int sx = std::min(step, w), sy = std::min(step, h);
    const uint64_t divisor = uint64_t(sx) * sy * (image.px16.empty() ? 1 : 257);
    for (int y = 0; y < t.height; y++)
        for (int x = 0; x < t.width; x++)
            for (int c = 0; c < 3; c++) {
                uint64_t sum = 0;
                for (int j = 0; j < sy; j++) {
                    const size_t p = (size_t(y * step + j) * w + size_t(x) * step) * 3 + c;
                    for (int i = 0; i < sx; i++) sum += image.px16.empty() ? image.px8[p + 3 * i] : image.px16[p + 3 * i];
                }
                t.rgba[(size_t(y) * t.width + x) * 4 + c] = uint8_t((sum + divisor / 2) / divisor);
            }
    return t;
}

int merge(const std::vector<Reader>& files, const std::vector<Rect>& rects, int width, int height,
          const uint8_t background[3], const Sink& sink, const Progress& progress) {
    if (files.empty() || files.size() != rects.size()) throw Error(ErrorCode::Decode, "nothing to merge");
    int bits = 8;
    Color color;
    for (size_t i = 0; i < files.size(); i++) {
        const Rect& r = rects[i];
        if (r.x < 0 || r.y < 0 || r.width < 1 || r.height < 1 || r.x > width - r.width || r.y > height - r.height)
            throw Error(ErrorCode::Decode, "photo outside of canvas");
        const Info info = probe(files[i]());
        bits = std::max(bits, info.bits);
        if (i == 0) color = info.color;
    }
    const bool deep = bits > 8;
    const size_t bpp = deep ? 6 : 3;
    PngWriter png(sink, width, height, deep, bits, color);

    Bytes empty(png.row_bytes()), row;
    for (size_t i = 0; i < empty.size(); i++) empty[i] = background[deep ? i / 2 % 3 : i % 3];

    // Her fotoğraf ilk satırına gelindiğinde çözülür, son satırından sonra bellekten atılır.
    std::map<size_t, Image> open_images;
    size_t decoded = 0;
    int last = -1;
    const auto report = [&](int y) {
        const int percent = int(50 * decoded / files.size() + 50 * int64_t(y) / height);
        if (percent != last && !progress(last = percent)) throw Error(ErrorCode::Cancelled, "");
    };
    for (int y = 0; y < height; y++) {
        row = empty;
        for (size_t i = 0; i < files.size(); i++) {
            const Rect& r = rects[i];
            if (y < r.y || y >= r.y + r.height) continue;
            auto it = open_images.find(i);
            if (it == open_images.end()) {
                it = open_images.emplace(i, enlarge(decode(files[i]()), r.width, r.height)).first;
                decoded++;
                report(y);
            }
            copy_row(it->second, y - r.y, &row[r.x * bpp], deep);
            if (y == r.y + r.height - 1) open_images.erase(it);
        }
        png.row(row.data());
        report(y);
    }
    png.finish();
    progress(100);
    return deep ? 16 : 8;
}

}  // namespace engine
