// Bellekte bütün görseli tutmadan kayıpsız PNG yazar. Satırlar ~1 MB'lık bloklara ayrılır; bloklar bütün
// çekirdeklerde aynı anda süzülüp sıkıştırılır, sonra sırayla tek bir standart zlib akışı olarak yazılır.
#pragma once

#include "engine.h"
#include "parallel.h"

#include <zlib.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>

namespace engine {

class PngWriter {
public:
    PngWriter(const Sink& sink, int width, int height, bool deep, int bits, const Color& color)
        : sink_(sink), bpp_(deep ? 6 : 3), row_bytes_(size_t(width) * bpp_), left_(size_t(height)),
          block_rows_(std::max<size_t>(1, (1 << 20) / row_bytes_)),
          batch_rows_(std::min<size_t>(block_rows_ * size_t(cores()) * 2, left_)),
          pending_(row_bytes_ * (batch_rows_ + 1)) {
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
        const uint8_t zlib_header[2] = {0x78, 0x9c};
        chunk("IDAT", zlib_header, 2);
    }
    PngWriter(const PngWriter&) = delete;
    PngWriter& operator=(const PngWriter&) = delete;

    size_t row_bytes() const { return row_bytes_; }

    // Bir sonraki satırın yazılacağı yer; doldurulduktan sonra commit() çağrılır.
    uint8_t* next_row() { return pending_.data() + (filled_ + 1) * row_bytes_; }

    void commit() {
        if (++filled_ == batch_rows_ || filled_ == left_) flush();
    }

    void row(const uint8_t* cur) {
        std::memcpy(next_row(), cur, row_bytes_);
        commit();
    }

    void finish() {
        uint8_t tail[4];
        put32(tail, uint32_t(adler_));
        chunk("IDAT", tail, 4);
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

    struct Block { Bytes packed; uLong adler = 1; size_t raw = 0; };

    // pending_: önceki satır (ilkinde sıfır) + biriken satırlar.
    void flush() {
        const size_t count = (filled_ + block_rows_ - 1) / block_rows_;
        const bool last = filled_ == left_;
        std::vector<Block> blocks(count);
        parallel(int(count), [&](int i) {
            const size_t from = size_t(i) * block_rows_, to = std::min(from + block_rows_, filled_);
            blocks[size_t(i)] = pack(from, to, last && to == filled_);
        });
        for (const Block& b : blocks) {
            chunk("IDAT", b.packed.data(), b.packed.size());
            adler_ = adler32_combine(adler_, b.adler, z_off_t(b.raw));
        }
        std::memcpy(pending_.data(), pending_.data() + filled_ * row_bytes_, row_bytes_);
        left_ -= filled_;
        filled_ = 0;
    }

    Block pack(size_t from, size_t to, bool last) const {
        Bytes filtered((row_bytes_ + 1) * (to - from)), scratch((row_bytes_ + 1) * 5);
        for (size_t y = from; y < to; y++)
            filter(pending_.data() + y * row_bytes_, pending_.data() + (y + 1) * row_bytes_, scratch.data(),
                   filtered.data() + (y - from) * (row_bytes_ + 1));
        Block b;
        b.raw = filtered.size();
        b.adler = adler32_z(1, filtered.data(), filtered.size());
        z_stream zip{};
        // Süzülmüş fotoğrafta uzun tekrar yoktur: Z_RLE, tam aramaya göre işlemciyi 2-3 kat az yorar,
        // dosyayı yalnızca %1 kadar büyütür. Sıkıştırma her durumda kayıpsızdır.
        if (deflateInit2(&zip, 6, Z_DEFLATED, -15, 9, Z_RLE) != Z_OK) throw std::bad_alloc();
        b.packed.resize(deflateBound(&zip, uLong(filtered.size())) + 16);
        zip.next_in = filtered.data();
        zip.avail_in = uInt(filtered.size());
        zip.next_out = b.packed.data();
        zip.avail_out = uInt(b.packed.size());
        // Ara bloklar bayt sınırında biter; böylece uç uca eklenince tek akış olurlar.
        const int state = deflate(&zip, last ? Z_FINISH : Z_SYNC_FLUSH);
        const bool ok = !zip.avail_in && zip.avail_out && state == (last ? Z_STREAM_END : Z_OK);
        b.packed.resize(b.packed.size() - zip.avail_out);
        deflateEnd(&zip);
        if (!ok) throw Error(ErrorCode::Io, "deflate");
        return b;
    }

    // PNG'nin beş kayıpsız satır süzgecini dener, en iyi sıkışacak olanı seçer.
    void filter(const uint8_t* prev, const uint8_t* cur, uint8_t* scratch, uint8_t* out) const {
        const size_t n = row_bytes_, bpp = bpp_;
        uint8_t* line[5];
        for (int f = 0; f < 5; f++) { line[f] = scratch + size_t(f) * (n + 1); line[f][0] = uint8_t(f); }
        for (size_t i = 0; i < std::min(bpp, n); i++) {  // solunda piksel olmayan ilk piksel
            const uint8_t v = cur[i], b = prev[i];
            line[0][i + 1] = line[1][i + 1] = v;
            line[2][i + 1] = line[4][i + 1] = uint8_t(v - b);
            line[3][i + 1] = uint8_t(v - (b >> 1));
        }
        // Derleyicinin vektörleştirebilmesi için dalsız ve süzgeç başına ayrı döngü.
        const uint8_t *a = cur - bpp, *c = prev - bpp;
        std::memcpy(line[0] + 1, cur, n);
        uint8_t* __restrict o = line[1] + 1;
        for (size_t i = bpp; i < n; i++) o[i] = uint8_t(cur[i] - a[i]);
        o = line[2] + 1;
        for (size_t i = bpp; i < n; i++) o[i] = uint8_t(cur[i] - prev[i]);
        o = line[3] + 1;
        for (size_t i = bpp; i < n; i++) o[i] = uint8_t(cur[i] - ((a[i] + prev[i]) >> 1));
        o = line[4] + 1;
        for (size_t i = bpp; i < n; i++) {
            const int16_t x = a[i], y = prev[i], z = c[i];
            const int16_t yz = int16_t(y - z), xz = int16_t(x - z), both = int16_t(yz + xz);
            const int16_t pa = int16_t(yz < 0 ? -yz : yz), pb = int16_t(xz < 0 ? -xz : xz), pc = int16_t(both < 0 ? -both : both);
            const int16_t yorz = pb <= pc ? y : z;
            o[i] = uint8_t(cur[i] - ((pa <= pb) & (pa <= pc) ? x : yorz));
        }
        int best = 0;
        uint64_t lowest = ~uint64_t(0);
        for (int f = 0; f < 5; f++) {
            uint64_t sum = 0;
            const uint8_t* d = line[f] + 1;
            for (size_t i = 0; i < n;) {
                uint32_t part = 0;
                for (const size_t end = std::min(n, i + 65536); i < end; i++) {
                    const uint8_t negative = uint8_t(-d[i]);
                    part += d[i] < negative ? d[i] : negative;
                }
                sum += part;
            }
            if (sum < lowest) { lowest = sum; best = f; }
        }
        std::memcpy(out, line[best], n + 1);
    }

    const Sink& sink_;
    size_t bpp_, row_bytes_, left_, block_rows_, batch_rows_;
    Bytes pending_;
    size_t filled_ = 0;
    uLong adler_ = 1;
};

}  // namespace engine
