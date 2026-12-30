// Büyük bir nesnenin örtüşen parça fotoğraflarını hizalayıp dikişsiz tek görsel yapar.
#pragma once

#include "engine.h"

#include <memory>

namespace engine {

struct StitchInfo {
    int width = 0, height = 0;  // bütün fotoğrafları kapsayan tuval
    Rect inner{};               // boş köşe içermeyen en büyük dikdörtgen
    int bits = 8;               // kaynakların kanal başına bit sayısı
    bool bent = false;          // fotoğraflar birbirine uyması için esnetildi; error o zaman anlamsızdır
    double error = 0;           // örtüşen noktalar arasındaki ortalama (RMS) kayma, fotoğraf pikseli
    Thumbnail preview;          // tuvalin tamamı; boş köşelerde alfa 0
};

enum class GpuUse {
    Auto,  // GPU doğru ve yeterince hızlıysa CPU çekirdekleriyle birlikte çalışır
    Off,
    Only,  // yalnızca sınama için
};

struct RenderStats {
    int cpu_tiles = 0, gpu_tiles = 0;
    std::string gpu;  // kullanıldıysa adı
};

class Stitcher {
public:
    // elastic: derinlikli sahnelerde kalan kaymayı ölçüp fotoğrafları birbirine uyacak biçimde esnetir (elastic.h).
    // Çözülen fotoğraflar bellek yerine cache_dir içindeki (hemen adı silinen) geçici dosyalarda durur.
    // Örtüşmeyen fotoğraf varsa NoOverlap hatasının ayrıntısı 0'dan başlayan sıra numaralarıdır: "1,3".
    static std::unique_ptr<Stitcher> align(const std::vector<Reader>& files, const std::string& cache_dir,
                                           const Progress& progress, bool elastic = false);
    virtual ~Stitcher() = default;
    virtual const StitchInfo& info() const = 0;
    // Tuvalin verilen bölümünü tam çözünürlükte PNG olarak yazar; kanal başına bit sayısını döndürür.
    virtual int render(const Rect& area, const uint8_t background[3], const Sink& sink,
                       const Progress& progress, GpuUse gpu = GpuUse::Auto, RenderStats* stats = nullptr) const = 0;
};

}  // namespace engine
