// Karoları OpenGL ES 3.1 hesaplama gölgelendiricileriyle işler. Hesap, stitch.cpp'deki CPU yolunun aynısıdır:
// aynı koordinat yuvarlaması (1/32 piksel), aynı Lanczos çekirdeği, aynı piramit süzgeci.
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine {

struct GpuPhoto {
    const cv::Mat* pixels;  // CV_8UC3 ya da CV_16UC3
    const cv::Mat* seam;    // CV_32F
    const cv::Mat* gain;    // CV_32FC3
    cv::Rect low_box;
    cv::Matx33d from_canvas;
    cv::Point2d center;
    double half;
    const cv::Mat* shift;  // CV_32FC2, tuval pikseli cinsinden esneme; boş olabilir (elastic.h)
    cv::Rect shift_box;
    double shift_scale;    // tuval -> esneme haritası
};

struct GpuSettings {
    double k1, k2;   // mercek
    double low;      // küçük tuvalin ölçeği
    bool deep;       // çıktı kanal başına 16 bit
    int tile, margin, levels;
    uint64_t memory;  // fotoğraf dokuları için en çok bu kadar bayt
};

// Bütün çağrılar, attach() ile bağlanan tek bir iş parçacığından yapılmalıdır.
class Gpu {
public:
    static constexpr int kMaxLayers = 6;  // bir karoda bundan çok fotoğraf varsa CPU işler
    static constexpr int kSlots = 2;      // biri okunurken öteki hesaplansın

    // Aygıt desteklemiyorsa boş döner; hata fırlatmaz.
    static std::unique_ptr<Gpu> create(const std::vector<GpuPhoto>& photos, const GpuSettings& settings) noexcept;
    virtual ~Gpu() = default;
    virtual void attach() = 0;
    virtual void detach() = 0;
    // used: karoda görünen fotoğraflar. Hesap başlatılır, beklenmez.
    virtual void submit(int slot, cv::Point corner, const std::vector<int>& used) = 0;
    // Sonucu bekler. 8 bitte piksel başına bir, 16 bitte iki uint32: R | G<<8 | B<<16 | dolu<<24 / R | G<<16, B | dolu<<16.
    virtual void read(int slot, std::vector<uint32_t>& out) = 0;
    virtual const std::string& name() const = 0;
};

}  // namespace engine
