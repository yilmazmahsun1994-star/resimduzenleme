// Tek düzleme oturmayan (derinlikli, eğri, elde çekilmiş) sahneler için esnek hizalama.
// Kaba hizalamadan sonra kalan kayma, örtüşen bölgede piksel piksel ölçülür; her fotoğraf buna göre esnetilir.
#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace engine {

struct ElasticLayer {
    cv::Rect box;     // küçültülmüş tuvalde kapladığı alan
    cv::Mat gray;     // CV_8U, kabaca hizalanmış görüntü
    cv::Mat covered;  // CV_8U, fotoğrafın dolu olduğu yer
};

struct ElasticPair {
    int a, b;
    std::vector<cv::Point2f> p, q;  // a ve b'deki aynı noktaların küçültülmüş tuvaldeki yerleri
};

struct ElasticField {
    cv::Mat shift;  // CV_32FC2
    cv::Mat harsh;  // CV_32F, 0-1: esnemenin sert ya da kuşkulu olduğu yer (nesne kenarları); dikiş buradan kaçınmalı
};

// Her katman için, kutusu boyutunda kayma alanı döndürür: tuvalin x noktasında katman x + shift(x)
// noktasından okunursa fotoğraflar örtüşen yerde birbirine oturur. Yalnızca bir fotoğrafın bulunduğu yerde kayma,
// örtüşme sınırından uzaklaştıkça sıfıra iner.
std::vector<ElasticField> elastic_fields(const std::vector<ElasticLayer>& layers, const std::vector<ElasticPair>& pairs,
                                         cv::Size canvas);

// Fotoğrafların yalnızca dikiş boyunca uyuşması yeterlidir. Dikişe yakın yerde (seam > 0) kaymayı korur, uzaklaştıkça
// yerine en yumuşak devamını koyar; böylece nesnelerin biçimi gereksiz yere bozulmaz. seam: CV_32F, 0-1.
cv::Mat relax_field(const cv::Mat& field, const cv::Mat& seam);

}  // namespace engine
