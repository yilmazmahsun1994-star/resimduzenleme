#include "elastic.h"
#include "parallel.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <cmath>

namespace engine {
namespace {

using cv::Mat;
using cv::Point2f;
using cv::Rect;

Mat spread(const Mat& one) {
    Mat two;
    cv::merge(std::vector<Mat>{one, one}, two);
    return two;
}

// Güvenilir yerlerdeki değerleri korur, boşlukları çevreden yumuşakça doldurur (it-çek piramidi).
Mat fill(const Mat& value, const Mat& weight) {
    std::vector<Mat> values{value.mul(spread(weight))}, weights{weight.clone()};
    while (std::min(values.back().cols, values.back().rows) > 2) {
        Mat v, w;
        cv::pyrDown(values.back(), v);
        cv::pyrDown(weights.back(), w);
        values.push_back(v);
        weights.push_back(w);
    }
    Mat result = values.back() / spread(cv::max(weights.back(), 1e-6f));
    for (int k = int(values.size()) - 2; k >= 0; k--) {
        const size_t i = size_t(k);
        Mat up;
        cv::pyrUp(result, up, values[i].size());
        const Mat own = values[i] / spread(cv::max(weights[i], 1e-6f));
        const Mat trust = spread(cv::min(weights[i] * 4, 1.f));
        result = own.mul(trust) + up.mul(cv::Scalar::all(1) - trust);
    }
    return result;
}

Mat grid(cv::Size size) {
    Mat g(size, CV_32FC2);
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++) g.at<Point2f>(y, x) = {float(x), float(y)};
    return g;
}

Mat read(const Mat& field, const Mat& where) {
    Mat out;
    cv::remap(field, out, where, {}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
}

// Işık farkını siler, koyu kumaş gibi az kontrastlı dokuyu öne çıkarır.
Mat normalize(const Mat& gray, const Mat& covered) {
    Mat f, m, mean, power, w;
    gray.convertTo(f, CV_32F);
    covered.convertTo(m, CV_32F, 1 / 255.0);
    cv::GaussianBlur(m, w, {}, 12);
    w = cv::max(w, 1e-3f);
    cv::GaussianBlur(f, f, {}, 0.8);  // sensör gürültüsü doku sanılmasın
    f = f.mul(m);
    cv::GaussianBlur(f, mean, {}, 12);
    cv::GaussianBlur(f.mul(f), power, {}, 12);
    mean /= w;
    Mat deviation;
    cv::sqrt(cv::max(power / w - mean.mul(mean), 0.f), deviation);
    Mat out = (f - mean) / (deviation + 9) * 48 + 128;
    out.setTo(128, covered == 0);
    out.convertTo(out, CV_8U);
    return out;
}

Mat steepness(const Mat& field) {
    Mat dx, dy, out;
    cv::Sobel(field, dx, CV_32F, 1, 0, 3, 1 / 8.0);
    cv::Sobel(field, dy, CV_32F, 0, 1, 3, 1 / 8.0);
    cv::transform(dx.mul(dx) + dy.mul(dy), out, cv::Matx12f(1, 1));
    cv::sqrt(out, out);
    return out;
}

// Geniş yumuşatma küçük ölçekte yapılır: sonuç neredeyse aynı, süre onda biri.
Mat soften(const Mat& m, double sigma) {
    const int shrink = std::max(1, int(sigma / 3));
    Mat out;
    if (shrink > 1) cv::resize(m, out, {(m.cols + shrink - 1) / shrink, (m.rows + shrink - 1) / shrink}, 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(shrink > 1 ? out : m, out, {}, sigma / shrink);
    if (shrink > 1) cv::resize(out, out, m.size(), 0, 0, cv::INTER_LINEAR);
    return out;
}

// Eğimi 1'i aşan kayma alanı kendi üstüne katlanır, aynı ayrıntı birkaç kez görünür. Dik yerler, eğim
// makul olana dek giderek genişleyen bir çevrede yumuşatılır; kalan alan değişmez.
void unfold(Mat& field) {
    constexpr float limit = 0.45f;
    for (double sigma = 4; sigma < 80; sigma *= 1.5) {
        Mat steep = steepness(field) > limit;
        if (!cv::countNonZero(steep)) return;
        const int reach = int(sigma * 1.5) | 1;
        cv::dilate(steep, steep, cv::getStructuringElement(cv::MORPH_RECT, {reach, reach}));
        Mat mix;
        steep.convertTo(mix, CV_32F, 1 / 255.0);
        mix = spread(soften(mix, sigma / 2));
        const Mat smooth = soften(field, sigma);
        field = field.mul(cv::Scalar::all(1) - mix) + smooth.mul(mix);
    }
}

struct Measured { Mat flow, trust; };  // CV_32FC2, CV_32F (0-1)

// Güvenilen ölçümlerden ve eşleşmelerden bütün alan için yumuşak bir tahmin.
Mat predict(cv::Size size, const Measured& known, const std::vector<Point2f>& p, const std::vector<Point2f>& q, float scale) {
    constexpr int cell = 4;
    const float seed = known.flow.empty() ? 0.3f : 0.02f;  // ölçüm yapıldıysa söz onundur
    const cv::Size small((size.width + cell - 1) / cell, (size.height + cell - 1) / cell);
    Mat value = Mat::zeros(small, CV_32FC2), weight = Mat::zeros(small, CV_32F);
    if (!known.flow.empty()) {
        cv::resize(known.trust, weight, small, 0, 0, cv::INTER_AREA);
        cv::resize(known.flow.mul(spread(known.trust)), value, small, 0, 0, cv::INTER_AREA);
    }
    for (size_t i = 0; i < p.size(); i++) {
        const Point2f at = p[i] * scale;
        if (at.x < 0 || at.y < 0 || int(at.x) / cell >= small.width || int(at.y) / cell >= small.height) continue;
        const cv::Point c(int(at.x) / cell, int(at.y) / cell);
        value.at<Point2f>(c) += (q[i] - p[i]) * scale * seed;
        weight.at<float>(c) += seed;
    }
    const Mat mean = value / spread(cv::max(weight, 1e-6f));
    Mat full = fill(mean, cv::min(weight, 1.f)), out;
    cv::GaussianBlur(full, full, {}, 1.5);
    cv::resize(full, out, size, 0, 0, cv::INTER_LINEAR);
    return out;
}

struct Plane {
    cv::Matx33d h;
    std::vector<Point2f> support;
};

// Sahnedeki düz yüzeyleri (masa, kutunun üstü, duvar) eşleşmelerden tek tek çıkarır. Bir düzlemin kayması,
// eşleşme bulunmayan yerlerine de doğru uzanır.
std::vector<Plane> find_planes(std::vector<Point2f> p, std::vector<Point2f> q, cv::Size size) {
    std::vector<Plane> planes;
    const double wide = std::hypot(size.width, size.height);
    for (int round = 0; round < 10 && planes.size() < 6 && p.size() >= 12; round++) {
        Mat inliers;
        const Mat found = cv::findHomography(p, q, cv::RANSAC, 0.0015 * wide, inliers, 3000, 0.999);
        if (found.empty() || cv::countNonZero(inliers) < 12) break;
        Plane plane;
        std::vector<Point2f> to, rest_p, rest_q;
        for (size_t i = 0; i < p.size(); i++) {
            const bool in = inliers.at<uchar>(int(i));
            (in ? plane.support : rest_p).push_back(p[i]);
            (in ? to : rest_q).push_back(q[i]);
        }
        p = std::move(rest_p);
        q = std::move(rest_q);
        // Dar bir öbekten çıkan düzlem dışarıya güvenle uzatılamaz.
        const cv::RotatedRect spread_of = cv::minAreaRect(plane.support);
        if (std::min(spread_of.size.width, spread_of.size.height) < 0.03 * wide) continue;
        plane.h = cv::Matx33d(found);
        planes.push_back(std::move(plane));
    }
    return planes;
}

// Her noktaya, iki fotoğrafı orada en iyi örtüştüren tahmini seçer: yumuşak tahmin ya da düzlemlerden biri.
Mat choose(const Mat& a, const Mat& b, const Mat& covered_a, const Mat& covered_b, const Mat& smooth,
           const std::vector<Plane>& planes, float scale) {
    const cv::Size size = a.size();
    const Mat base = grid(size);
    const float wide = float(std::hypot(size.width, size.height));
    Mat best, result = smooth.clone();
    const auto consider = [&](const Mat& flow, const Mat& doubt, bool plane) {
        Mat moved, inside, cost, broad;
        cv::remap(b, moved, base + flow, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 128);
        cv::remap(covered_b, inside, base + flow, {}, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
        cv::absdiff(a, moved, cost);
        cost.convertTo(cost, CV_32F);
        cost = cv::min(cost, 80.f);
        cost.setTo(40, (inside == 0) | (covered_a == 0));
        broad = soften(cost, 0.012 * wide);
        cost = soften(cost, 0.004 * wide);
        if (plane) {
            // Kareli örtüde bir kare kaymış sahte düzlem de yerel olarak örtüşür. Görüntünün daha çoğunu tek başına
            // açıklayan düzlem gerçeğidir.
            Mat both;
            cv::bitwise_and(inside, covered_a, both);
            const double explained = double(cv::countNonZero((broad < 14) & both)) / std::max(1, cv::countNonZero(both));
            broad += 6 * (1 - explained);
        }
        cost = cost + broad * 1.5 + doubt;
        if (best.empty()) { best = cost; return; }
        const Mat wins = cost < best;
        cost.copyTo(best, wins);
        flow.copyTo(result, wins);
    };
    consider(smooth, Mat::ones(size, CV_32F) * 9, false);
    for (const Plane& plane : planes) {
        const cv::Matx33d h = cv::Matx33d(scale, 0, 0, 0, scale, 0, 0, 0, 1) * plane.h * cv::Matx33d(1 / scale, 0, 0, 0, 1 / scale, 0, 0, 0, 1);
        Mat to, distance, support(size, CV_8U, cv::Scalar(255));
        cv::perspectiveTransform(base, to, h);
        for (const Point2f& s : plane.support) cv::circle(support, cv::Point(s * scale), 2, 0, -1);
        cv::distanceTransform(support, distance, cv::DIST_L2, 5);
        consider(to - base, cv::min(distance * (20 / wide), 4.f), true);  // desteğinden uzaklaştıkça kuşku artar
    }
    cv::GaussianBlur(result, result, {}, 2);
    return result;
}

// a(x) ile b(x + akış(x)) aynı yeri gösterir; b önce tahminle a'nın üstüne taşınır, yalnızca kalan küçük fark aranır.
Mat refine_flow(const Mat& a, const Mat& b, const Mat& covered_a, const Mat& covered_b, const Mat& rough, Mat& rest) {
    const Mat base = grid(a.size()), where = base + rough;
    Mat near, inside;
    cv::remap(b, near, where, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 128);
    cv::remap(covered_b, inside, where, {}, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
    a.copyTo(near, inside == 0);
    Mat from = a.clone();
    near.copyTo(from, covered_a == 0);
    auto dis = cv::DISOpticalFlow::create(cv::DISOpticalFlow::PRESET_MEDIUM);
    dis->setFinestScale(0);
    dis->setPatchStride(4);
    dis->setGradientDescentIterations(24);
    dis->setVariationalRefinementIterations(5);
    dis->calc(from, near, rest);
    return rest + read(rough, base + rest);
}

// Ölçümün nerede doğru olduğunu tartar.
Mat judge(const Mat& there, const Mat& back, const Mat& rest, const Mat& from, const Mat& to, const Mat& here, const Mat& other) {
    const cv::Size size = there.size();
    const Mat base = grid(size), target = base + there, round = there + read(back, target);
    // Fotoğrafın kenarında yama yarım kalır, ölçüm oraya kadar güvenilmez.
    const Mat rim = Mat::ones(17, 17, CV_8U);
    Mat from_in, to_in, inside, moved, unlike, trust(size, CV_32F, cv::Scalar(0));
    cv::erode(from, from_in, rim, {-1, -1}, 1, cv::BORDER_CONSTANT, 0);
    cv::erode(to, to_in, rim, {-1, -1}, 1, cv::BORDER_CONSTANT, 0);
    cv::remap(to_in, inside, target, {}, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
    // Kaydırılan görüntü gerçekten benziyor mu?
    cv::remap(other, moved, target, {}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::absdiff(here, moved, unlike);
    unlike.convertTo(unlike, CV_32F);
    cv::GaussianBlur(unlike, unlike, {}, 3);
    // Tahminden çok uzaklaşan ölçüm, tekrar eden desende yandaki çizgiye atlamış olabilir.
    const float leap = float(0.008 * std::hypot(size.width, size.height));
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++) {
            if (!from_in.at<uchar>(y, x) || !inside.at<uchar>(y, x)) continue;
            const float miss = float(cv::norm(round.at<Point2f>(y, x)));  // gidip dönünce aynı yere gelmeli
            if (miss >= 3) continue;
            const float d = unlike.at<float>(y, x) / 30, l = float(cv::norm(rest.at<Point2f>(y, x))) / leap;
            trust.at<float>(y, x) = std::exp(-miss * miss / 2 - d * d - l * l);
        }
    cv::erode(trust, trust, Mat::ones(5, 5, CV_8U));
    // Çevresi doğrulanmayan küçük adacıklar çoğunlukla rastlantıdır.
    Mat sure = trust > 0.2, labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(sure, labels, stats, centers);
    std::vector<char> small(static_cast<size_t>(count));
    for (int i = 1; i < count; i++) small[size_t(i)] = stats.at<int>(i, cv::CC_STAT_AREA) < 0.0015 * size.area();
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++)
            if (small[size_t(labels.at<int>(y, x))]) trust.at<float>(y, x) = 0;
    // Kanıtlanamayan yerde tahminin kendisi hiç yoktan iyidir.
    Mat seen;
    cv::bitwise_and(from_in, inside, seen);
    cv::max(trust, 0.01f, trust);
    trust.setTo(0, seen == 0);
    return trust;
}

// İki yönde birden ölçer. Güvenilen bölgeler her turda dışa doğru büyür: önce yarı ölçekte, sonra tam ölçekte.
std::pair<Measured, Measured> measure(const Mat& a, const Mat& b, const Mat& covered_a, const Mat& covered_b,
                                      const std::vector<Point2f>& p, const std::vector<Point2f>& q) {
    Measured ab, ba;
    float before = 1;
    const std::vector<Plane> planes_ab = find_planes(p, q, a.size()), planes_ba = find_planes(q, p, a.size());
    for (const float scale : {0.5f, 0.5f, 1.f}) {
        Mat ia = a, ib = b, ca = covered_a, cb = covered_b;
        if (scale < 1) {
            cv::resize(a, ia, {}, scale, scale, cv::INTER_AREA);
            cv::resize(b, ib, ia.size(), 0, 0, cv::INTER_AREA);
            cv::resize(covered_a, ca, ia.size(), 0, 0, cv::INTER_NEAREST);
            cv::resize(covered_b, cb, ia.size(), 0, 0, cv::INTER_NEAREST);
        }
        for (Measured* m : {&ab, &ba})
            if (!m->flow.empty()) m->flow *= scale / before;
        Mat rough[2], rest[2], flow[2];
        parallel(2, [&](int way) {
            const bool there = way == 0;
            const Mat &from = there ? ia : ib, &to = there ? ib : ia, &cf = there ? ca : cb, &ct = there ? cb : ca;
            Mat& r = rough[way];
            r = there ? predict(ia.size(), ab, p, q, scale) : predict(ia.size(), ba, q, p, scale);
            if (scale < 1) r = choose(from, to, cf, ct, r, there ? planes_ab : planes_ba, scale);
            flow[way] = refine_flow(from, to, cf, ct, r, rest[way]);
        });
        parallel(2, [&](int way) {
            if (way == 0) ab = {flow[0], judge(flow[0], flow[1], rest[0], ca, cb, ia, ib)};
            else ba = {flow[1], judge(flow[1], flow[0], rest[1], cb, ca, ib, ia)};
        });
        before = scale;
    }
    return {ab, ba};
}

}  // namespace

std::vector<ElasticField> elastic_fields(const std::vector<ElasticLayer>& layers, const std::vector<ElasticPair>& pairs,
                                         cv::Size canvas) {
    const int n = int(layers.size());
    std::vector<Mat> image(static_cast<size_t>(n));
    parallel(n, [&](int i) { image[size_t(i)] = normalize(layers[size_t(i)].gray, layers[size_t(i)].covered); });

    // Her komşu için bu katmanın kutusunda tanımlı akış
    struct Neighbor { int other; Mat flow, doubt; };
    std::vector<std::vector<Neighbor>> neighbors(static_cast<size_t>(n));
    std::mutex lock;
    parallel(int(pairs.size()), [&](int index) {
        const ElasticPair& pair = pairs[size_t(index)];
        const ElasticLayer &A = layers[size_t(pair.a)], &B = layers[size_t(pair.b)];
        // Kayma büyükse aynı nesne öteki kutunun kenarına düşer: ortak alan iki kutunun kesişiminden geniş tutulur.
        const Rect box = A.box & B.box;
        if (box.width < 24 || box.height < 24) return;
        const auto part = [&](const Mat& m, const ElasticLayer& l) { return m(box - l.box.tl()); };
        std::vector<Point2f> p, q;
        for (size_t i = 0; i < pair.p.size(); i++) {
            p.push_back(pair.p[i] - Point2f(box.tl()));
            q.push_back(pair.q[i] - Point2f(box.tl()));
        }
        const Mat ia = part(image[size_t(pair.a)], A), ib = part(image[size_t(pair.b)], B);
        const Mat ca = part(A.covered, A), cb = part(B.covered, B);
        const auto [ab, ba] = measure(ia, ib, ca, cb, p, q);
        const auto settle = [&](const Measured& m, const ElasticLayer& layer) {
            // Güvenilmeyen yer (örtülen köşe, desensiz alan) çevresinden doldurulur.
            const Rect at = box - layer.box.tl();
            Mat value = Mat::zeros(layer.box.size(), CV_32FC2), weight = Mat::zeros(layer.box.size(), CV_32F), doubt = weight.clone(), open;
            m.flow.copyTo(value(at));
            m.trust.copyTo(weight(at));
            Mat smooth = fill(value, weight);
            cv::GaussianBlur(smooth, smooth, {}, 4);
            cv::bitwise_and(ca, cb, open);
            Mat(1 - m.trust).copyTo(doubt(at), open);
            return std::pair{smooth, doubt};
        };
        const auto [fa, da] = settle(ab, A);
        const auto [fb, db] = settle(ba, B);
        std::lock_guard guard(lock);
        neighbors[size_t(pair.a)].push_back({pair.b, fa, da});
        neighbors[size_t(pair.b)].push_back({pair.a, fb, db});
    });

    // Ağırlık: fotoğrafın bitip başkasının sürdüğü sınırda 0, içeri doğru artar. İçeride eşitlenir ki kaymayı iki
    // fotoğraf yarı yarıya paylaşsın ve düz çizgiler kıvrılmasın.
    double longest = 0;
    for (const auto& list : neighbors)
        for (const Neighbor& k : list) {
            const cv::Scalar mean = cv::mean(cv::abs(k.flow));
            longest = std::max(longest, std::hypot(mean[0], mean[1]));
        }
    const float reach = float(std::clamp(8 * longest, 40.0, 400.0));
    Mat any = Mat::zeros(canvas, CV_8U);
    for (const ElasticLayer& l : layers) any(l.box) |= l.covered;
    std::vector<Mat> weight(static_cast<size_t>(n));
    parallel(n, [&](int i) {
        const ElasticLayer& l = layers[size_t(i)];
        Mat other = any.clone();
        other(l.box).setTo(0, l.covered);
        Mat d;
        cv::distanceTransform(other == 0, d, cv::DIST_L2, 5);
        d.setTo(0, other);
        // Hiçbir fotoğrafın olmadığı yer de sayılsın ki alan dışa doğru sürekli olsun.
        weight[size_t(i)] = cv::min(d, reach);
    });

    std::vector<ElasticField> fields(static_cast<size_t>(n));
    parallel(n, [&](int i) {
        const ElasticLayer& l = layers[size_t(i)];
        const Mat base = grid(l.box.size());
        Mat field = Mat::zeros(l.box.size(), CV_32FC2);
        Mat total = weight[size_t(i)](l.box).clone() + 1e-3f;
        for (const Neighbor& k : neighbors[size_t(i)]) total += weight[size_t(k.other)](l.box);
        // Ortak hedef, fotoğrafların o noktayı gördüğü yerlerin ağırlıklı ortalamasıdır:
        // kayma(x) = -toplam w_k(x) akış_k(x + kayma(x)); sabit nokta yinelemesiyle çözülür.
        for (int round = 0; round < 12; round++) {
            Mat next = Mat::zeros(field.size(), CV_32FC2);
            for (const Neighbor& k : neighbors[size_t(i)])
                next -= read(k.flow, base + field).mul(spread(weight[size_t(k.other)](l.box) / total));
            field = field * 0.4 + next * 0.6;
        }
        Mat harsh = steepness(field) * 3;
        for (const Neighbor& k : neighbors[size_t(i)]) harsh = cv::max(harsh, k.doubt);
        cv::blur(cv::min(harsh, 1.f), harsh, {9, 9});
        fields[size_t(i)] = {field, harsh};
    });
    return fields;
}

Mat stabilize_field(const Mat& field, const Mat& distance, float keep, float fade) {
    const cv::Size size = field.size();
    Mat near(size, CV_32F), decay(size, CV_32F);
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++) {
            const float d = std::max(0.f, distance.at<float>(y, x) - keep), a = d / (fade * 0.25f), b = d / fade;
            const float v = std::exp(-a * a);
            near.at<float>(y, x) = v < 1e-4f ? 0 : v;
            decay.at<float>(y, x) = std::exp(-b * b);
        }

    // Kenar boyunca kaymaya en iyi uyan doğrusal hareket. Kenara dik yöndeki eğim ölçülemez; sönümleme onu sıfırda tutar.
    cv::Matx33d motion = cv::Matx33d::zeros();  // satırlar: 1, x, y katsayıları; ilk iki sütun: dx, dy
    const double unit = std::hypot(size.width, size.height);
    std::vector<cv::Vec4d> points;  // x, y, dx, dy
    for (int y = 0; y < size.height; y += 3)
        for (int x = 0; x < size.width; x += 3)
            if (distance.at<float>(y, x) <= keep) {
                const Point2f d = field.at<Point2f>(y, x);
                points.emplace_back(x / unit, y / unit, d.x, d.y);
            }
    if (points.empty()) return field.clone();
    cv::Vec2d middle(0, 0);
    for (const cv::Vec4d& p : points) middle += cv::Vec2d(p[0], p[1]) * (1.0 / double(points.size()));
    std::vector<double> weight(points.size(), 1);
    for (int round = 0; round < 8; round++) {
        cv::Matx33d normal = cv::Matx33d::zeros(), right = cv::Matx33d::zeros();
        double total = 0;
        for (size_t i = 0; i < points.size(); i++) {
            const cv::Vec3d v(1, points[i][0] - middle[0], points[i][1] - middle[1]);
            const cv::Vec3d t(points[i][2], points[i][3], 0);
            normal += weight[i] * (v * v.t());
            right += weight[i] * (v * t.t());
            total += weight[i];
        }
        normal(1, 1) += 0.01 * total;
        normal(2, 2) += 0.01 * total;
        motion = normal.inv() * right;
        // Tek bir yakın nesnenin sapması bütün fotoğrafı sürüklemesin.
        for (size_t i = 0; i < points.size(); i++) {
            const cv::Vec3d v(1, points[i][0] - middle[0], points[i][1] - middle[1]);
            const cv::Vec3d f = motion.t() * v;
            const double miss = std::hypot(f[0] - points[i][2], f[1] - points[i][3]);
            weight[i] = 1 / std::max(1.0, miss / 3);
        }
    }
    Mat steady(size, CV_32FC2);
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++) {
            const cv::Vec3d f = motion.t() * cv::Vec3d(1, x / unit - middle[0], y / unit - middle[1]);
            steady.at<Point2f>(y, x) = {float(f[0]), float(f[1])};
        }

    const Mat rest = field - steady, exact = spread(near);
    Mat smooth = fill(rest, near);
    cv::GaussianBlur(smooth, smooth, {}, 10);
    Mat result = steady + rest.mul(exact) + smooth.mul(cv::Scalar::all(1) - exact).mul(spread(decay));
    unfold(result);
    return result;
}

}  // namespace engine
