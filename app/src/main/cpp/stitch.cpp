#include "stitch.h"
#include "elastic.h"
#include "gpu.h"
#include "parallel.h"
#include "png_writer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgproc/detail/gcgraph.hpp>

#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <future>
#include <numeric>
#include <queue>

namespace engine {
namespace {

using cv::Mat;
using cv::Matx33d;
using cv::Point2d;

constexpr double kFeaturePixels = 2.5e6;  // özellik araması bu boyuta küçültülmüş kopyada yapılır
constexpr double kLowPixels = 1.2e6;      // ışık eşitleme ve önizleme bu boyutta bir tuvalde hesaplanır
constexpr double kSeamPixels = 0.35e6;    // dikiş yolu daha da küçüğünde aranır
constexpr double kFlowPixels = 3e6;       // esnek hizalamanın kayma haritası
constexpr int kLevels = 4;                // çok bantlı karıştırmanın piramit basamağı
constexpr int kTile = 512, kMargin = 96;  // ikisi de 2^kLevels'in katı: komşu karolar aynı sonucu verir
constexpr double kMaxScale = 2.0;

// ------------------------------------------------------------------ Çözülmüş fotoğraf

class Pixels {
public:
    // dir boşsa RAM'de, değilse o klasördeki geçici dosyada tutar.
    Pixels(Image image, const std::string& dir) {
        const bool deep = !image.px16.empty();
        const char* data = deep ? reinterpret_cast<const char*>(image.px16.data())
                                : reinterpret_cast<const char*>(image.px8.data());
        const cv::Size area(image.info.width, image.info.height);
        const int type = deep ? CV_16UC3 : CV_8UC3;
        if (dir.empty()) {
            view = Mat(area, type, const_cast<char*>(data));
            kept_ = std::move(image);  // vektörün belleği taşınır, adresi değişmez
            return;
        }
        size_ = deep ? image.px16.size() * 2 : image.px8.size();
        std::string path = dir + "/dikis-XXXXXX";
        const int fd = mkstemp(path.data());
        if (fd < 0) throw Error(ErrorCode::Io, "temp file");
        unlink(path.c_str());  // uygulama çökse bile diskte artık kalmaz
        for (size_t done = 0; done < size_;) {
            const ssize_t n = write(fd, data + done, size_ - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { close(fd); throw Error(ErrorCode::Io, "temp write"); }
            done += size_t(n);
        }
        base_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (base_ == MAP_FAILED) throw Error(ErrorCode::Memory, "mmap");
        view = Mat(area, type, base_);
    }
    ~Pixels() { if (size_) munmap(base_, size_); }
    Pixels(const Pixels&) = delete;
    Pixels& operator=(const Pixels&) = delete;

    Mat view;

private:
    Image kept_;
    void* base_ = nullptr;
    size_t size_ = 0;
};

// ------------------------------------------------------------------ Kamera modeli

// Bütün fotoğraflarda ortak mercek bozulması: d = u (1 + k1 r² + k2 r⁴), yarı köşegen = 1.
struct Lens {
    double k1 = 0, k2 = 0;
    Point2d distort(Point2d u) const {
        const double r2 = u.dot(u);
        return u * (1 + r2 * (k1 + r2 * k2));
    }
    Point2d undistort(Point2d d) const {
        if (k1 == 0 && k2 == 0) return d;
        Point2d u = d;
        for (int i = 0; i < 12; i++) {
            const double r2 = u.dot(u);
            u = d * (1 / (1 + r2 * (k1 + r2 * k2)));
        }
        return u;
    }
};

Point2d apply(const Matx33d& h, Point2d p) {
    const double w = h(2, 0) * p.x + h(2, 1) * p.y + h(2, 2);
    return {(h(0, 0) * p.x + h(0, 1) * p.y + h(0, 2)) / w, (h(1, 0) * p.x + h(1, 1) * p.y + h(1, 2)) / w};
}

double depth(const Matx33d& h, Point2d p) { return h(2, 0) * p.x + h(2, 1) * p.y + h(2, 2); }

// Dönüşümün p çevresindeki doğrusal büyütmesi; ayna görüntüsü ya da ufuk ötesi ise <= 0.
double magnification(const Matx33d& h, Point2d p) {
    const double e = 1e-4;  // p birim ya da kUnit ölçeğinde olabilir
    if (depth(h, p) <= 0) return -1;
    const Point2d o = apply(h, p), a = (apply(h, p + Point2d(e, 0)) - o) / e, b = (apply(h, p + Point2d(0, e)) - o) / e;
    const double det = a.cross(b);
    return det > 0 ? std::sqrt(det) : -1;
}

struct Photo {
    std::unique_ptr<Pixels> pixels;
    int width = 0, height = 0;
    Point2d center;
    double half = 1;  // yarı köşegen, piksel
    std::vector<cv::KeyPoint> keys;  // tam çözünürlük koordinatlarında
    Mat descriptors;
    Matx33d pose = Matx33d::eye();  // fotoğraf düzlemi -> referans düzlemi (ikisi de birim yarı köşegenli)

    // Tuval bilgileri
    Matx33d from_canvas;  // tuval pikseli -> fotoğraf düzlemi
    cv::Rect box;         // tuvalde kapladığı alan
    cv::Rect low_box;     // aynısı, küçük tuvalde
    Mat seam;             // CV_32F, low_box boyutunda: bu fotoğrafın kullanılacağı yer
    Mat gain;             // CV_32FC3, low_box'ın kGainStep'te biri: ışık eşitleme çarpanı

    // Esnek hizalama: tuval noktasına eklenecek kayma (tuval pikseli), shift_box boyutunda; yoksa boş.
    Mat shift;
    cv::Rect shift_box;
    double shift_scale = 1;  // tuval -> kayma haritası
    std::vector<int> unique;  // yalnızca esnek eşleştirmede
    Mat harsh;               // esnemenin sert olduğu yer; yalnızca dikiş aranırken

    Point2d bend(Point2d c) const {
        if (shift.empty()) return c;
        const double x = std::clamp((c.x + 0.5) * shift_scale - 0.5 - shift_box.x, 0.0, shift.cols - 1.001);
        const double y = std::clamp((c.y + 0.5) * shift_scale - 0.5 - shift_box.y, 0.0, shift.rows - 1.001);
        const int i = int(x), j = int(y);
        const float fx = float(x - i), fy = float(y - j);
        const cv::Point2f *a = shift.ptr<cv::Point2f>(j) + i, *b = shift.ptr<cv::Point2f>(j + 1) + i;
        const cv::Point2f d = (a[0] * (1 - fx) + a[1] * fx) * (1 - fy) + (b[0] * (1 - fx) + b[1] * fx) * fy;
        return {c.x + d.x, c.y + d.y};
    }

    Point2d normalize(Point2d p) const { return (p - center) * (1 / half); }
    Point2d pixel(Point2d n) const { return n * half + center; }
};
constexpr int kGainStep = 4;

struct Match {
    int a, b;
    std::vector<Point2d> p, q;  // a ve b fotoğraflarındaki aynı noktalar, tam çözünürlük
    size_t size() const { return p.size(); }
};

// ------------------------------------------------------------------ Özellik bulma ve eşleme

void find_features(Photo& photo) {
    const Mat& full = photo.pixels->view;
    const double scale = std::min(1.0, std::sqrt(kFeaturePixels / (double(photo.width) * photo.height)));
    Mat small, gray;
    if (scale < 1) cv::resize(full, small, {}, scale, scale, cv::INTER_AREA);
    else small = full;
    const double sx = double(small.cols) / photo.width, sy = double(small.rows) / photo.height;
    if (small.depth() == CV_16U) small.convertTo(small, CV_8U, 1 / 257.0);
    cv::cvtColor(small, gray, cv::COLOR_RGB2GRAY);
    cv::SIFT::create(4000, 3, 0.02, 10, 1.6, CV_8U)->detectAndCompute(gray, {}, photo.keys, photo.descriptors);
    for (auto& k : photo.keys)
        k.pt = {float((k.pt.x + 0.5) / sx - 0.5), float((k.pt.y + 0.5) / sy - 0.5)};
}

constexpr double kUnit = 1000;  // USAC çok küçük koordinatlarda çalışmaz; yarı köşegen = 1000

// Aynı fotoğrafta bundan yakın benzeri olan nokta tekrar eden desenin parçası sayılır (SIFT uzaklığının karesi).
constexpr int kRepeats = 45000;

int descriptor_distance(const uchar* u, const uchar* v) {
    int d = 0;
    for (int k = 0; k < 128; k++) { const int16_t e = int16_t(u[k] - v[k]); d += e * e; }
    return d;
}

// Her noktanın aynı fotoğraftaki en yakın benzerine uzaklığı: küçükse desen tekrar ediyordur (kareli örtü, döşeme).
std::vector<int> uniqueness(const Photo& photo) {
    const int n = photo.descriptors.rows;
    std::vector<int> best(size_t(n), INT_MAX);
    const double apart = 0.03 * photo.half;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            const int d = descriptor_distance(photo.descriptors.ptr(i), photo.descriptors.ptr(j));
            if (d >= best[size_t(i)] && d >= best[size_t(j)]) continue;
            if (cv::norm(photo.keys[size_t(i)].pt - photo.keys[size_t(j)].pt) < apart) continue;
            best[size_t(i)] = std::min(best[size_t(i)], d);
            best[size_t(j)] = std::min(best[size_t(j)], d);
        }
    return best;
}

// Tek düzleme oturmayan sahnede eşleştirme. Önce yalnızca benzersiz ayrıntılardan kaba konum bulunur; tekrar eden
// desenler sonra o konumun yakınında aranır, böylece bir kare yandaki eşi seçilmez.
Match match_elastic(const Photo& A, const Photo& B, Match m) {
    const int na = A.descriptors.rows, nb = B.descriptors.rows;
    std::vector<cv::Point2f> pa(static_cast<size_t>(na)), pb(static_cast<size_t>(nb));
    for (int i = 0; i < na; i++) pa[size_t(i)] = cv::Point2f(A.normalize(A.keys[size_t(i)].pt) * kUnit);
    for (int j = 0; j < nb; j++) pb[size_t(j)] = cv::Point2f(B.normalize(B.keys[size_t(j)].pt) * kUnit);

    struct Pair { cv::Point2f p, q; };
    // near: aday aranacak yer; boşsa bütün fotoğraf.
    const auto search = [&](const std::vector<cv::Point2f>& near, float radius, double ratio, bool distinct) {
        std::vector<int> best(size_t(na), -1), first(size_t(na), INT_MAX), second(size_t(na), INT_MAX);
        std::vector<int> back(size_t(nb), -1), back_first(size_t(nb), INT_MAX);
        for (int i = 0; i < na; i++) {
            const size_t a = size_t(i);
            for (int j = 0; j < nb; j++) {
                const size_t b = size_t(j);
                if (!near.empty() && (std::abs(pb[b].x - near[a].x) > radius || std::abs(pb[b].y - near[a].y) > radius)) continue;
                const int d = descriptor_distance(A.descriptors.ptr(i), B.descriptors.ptr(j));
                // Aynı noktanın ikinci kez bulunmuş hâli rakip sayılmaz.
                if (d < first[a]) {
                    if (best[a] >= 0 && cv::norm(pb[size_t(best[a])] - pb[b]) > 8) second[a] = first[a];
                    first[a] = d;
                    best[a] = j;
                } else if (d < second[a] && cv::norm(pb[size_t(best[a])] - pb[b]) > 8) {
                    second[a] = d;
                }
                if (d < back_first[b]) { back_first[b] = d; back[b] = i; }
            }
        }
        std::vector<Pair> found;
        for (int i = 0; i < na; i++) {
            const size_t a = size_t(i);
            if (best[a] < 0 || back[size_t(best[a])] != i || first[a] > 200000) continue;
            double rival = second[a];
            if (distinct) {
                const int own = std::min(A.unique[a], B.unique[size_t(best[a])]);
                if (own < kRepeats) continue;
                rival = std::min(rival, double(own));
            }
            if (first[a] < ratio * ratio * rival) found.push_back({pa[a], pb[size_t(best[a])]});
        }
        return found;
    };
    const auto split = [](const std::vector<Pair>& pairs) {
        std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> out;
        for (const Pair& k : pairs) { out.first.push_back(k.p); out.second.push_back(k.q); }
        return out;
    };
    // Çevresindekilerle benzer yönde kaymayan eşleşme rastlantıdır.
    const auto agreeing = [](const std::vector<Pair>& pairs) {
        std::vector<Pair> kept;
        for (const Pair& k : pairs) {
            std::vector<std::pair<float, const Pair*>> near;
            for (const Pair& o : pairs)
                if (&o != &k) near.emplace_back(float(cv::norm(o.p - k.p)), &o);
            const size_t count = std::min<size_t>(8, near.size());
            std::partial_sort(near.begin(), near.begin() + ptrdiff_t(count), near.end());
            size_t agree = 0;
            for (size_t i = 0; i < count; i++)
                agree += cv::norm((near[i].second->q - near[i].second->p) - (k.q - k.p)) < 8 + 0.3 * near[i].first;
            if (agree >= 3) kept.push_back(k);
        }
        return kept;
    };

    std::vector<Pair> sure = agreeing(search({}, 0, 0.75, true));
    if (sure.size() < 12) sure = agreeing(search({}, 0, 0.75, false));  // sahnenin tamamı tekrar ediyor olabilir
    if (sure.size() < 8) return m;
    const auto [sp, sq] = split(sure);
    const Mat h = cv::findHomography(sp, sq, cv::RANSAC, 25);
    if (h.empty()) return m;
    const Matx33d H(h);
    for (const double x : {-0.4, 0.4})
        for (const double y : {-0.4, 0.4})
            if (const double k = magnification(H, Point2d(x, y) * kUnit); k < 0.2 || k > 5) return m;

    std::vector<Pair> pairs = sure;
    for (const float radius : {160.f, 80.f}) {
        // Beklenen yer: kaba konum + çevredeki güvenilir eşleşmelerin ondan sapması.
        std::vector<cv::Point2f> near(static_cast<size_t>(na));
        std::vector<Pair> known;
        for (const Pair& k : pairs) known.push_back({k.p, k.q - cv::Point2f(apply(H, k.p))});
        for (size_t i = 0; i < near.size(); i++) {
            cv::Point2f sum(0, 0);
            float weight = 1e-6f;
            for (const Pair& k : known) {
                const cv::Point2f d = k.p - pa[i];
                const float r = 1 / (d.dot(d) + 400), w = r * r;
                sum += k.q * w;
                weight += w;
            }
            near[i] = cv::Point2f(apply(H, pa[i])) + sum / weight;
        }
        pairs = agreeing(search(near, radius, 0.85, false));
        // Kameranın iki konumuyla bağdaşmayanlar atılır (temel matris).
        if (pairs.size() >= 20) {
            const auto [p, q] = split(pairs);
            Mat inliers;
            const Mat f = cv::findFundamentalMat(p, q, cv::USAC_MAGSAC, 2, 0.999, 5000, inliers);
            if (!f.empty() && cv::countNonZero(inliers) >= int(pairs.size()) / 3) {
                std::vector<Pair> kept;
                for (size_t i = 0; i < pairs.size(); i++)
                    if (inliers.at<uchar>(int(i))) kept.push_back(pairs[i]);
                pairs = std::move(kept);
            }
        }
        if (pairs.size() < sure.size()) pairs = sure;
    }
    for (const Pair& k : pairs) {
        m.p.push_back(A.pixel(Point2d(k.p) / kUnit));
        m.q.push_back(B.pixel(Point2d(k.q) / kUnit));
    }
    return m;
}

// İki fotoğraf örtüşmüyorsa boş döner.
Match match_pair(const std::vector<Photo>& photos, int a, int b, bool elastic) {
    Match m{a, b, {}, {}};
    const Photo &A = photos[a], &B = photos[b];
    if (A.descriptors.rows < 15 || B.descriptors.rows < 15) return m;
    if (elastic) return match_elastic(A, B, std::move(m));
    // Her çiftin uzaklığı bir kez hesaplanır, iki yöndeki en yakınlar birlikte çıkar.
    const int na = A.descriptors.rows, nb = B.descriptors.rows;
    std::vector<int> back(size_t(nb), -1), back_distance(size_t(nb), INT_MAX), best(size_t(na), -1);
    std::vector<char> distinct(static_cast<size_t>(na));
    for (int i = 0; i < na; i++) {
        const uchar* u = A.descriptors.ptr(i);
        int first = INT_MAX, second = INT_MAX;
        for (int j = 0; j < nb; j++) {
            const uchar* v = B.descriptors.ptr(j);
            int d = 0;
            for (int k = 0; k < 128; k++) { const int16_t e = int16_t(u[k] - v[k]); d += e * e; }
            if (d < first) { second = first; first = d; best[size_t(i)] = j; }
            else if (d < second) second = d;
            if (d < back_distance[size_t(j)]) { back_distance[size_t(j)] = d; back[size_t(j)] = i; }
        }
        distinct[size_t(i)] = first < 0.78 * 0.78 * second;
    }
    std::vector<cv::Point2f> p, q;
    for (int i = 0; i < na; i++) {
        if (!distinct[size_t(i)] || back[size_t(best[size_t(i)])] != i) continue;
        const Point2d u = A.normalize(A.keys[size_t(i)].pt), v = B.normalize(B.keys[size_t(best[size_t(i)])].pt);
        p.emplace_back(u * kUnit);
        q.emplace_back(v * kUnit);
    }
    if (p.size() < 15) return m;
    // Eşik yarı köşegenin binde üçü: 12 MP fotoğrafta ~7 piksel. İnce ayar sonradan yapılır.
    Mat inliers;
    const Mat h = cv::findHomography(p, q, cv::USAC_MAGSAC, 3, inliers, 5000, 0.9995);
    if (h.empty()) return m;
    const Matx33d H(h);
    const int count = cv::countNonZero(inliers);
    if (count < std::max(18.0, 8 + 0.1 * double(p.size()))) return m;
    for (size_t i = 0; i < p.size(); i++) {
        if (!inliers.at<uchar>(int(i))) continue;
        const double s = magnification(H, p[i]);
        if (s < 0.25 || s > 4) return Match{a, b, {}, {}};  // geometrik olarak olanaksız: rastlantı
        m.p.push_back(A.pixel(Point2d(p[i]) / kUnit));
        m.q.push_back(B.pixel(Point2d(q[i]) / kUnit));
    }
    return m;
}

// Dört köşede de makul büyütme: derinlikli sahneden gelen aşırı perspektifi ayıklar.
bool plausible(const Matx33d& h, const Photo& p, double low, double high) {
    for (const double x : {0., 1.})
        for (const double y : {0., 1.}) {
            const double m = magnification(h, p.normalize({x * (p.width - 1), y * (p.height - 1)}));
            if (m < low || m > high) return false;
        }
    return true;
}

Matx33d fit_pose(const std::vector<Photo>& photos, const Match& m, bool elastic) {
    std::vector<Point2d> p, q;
    for (size_t i = 0; i < m.size(); i++) {
        p.push_back(photos[size_t(m.a)].normalize(m.p[i]));
        q.push_back(photos[size_t(m.b)].normalize(m.q[i]));
    }
    if (elastic) {
        const Mat h = cv::findHomography(p, q, cv::RANSAC, 0.012);
        if (!h.empty() && plausible(Matx33d(h), photos[size_t(m.a)], 0.6, 1.7)) return Matx33d(h);
        const Mat s = cv::estimateAffinePartial2D(p, q, cv::noArray(), cv::RANSAC, 0.03);
        if (s.empty()) throw Error(ErrorCode::Tilted, "");
        const double* v = s.ptr<double>();
        return {v[0], v[1], v[2], v[3], v[4], v[5], 0, 0, 1};
    }
    const Mat h = cv::findHomography(p, q, 0);
    if (h.empty()) throw Error(ErrorCode::Tilted, "");
    return Matx33d(h);
}

// En güçlü bağlantılardan bir ağaç kurar, ortadaki fotoğrafı referans seçer, ilk konumları zincirler.
int initial_poses(std::vector<Photo>& photos, std::vector<Match>& matches, bool elastic) {
    const int n = int(photos.size());
    std::sort(matches.begin(), matches.end(), [](const Match& x, const Match& y) { return x.size() > y.size(); });
    std::vector<int> group(static_cast<size_t>(n));
    std::iota(group.begin(), group.end(), 0);
    std::vector<std::vector<const Match*>> tree(static_cast<size_t>(n));
    for (const Match& m : matches) {
        const int from = group[size_t(m.a)], to = group[size_t(m.b)];
        if (from == to) continue;
        for (int& g : group) if (g == from) g = to;
        tree[size_t(m.a)].push_back(&m);
        tree[size_t(m.b)].push_back(&m);
    }
    const auto members = [&](int g) { return std::count(group.begin(), group.end(), g); };
    const int main = *std::max_element(group.begin(), group.end(), [&](int x, int y) { return members(x) < members(y); });
    std::string lost;
    for (int i = 0; i < n; i++)
        if (group[size_t(i)] != main) lost += (lost.empty() ? "" : ",") + std::to_string(i);
    if (!lost.empty()) throw Error(ErrorCode::NoOverlap, lost);

    const auto walk = [&](int root, bool set) {
        std::vector<int> distance(size_t(n), -1);
        std::queue<int> todo;
        distance[size_t(root)] = 0;
        if (set) photos[size_t(root)].pose = Matx33d::eye();
        int farthest = 0, sum = 0;
        for (todo.push(root); !todo.empty(); todo.pop()) {
            const int at = todo.front();
            farthest = distance[size_t(at)];
            sum += farthest;
            for (const Match* m : tree[size_t(at)]) {
                const int next = m->a == at ? m->b : m->a;
                if (distance[size_t(next)] >= 0) continue;
                distance[size_t(next)] = farthest + 1;
                todo.push(next);
                if (!set) continue;
                const Matx33d h = fit_pose(photos, *m, elastic);  // a -> b
                Matx33d pose = photos[size_t(at)].pose * (m->a == next ? h : h.inv());
                photos[size_t(next)].pose = pose * (1 / pose(2, 2));
            }
        }
        return std::pair(farthest, sum);
    };
    int best = 0;
    for (int i = 1; i < n; i++) if (walk(i, false) < walk(best, false)) best = i;
    walk(best, true);
    return best;
}

// ------------------------------------------------------------------ Bütün fotoğrafları birlikte hizalama

Point2d residual(const std::vector<Photo>& photos, const Lens& lens, const Match& m, size_t i, const Matx33d& a_to_b) {
    const Photo &A = photos[size_t(m.a)], &B = photos[size_t(m.b)];
    const Point2d v = apply(a_to_b, lens.undistort(A.normalize(m.p[i])));
    return B.pixel(lens.distort(v)) - m.q[i];
}

// Levenberg–Marquardt, Huber kaybıyla. Referansın konumu sabittir. Son kaybı döndürür.
double adjust(std::vector<Photo>& photos, Lens& lens, const std::vector<Match>& matches, int reference, double huber,
              bool fit_lens) {
    const int n = int(photos.size()), size = 8 * n + (fit_lens ? 2 : 0);
    const auto loss = [&](double r) { return r <= huber ? r * r : 2 * huber * r - huber * huber; };
    // Veri yetersizse mercek katsayıları sıfıra yakın kalsın.
    const double pull1 = 1 / (0.05 * 0.05), pull2 = 1 / (0.02 * 0.02);
    const auto total = [&] {
        double sum = fit_lens ? lens.k1 * lens.k1 * pull1 + lens.k2 * lens.k2 * pull2 : 0;
        for (const Match& m : matches) {
            const Matx33d h = photos[size_t(m.b)].pose.inv() * photos[size_t(m.a)].pose;
            for (size_t i = 0; i < m.size(); i++) sum += loss(cv::norm(residual(photos, lens, m, i, h)));
        }
        return sum;
    };
    double current = total(), lambda = 1e-3;
    for (int round = 0; round < 40; round++) {
        Mat A = Mat::zeros(size, size, CV_64F), g = Mat::zeros(size, 1, CV_64F);
        for (const Match& m : matches) {
            const int unknowns = fit_lens ? 18 : 16;
            int index[18];
            for (int k = 0; k < 8; k++) { index[k] = 8 * m.a + k; index[8 + k] = 8 * m.b + k; }
            index[16] = 8 * n;
            index[17] = 8 * n + 1;
            // Türevler sayısaldır; her bilinmeyen için dönüşüm bir kez hesaplanır.
            constexpr double step = 1e-6;
            const Matx33d base = photos[size_t(m.b)].pose.inv() * photos[size_t(m.a)].pose;
            Matx33d moved[16];
            for (int k = 0; k < 16; k++) {
                Matx33d a = photos[size_t(m.a)].pose, b = photos[size_t(m.b)].pose;
                (k < 8 ? a : b).val[k % 8] += step;
                moved[k] = b.inv() * a;
            }
            const Lens l1{lens.k1 + step, lens.k2}, l2{lens.k1, lens.k2 + step};
            double local[18][18] = {}, grad[18] = {};
            for (size_t i = 0; i < m.size(); i++) {
                const Point2d r = residual(photos, lens, m, i, base);
                const double length = cv::norm(r), weight = length <= huber ? 1 : huber / length;
                Point2d J[18];
                for (int k = 0; k < unknowns; k++) {
                    const Point2d s = k < 16 ? residual(photos, lens, m, i, moved[k])
                                             : residual(photos, k == 16 ? l1 : l2, m, i, base);
                    J[k] = (s - r) / step;
                }
                for (int x = 0; x < unknowns; x++) {
                    grad[x] += weight * J[x].dot(r);
                    for (int y = 0; y <= x; y++) local[x][y] += weight * J[x].dot(J[y]);
                }
            }
            for (int x = 0; x < unknowns; x++) {
                g.at<double>(index[x]) += grad[x];
                for (int y = 0; y < unknowns; y++) A.at<double>(index[x], index[y]) += local[std::max(x, y)][std::min(x, y)];
            }
        }
        if (fit_lens) {
            A.at<double>(8 * n, 8 * n) += pull1;
            A.at<double>(8 * n + 1, 8 * n + 1) += pull2;
            g.at<double>(8 * n) += lens.k1 * pull1;
            g.at<double>(8 * n + 1) += lens.k2 * pull2;
        }
        for (int k = 8 * reference; k < 8 * reference + 8; k++) {
            A.row(k).setTo(0);
            A.col(k).setTo(0);
            A.at<double>(k, k) = 1;
            g.at<double>(k) = 0;
        }
        bool improved = false;
        double next = current;
        for (int attempt = 0; attempt < 8 && !improved; attempt++) {
            Mat damped = A.clone(), x;
            for (int k = 0; k < size; k++) damped.at<double>(k, k) *= 1 + lambda;
            cv::solve(damped, -g, x, cv::DECOMP_CHOLESKY);
            std::vector<Matx33d> before;
            const Lens old = lens;
            for (int i = 0; i < n; i++) {
                before.push_back(photos[size_t(i)].pose);
                if (i != reference)
                    for (int k = 0; k < 8; k++) photos[size_t(i)].pose.val[k] += x.at<double>(8 * i + k);
            }
            if (fit_lens) { lens.k1 += x.at<double>(8 * n); lens.k2 += x.at<double>(8 * n + 1); }
            next = total();
            if (next < current) {
                improved = true;
                lambda = std::max(lambda / 10, 1e-9);
            } else {
                for (int i = 0; i < n; i++) photos[size_t(i)].pose = before[size_t(i)];
                lens = old;
                lambda *= 10;
            }
        }
        if (!improved) break;
        const bool done = current - next < 1e-7 * current;
        current = next;
        if (done) break;
    }
    return current;
}

// Eşleşen noktaları tam çözünürlükteki piksellerle piksel altı hassasiyete getirir.
Match refine(const std::vector<Photo>& photos, const Lens& lens, const Match& m, int reach) {
    constexpr int R = 12;
    const Photo &A = photos[size_t(m.a)], &B = photos[size_t(m.b)];
    const Matx33d h = B.pose.inv() * A.pose;
    const auto to_b = [&](Point2d p) { return B.pixel(lens.distort(apply(h, lens.undistort(A.normalize(p))))); };
    const auto gray = [](const Mat& rgb) {
        Mat f, g;
        rgb.convertTo(f, CV_32F, rgb.depth() == CV_16U ? 1 / 257.0 : 1.0);
        cv::cvtColor(f, g, cv::COLOR_RGB2GRAY);
        return g;
    };
    // Noktalar fotoğrafın her yerine yayılsın: 16x16 hücrenin her birinden en çok üç tane.
    std::vector<int> used(256);
    Match out{m.a, m.b, {}, {}};
    for (size_t i = 0; i < m.size(); i++) {
        const cv::Point at(cvRound(m.p[i].x), cvRound(m.p[i].y));
        const cv::Rect frame(at.x - R, at.y - R, 2 * R + 1, 2 * R + 1);
        if ((frame & cv::Rect(0, 0, A.width, A.height)) != frame) continue;
        int& cell = used[size_t(std::clamp(at.y * 16 / A.height, 0, 15) * 16 + std::clamp(at.x * 16 / A.width, 0, 15))];
        if (cell >= 3) continue;

        const int W = 2 * (R + reach) + 1;
        Mat mx(W, W, CV_32F), my(W, W, CV_32F);
        double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
        for (int y = 0; y < W; y++)
            for (int x = 0; x < W; x++) {
                const Point2d q = to_b(Point2d(at.x + x - R - reach, at.y + y - R - reach));
                x0 = std::min(x0, q.x); x1 = std::max(x1, q.x); y0 = std::min(y0, q.y); y1 = std::max(y1, q.y);
                mx.at<float>(y, x) = float(q.x);
                my.at<float>(y, x) = float(q.y);
            }
        const cv::Rect roi(int(std::floor(x0)) - 2, int(std::floor(y0)) - 2, int(x1 - x0) + 6, int(y1 - y0) + 6);
        if ((roi & cv::Rect(0, 0, B.width, B.height)) != roi || roi.area() > 40000) continue;
        const Mat patch = gray(A.pixels->view(frame));
        cv::Scalar mean, deviation;
        cv::meanStdDev(patch, mean, deviation);
        if (deviation[0] < 3) continue;  // düz yüzey: ölçülecek ayrıntı yok
        Mat found, score;
        cv::remap(gray(B.pixels->view(roi)), found, mx - roi.x, my - roi.y, cv::INTER_CUBIC, cv::BORDER_REPLICATE);
        cv::matchTemplate(found, patch, score, cv::TM_CCOEFF_NORMED);
        double top;
        cv::Point s;
        cv::minMaxLoc(score, nullptr, &top, nullptr, &s);
        if (top < 0.8 || s.x < 1 || s.y < 1 || s.x >= score.cols - 1 || s.y >= score.rows - 1) continue;
        const auto vertex = [&](float l, float c, float r) { return std::pair(0.5 * (l - r) / (l - 2 * c + r), 2.0 * c - l - r); };
        const float c = score.at<float>(s);
        const auto [dx, cx] = vertex(score.at<float>(s.y, s.x - 1), c, score.at<float>(s.y, s.x + 1));
        const auto [dy, cy] = vertex(score.at<float>(s.y - 1, s.x), c, score.at<float>(s.y + 1, s.x));
        if (cx < 0.004 || cy < 0.004) continue;  // çizgi boyunca kayabilen nokta güvenilir değil
        out.p.emplace_back(at);
        out.q.push_back(to_b(Point2d(at.x + s.x - reach + dx, at.y + s.y - reach + dy)));
        cell++;
    }
    return out;
}

double rms(const std::vector<Photo>& photos, const Lens& lens, std::vector<Match>& matches, double limit) {
    double sum = 0;
    size_t count = 0;
    for (Match& m : matches) {
        const Matx33d h = photos[size_t(m.b)].pose.inv() * photos[size_t(m.a)].pose;
        Match kept{m.a, m.b, {}, {}};
        for (size_t i = 0; i < m.size(); i++) {
            const Point2d r = residual(photos, lens, m, i, h);
            if (r.dot(r) > limit * limit) continue;
            sum += r.dot(r);
            count++;
            kept.p.push_back(m.p[i]);
            kept.q.push_back(m.q[i]);
        }
        if (kept.size() >= 8) m = std::move(kept);
    }
    return count ? std::sqrt(sum / double(count)) : limit;
}

double align_all(std::vector<Photo>& photos, Lens& lens, std::vector<Match>& matches, int reference,
                 const std::function<void(int)>& report) {
    adjust(photos, lens, matches, reference, 4, false);
    std::vector<Match> fine;
    // Mercek modeli yalnızca hepsi aynı büyüklükteyse (aynı kamera) ortaktır.
    const bool same = std::all_of(photos.begin(), photos.end(), [&](const Photo& p) {
        return std::abs(p.half / photos[0].half - 1) < 0.01;
    });
    double error = 0;
    for (int round = 0; round < 3; round++) {
        fine.assign(matches.size(), {});
        parallel(int(matches.size()), [&](int i) {
            const Match& m = matches[size_t(i)];
            fine[size_t(i)] = refine(photos, lens, m, round == 0 ? 14 : 6);
            if (fine[size_t(i)].size() < 8) fine[size_t(i)] = m;
        });
        const double huber = round == 0 ? 2 : 0.7;
        adjust(photos, lens, fine, reference, huber, same && (lens.k1 != 0 || lens.k2 != 0));
        if (same && lens.k1 == 0 && lens.k2 == 0) {
            // Mercek düzeltmesi ancak belirgin biçimde işe yarıyorsa kullanılır.
            const double plain = rms(photos, lens, fine, 20);
            std::vector<Matx33d> before;
            for (const Photo& p : photos) before.push_back(p.pose);
            adjust(photos, lens, fine, reference, huber, true);
            if (rms(photos, lens, fine, 20) > 0.85 * plain) {
                lens = {};
                for (size_t i = 0; i < photos.size(); i++) photos[i].pose = before[i];
            }
        }
        error = rms(photos, lens, fine, 12);
        report(round);
    }
    return error;
}

// Sabitleme, ayrıntısı bol küçük bir nesneye değil görüntünün çoğunu kaplayan zemine göre yapılmalı:
// her bölgeden en çok birkaç eşleşme alınır.
std::vector<Match> spread_evenly(const std::vector<Photo>& photos, const std::vector<Match>& matches) {
    constexpr int cells = 14, most = 3;
    std::vector<Match> out;
    for (const Match& m : matches) {
        const Photo& p = photos[size_t(m.a)];
        const double cell = double(std::max(p.width, p.height)) / cells;
        int count[cells + 1][cells + 1] = {};
        Match kept{m.a, m.b, {}, {}};
        for (size_t i = 0; i < m.size(); i++) {
            int& c = count[std::clamp(int(m.p[i].y / cell), 0, cells)][std::clamp(int(m.p[i].x / cell), 0, cells)];
            if (c++ >= most) continue;
            kept.p.push_back(m.p[i]);
            kept.q.push_back(m.q[i]);
        }
        out.push_back(kept.size() >= 12 ? std::move(kept) : m);
    }
    return out;
}

// Derinlikli sahnede tek düzlem herkese uymaz: bütün eşleşmelere birden en yakın uzlaşma konumunu bulur.
// Sahne aslında düzse bunu fark edip hassas yönteme geçer ve ortalama kaymayı döndürür; değilse -1. matches değişmez.
double align_loosely(std::vector<Photo>& photos, Lens& lens, const std::vector<Match>& matches, int reference,
                   const std::function<void(int)>& report) {
    std::vector<Matx33d> before;
    for (const Photo& p : photos) before.push_back(p.pose);
    const auto restore = [&] {
        lens = {};
        for (size_t i = 0; i < photos.size(); i++) photos[i].pose = before[i];
    };
    const auto sound = [&] {
        return std::all_of(photos.begin(), photos.end(), [&](const Photo& p) { return plausible(p.pose, p, 0.45, 2.2); });
    };
    adjust(photos, lens, spread_evenly(photos, matches), reference, 0.004 * photos[size_t(reference)].half, false);
    if (sound()) {
        before.clear();
        for (const Photo& p : photos) before.push_back(p.pose);
    } else {
        restore();
    }
    // Düz sahne: neredeyse her nokta birkaç piksel içinde.
    std::vector<Match> flat;
    size_t all = 0, close = 0;
    for (const Match& m : matches) {
        const Matx33d h = photos[size_t(m.b)].pose.inv() * photos[size_t(m.a)].pose;
        Match kept{m.a, m.b, {}, {}};
        for (size_t i = 0; i < m.size(); i++) {
            const Point2d r = residual(photos, lens, m, i, h);
            if (r.dot(r) < 36) { kept.p.push_back(m.p[i]); kept.q.push_back(m.q[i]); }
        }
        all += m.size();
        close += kept.size();
        flat.push_back(std::move(kept));
    }
    if (close > 0.85 * double(all)) {
        const double error = align_all(photos, lens, flat, reference, report);
        if (sound()) return error;
        restore();
    }
    return -1;
}

// Yamulmayı fotoğraflar arasında paylaştırır: hiçbiri ötekilerden çok daha fazla yatmasın ya da gerilmesin.
// Bütün tuval tek bir düzlem dönüşümünden geçtiği için düz çizgiler düz kalır.
void share_distortion(std::vector<Photo>& photos) {
    using Shape = std::array<double, 4>;  // perspektif x, y; en-boy, eğiklik
    const auto matrix = [](const Shape& s) { return Matx33d(1 + s[2], s[3], 0, s[3], 1 - s[2], 0, s[0], s[1], 1); };
    const auto cost = [&](const Shape& s) {
        double sum = 0;
        for (const Photo& p : photos) {
            const Matx33d h = matrix(s) * p.pose;
            double size[4], mean = 0;
            int i = 0;
            for (const double x : {0., 1.})
                for (const double y : {0., 1.}) {
                    const Point2d u = p.normalize({x * (p.width - 1), y * (p.height - 1)});
                    if (depth(h, u) < 0.1) return 1e9;
                    mean += size[i++] = std::log(magnification(h, u));
                    // Yerel dönüşüm ne kadar benzerlik dönüşümü? (karenin eşkenar dörtgene dönmesi)
                    const Point2d at = apply(h, u), dx = apply(h, u + Point2d(1e-4, 0)) - at, dy = apply(h, u + Point2d(0, 1e-4)) - at;
                    const double xx = dx.dot(dx), yy = dy.dot(dy), xy = dx.dot(dy), bend = (xx - yy) / (xx + yy), skew = 2 * xy / (xx + yy);
                    sum += bend * bend + skew * skew;
                }
            for (const double e : size) sum += (e - mean / 4) * (e - mean / 4);
        }
        return sum;
    };
    Shape shape{};
    double best = cost(shape);
    if (best < 0.003 * double(photos.size())) return;
    for (double step = 0.1; step > 1e-4;) {
        bool better = false;
        for (size_t k = 0; k < shape.size() && !better; k++)
            for (const double d : {step, -step}) {
                Shape next = shape;
                next[k] += d;
                if (const double c = cost(next); c < best) { best = c; shape = next; better = true; break; }
            }
        if (!better) step /= 2;
    }
    // Ortalama eğimi sıfırla; dik tutulanla yan tutulan karışıksa çoğunluğa değil, merkez fotoğrafa yakın olanlara bak.
    double turn = 0;
    int counted = 0;
    for (Photo& p : photos) {
        p.pose = matrix(shape) * p.pose;
        const Point2d x = apply(p.pose, {0.01, 0}) - apply(p.pose, {-0.01, 0});
        const Point2d y = apply(p.pose, {0, 0.01}) - apply(p.pose, {0, -0.01});
        const double angle = std::atan2(x.y - y.x, x.x + y.y);
        if (std::abs(angle) < CV_PI / 4) { turn += angle; counted++; }
    }
    if (counted) turn /= counted;
    const double c = std::cos(turn), s = std::sin(turn);
    for (Photo& p : photos) p.pose = Matx33d(c, s, 0, -s, c, 0, 0, 0, 1) * p.pose;
}

// ------------------------------------------------------------------ Tuval

// Bir satırdaki tuval noktalarının fotoğraftaki yerleri. step: örnekler arası tuval pikseli.
void map_row(const Photo& photo, const Lens& lens, double x0, double y, double step, int count, float* mx, float* my,
             uchar* valid) {
    const Matx33d& h = photo.from_canvas;
    const double right = photo.width - 1 + 0.01, bottom = photo.height - 1 + 0.01;
    for (int i = 0; i < count; i++) {
        const Point2d c = photo.bend({x0 + i * step, y});
        const double w = depth(h, c);
        mx[i] = my[i] = -1;
        valid[i] = 0;
        if (w <= 1e-9) continue;
        const Point2d u((h(0, 0) * c.x + h(0, 1) * c.y + h(0, 2)) / w, (h(1, 0) * c.x + h(1, 1) * c.y + h(1, 2)) / w);
        if (std::abs(u.x) > 1.2 || std::abs(u.y) > 1.2) continue;  // bozulma modeli burada geçerli değil
        const Point2d p = photo.pixel(lens.distort(u));
        if (p.x < -0.01 || p.y < -0.01 || p.x > right || p.y > bottom) continue;
        mx[i] = float(p.x);
        my[i] = float(p.y);
        valid[i] = 255;
    }
}

Rect largest_inside(const Mat& covered) {
    Rect best{0, 0, 0, 0};
    std::vector<int> height(size_t(covered.cols) + 1, 0);
    for (int y = 0; y < covered.rows; y++) {
        std::vector<int> stack;
        for (int x = 0; x <= covered.cols; x++) {
            height[size_t(x)] = x < covered.cols && covered.at<uchar>(y, x) ? height[size_t(x)] + 1 : 0;
            while (!stack.empty() && height[size_t(stack.back())] >= height[size_t(x)]) {
                const int h = height[size_t(stack.back())];
                stack.pop_back();
                const int from = stack.empty() ? 0 : stack.back() + 1;
                if (int64_t(h) * (x - from) > int64_t(best.width) * best.height) best = {from, y - h + 1, x - from, h};
            }
            stack.push_back(x);
        }
    }
    return best;
}

// Örtüşen alanda dikişi, iki fotoğrafın en az farklı olduğu (ya da zaten bir kenarın geçtiği) yoldan geçirir.
// En ucuz kesit (graph cut) ile çözülür; sonunda her piksel tek bir maskede kalır.
void cut_seam(const Mat& a, const Mat& b, cv::Point corner_a, cv::Point corner_b, Mat& mask_a, Mat& mask_b,
              const Mat& harsh_a, const Mat& harsh_b) {
    const cv::Rect box_a(corner_a, a.size()), box_b(corner_b, b.size()), common = box_a & box_b;
    if (common.empty()) return;
    // Örtüşmenin çevresi de alınır: yalnız bir fotoğrafın bulunduğu pikseller kesitin iki ucunu belirler.
    constexpr int gap = 10;
    const cv::Rect box(common.x - gap, common.y - gap, common.width + 2 * gap, common.height + 2 * gap);
    const auto cut_out = [&](const Mat& from, cv::Point corner) {
        Mat out = Mat::zeros(box.size(), from.type());
        const cv::Rect part = cv::Rect(corner, from.size()) & box;
        from(part - corner).copyTo(out(part - box.tl()));
        return out;
    };
    const auto slope = [](const Mat& image, int dx, int dy) {
        Mat d, squared;
        cv::Sobel(image, d, CV_32F, dx, dy);
        cv::transform(d.mul(d), squared, cv::Matx13f(1, 1, 1));
        return squared;
    };
    const Mat ia = cut_out(a, corner_a), ib = cut_out(b, corner_b), ma = cut_out(mask_a, corner_a), mb = cut_out(mask_b, corner_b);
    const Mat ax = slope(ia, 1, 0), ay = slope(ia, 0, 1), bx = slope(ib, 1, 0), by = slope(ib, 0, 1);
    Mat difference;
    cv::transform((ia - ib).mul(ia - ib), difference, cv::Matx13f(1, 1, 1));
    cv::sqrt(difference, difference);
    const Mat harsh = harsh_a.empty() ? Mat() : Mat(cut_out(harsh_a, corner_a) + cut_out(harsh_b, corner_b));

    constexpr float terminal = 10000, outside = 1000;
    const int count = box.area();
    cv::detail::GCGraph<float> graph(count, 2 * (2 * count - box.width - box.height));
    const auto both = [&](int y, int x) { return ma.at<uchar>(y, x) && mb.at<uchar>(y, x); };
    for (int y = 0; y < box.height; y++)
        for (int x = 0; x < box.width; x++) {
            graph.addVtx();
            graph.addTermWeights(y * box.width + x, ma.at<uchar>(y, x) ? terminal : 0, mb.at<uchar>(y, x) ? terminal : 0);
        }
    for (int y = 0; y < box.height; y++)
        for (int x = 0; x < box.width; x++) {
            const int v = y * box.width + x;
            const auto link = [&](int y2, int x2, const Mat& ga, const Mat& gb) {
                const float edge = std::sqrt(ga.at<float>(y, x)) + std::sqrt(ga.at<float>(y2, x2)) +
                                   std::sqrt(gb.at<float>(y, x)) + std::sqrt(gb.at<float>(y2, x2)) + 1;
                float w = (difference.at<float>(y, x) + difference.at<float>(y2, x2)) / edge + 1;
                if (!harsh.empty()) w += 4 * (harsh.at<float>(y, x) + harsh.at<float>(y2, x2));
                if (!both(y, x) || !both(y2, x2)) w += outside;
                graph.addEdges(v, y2 * box.width + x2, w, w);
            };
            if (x + 1 < box.width) link(y, x + 1, ax, bx);
            if (y + 1 < box.height) link(y + 1, x, ay, by);
        }
    graph.maxFlow();
    for (int y = 0; y < common.height; y++)
        for (int x = 0; x < common.width; x++) {
            uchar& pa = mask_a.at<uchar>(common.y - corner_a.y + y, common.x - corner_a.x + x);
            uchar& pb = mask_b.at<uchar>(common.y - corner_b.y + y, common.x - corner_b.x + x);
            if (!pa || !pb) continue;
            (graph.inSourceSegment((y + gap) * box.width + x + gap) ? pb : pa) = 0;
        }
}

class Panorama final : public Stitcher {
public:
    Panorama(const std::vector<Reader>& files, const std::string& dir, const Progress& progress, bool elastic) {
        int last = -1;
        const auto report = [&](int percent) {
            if (percent != last && !progress(last = percent)) throw Error(ErrorCode::Cancelled, "");
        };
        if (files.size() < 2) throw Error(ErrorCode::Decode, "nothing to stitch");
        report(0);
        const int n = int(files.size());
        photos_.resize(files.size());
        // Boş bellek kaç fotoğrafa yetiyorsa o kadarı aynı anda çözülüp taranır. Çözülen fotoğrafların hepsi
        // RAM'e sığıyorsa orada, sığmıyorsa geçici dosyada durur.
        std::vector<Info> infos;
        uint64_t cost = 1, total = 0;
        for (const Reader& file : files) {
            infos.push_back(probe(file()));
            cost = std::max(cost, decode_cost(infos.back()) + (200 << 20));  // + özellik araması
            total += uint64_t(infos.back().width) * uint64_t(infos.back().height) * (infos.back().bits > 8 ? 6 : 3);
            info_.bits = std::max(info_.bits, infos.back().bits);
        }
        color_ = infos[0].color;
        const bool in_memory = total + cost < available_memory() / 2;
        const int together = fitting(cost, std::min(cores(), n));
        parallel(n, together, [&](int i) {
            Photo& photo = photos_[size_t(i)];
            Image image = decode(files[size_t(i)]());
            photo.width = image.info.width;
            photo.height = image.info.height;
            photo.pixels = std::make_unique<Pixels>(std::move(image), in_memory ? "" : dir);
            photo.center = {(photo.width - 1) / 2.0, (photo.height - 1) / 2.0};
            photo.half = std::hypot(photo.width, photo.height) / 2;
            find_features(photo);
            if (elastic) photo.unique = uniqueness(photo);
        }, [&](int done) { report(1 + 49 * done / n); });
        std::vector<Match> matches;
        for (int a = 0; a < n; a++)
            for (int b = a + 1; b < n; b++) matches.push_back({a, b, {}, {}});
        const int pairs = int(matches.size());
        parallel(pairs, cores(), [&](int i) {
            Match& m = matches[size_t(i)];
            m = match_pair(photos_, m.a, m.b, elastic);
        }, [&](int done) { report(51 + 19 * done / pairs); });
        matches.erase(std::remove_if(matches.begin(), matches.end(), [](const Match& m) { return !m.size(); }), matches.end());
        for (Photo& photo : photos_) { photo.keys = {}; photo.descriptors.release(); }
        std::vector<Match> even = elastic ? spread_evenly(photos_, matches) : matches;
        const int reference = initial_poses(photos_, even, elastic);
        double flat = -1;
        if (elastic) flat = align_loosely(photos_, lens_, matches, reference, [&](int round) { report(72 + 2 * round); });
        else info_.error = align_all(photos_, lens_, matches, reference, [&](int round) { report(72 + 5 * round); });
        if (elastic) share_distortion(photos_);
        place(photos_[size_t(reference)]);
        // Kusursuz oturan düz yüzeyi (belge, poster) esnetmek yalnızca kalite kaybettirir.
        info_.bent = elastic && (flat < 0 || flat > 0.7);
        if (elastic && !info_.bent) info_.error = flat;
        if (info_.bent) {
            report(77);
            bend(matches);
        }
        report(84);
        compose(report);
        report(100);
    }

    const StitchInfo& info() const override { return info_; }

    int render(const Rect& area, const uint8_t background[3], const Sink& sink, const Progress& progress, GpuUse use,
               RenderStats* stats) const override {
        if (area.x < 0 || area.y < 0 || area.width < 1 || area.height < 1 || area.x > info_.width - area.width ||
            area.y > info_.height - area.height)
            throw Error(ErrorCode::Decode, "area outside of canvas");
        const bool deep = info_.bits > 8;
        PngWriter png(sink, area.width, area.height, deep, info_.bits, color_);
        const cv::Rect wanted(area.x, area.y, area.width, area.height);
        const int first = area.x / kTile, across = (area.x + area.width - 1) / kTile - first + 1;
        const int start = area.y / kTile * kTile, end = area.y + area.height;
        // Karolar zaten bütün çekirdeklere dağıtılıyor; OpenCV ayrıca iş parçacığı açıp yer kapmasın.
        struct Serial {
            int before = cv::getNumThreads();
            Serial() { cv::setNumThreads(1); }
            ~Serial() { cv::setNumThreads(before); }
        } serial;
        RenderStats counted;
        const auto gpu = open_gpu(wanted, use, counted);

        // Bir bant hesaplanırken önceki bant sıkıştırılır; bütün çekirdekler ve GPU sürekli dolu kalır.
        const int rows = std::max(1, (cores() * 2 + across - 1) / across), height = rows * kTile;
        Bytes bands[2] = {Bytes(png.row_bytes() * size_t(height)), Bytes(png.row_bytes() * size_t(height))};
        std::future<void> writing;
        int last = -1;
        std::atomic<int> gpu_tiles{0}, cpu_tiles{0};
        for (int top = start, turn = 0; top < end; top += height, turn ^= 1) {
            Bytes& band = bands[turn];
            const int count = across * std::min(rows, (end - top + kTile - 1) / kTile);
            const Target target{band.data(), png.row_bytes(), cv::Point(area.x, top), wanted & cv::Rect(area.x, top, area.width, height), background};
            const auto corner = [&](int i) { return cv::Point((first + i % across) * kTile, top + i / across * kTile); };
            std::atomic<int> next{0};
            const int workers = use == GpuUse::Only && gpu ? 0 : cores();
            // Son iş GPU'yu sürer, ötekiler CPU çekirdekleridir; hepsi aynı kuyruktan karo alır.
            parallel(workers + (gpu ? 1 : 0), workers + 1, [&](int worker) {
                if (worker == workers) {
                    gpu_tiles += drive_gpu(*gpu, next, count, corner, target);
                } else {
                    for (int i; (i = next++) < count; cpu_tiles++) {
                        Mat rgb, covered;
                        draw_tile(corner(i), rgb, covered);
                        put(target, corner(i), rgb, covered);
                    }
                }
            }, [&](int) {
                const int done = std::min(int(next), count) * height / count;
                const int percent = int(std::clamp<int64_t>(99 * int64_t(top + done - area.y) / area.height, 0, 99));
                if (percent > last) last = percent;
                if (!progress(last)) throw Error(ErrorCode::Cancelled, "");
            });
            if (writing.valid()) writing.get();
            const int from = std::max(top, area.y), to = std::min(top + height, end);
            writing = std::async(std::launch::async, [&png, &band, from, to, top] {
                for (int y = from; y < to; y++) png.row(band.data() + size_t(y - top) * png.row_bytes());
            });
        }
        writing.get();
        png.finish();
        progress(100);
        if (stats) {
            counted.cpu_tiles = cpu_tiles;
            counted.gpu_tiles = gpu_tiles;
            if (!gpu) counted.gpu.clear();
            *stats = counted;
        }
        return deep ? 16 : 8;
    }

private:
    std::vector<Photo> photos_;
    Lens lens_;
    Color color_;
    StitchInfo info_;
    double low_ = 1;  // küçük tuvalin ölçeği
    Matx33d to_reference_;
    Mat needed_;      // CV_32S, küçük tuval: o yörede görünebilecek fotoğrafların bitleri

    // Hesaplanan karoların yazıldığı bant
    struct Target {
        uint8_t* data;
        size_t stride;
        cv::Point origin;  // bandın sol üst köşesi, tuvalde
        cv::Rect part;     // bandın istenen bölümü, tuvalde
        const uint8_t* background;
    };

    template <class Pixel>
    void put_pixels(const Target& t, cv::Point corner, const Pixel& pixel) const {
        const bool deep = info_.bits > 8;
        const cv::Rect part = cv::Rect(corner.x, corner.y, kTile, kTile) & t.part;
        for (int y = part.y; y < part.y + part.height; y++) {
            uint8_t* o = t.data + size_t(y - t.origin.y) * t.stride + size_t(part.x - t.origin.x) * (deep ? 6 : 3);
            for (int x = part.x; x < part.x + part.width; x++) {
                int v[3];
                if (!pixel(y - corner.y, x - corner.x, v))
                    for (int k = 0; k < 3; k++) v[k] = t.background[k] * (deep ? 257 : 1);
                for (const int c : v) {
                    if (deep) *o++ = uint8_t(c >> 8);
                    *o++ = uint8_t(c);
                }
            }
        }
    }

    void put(const Target& t, cv::Point corner, const Mat& rgb, const Mat& covered) const {
        const float max = info_.bits > 8 ? 65535.f : 255.f;
        put_pixels(t, corner, [&](int y, int x, int* v) {
            if (!covered.at<uchar>(y, x)) return false;
            const cv::Vec3f& c = rgb.at<cv::Vec3f>(y, x);
            for (int k = 0; k < 3; k++) v[k] = int(std::clamp(c[k], 0.f, max) + 0.5f);
            return true;
        });
    }

    // gpu.h'deki paketlenmiş biçimden okur.
    bool unpack(const std::vector<uint32_t>& data, int y, int x, int* v) const {
        const size_t i = size_t(y) * kTile + size_t(x);
        if (info_.bits > 8) {
            const uint32_t a = data[2 * i], b = data[2 * i + 1];
            v[0] = a & 0xffff; v[1] = a >> 16; v[2] = b & 0xffff;
            return b >> 16;
        }
        for (int k = 0; k < 3; k++) v[k] = data[i] >> (8 * k) & 0xff;
        return data[i] >> 24;
    }

    // Karoda görünebilecek fotoğraflar; küçük tuvalden okunur.
    std::vector<int> visible(cv::Point corner) const {
        const cv::Rect2d area((corner.x - kMargin) * low_, (corner.y - kMargin) * low_, (kTile + 2 * kMargin) * low_, (kTile + 2 * kMargin) * low_);
        const cv::Rect box = cv::Rect(cv::Point(int(std::floor(area.x)) - 2, int(std::floor(area.y)) - 2),
                                      cv::Point(int(std::ceil(area.br().x)) + 3, int(std::ceil(area.br().y)) + 3)) &
                             cv::Rect(0, 0, needed_.cols, needed_.rows);
        uint32_t bits = 0;
        for (int y = box.y; y < box.y + box.height; y++)
            for (int x = box.x; x < box.x + box.width; x++) bits |= uint32_t(needed_.at<int>(y, x));
        std::vector<int> used;
        for (size_t i = 0; i < photos_.size(); i++)
            if (photos_.size() > 32 || (bits >> i & 1)) used.push_back(int(i));
        return used;
    }

    // Kuyruktaki karoları GPU'da işler: biri okunurken sıradaki hesaplanır. İşlenen karo sayısını döndürür.
    template <class Corner>
    int drive_gpu(Gpu& gpu, std::atomic<int>& next, int count, const Corner& corner, const Target& target) const {
        struct Attached {
            Gpu& gpu;
            explicit Attached(Gpu& g) : gpu(g) { gpu.attach(); }
            ~Attached() { gpu.detach(); }
        };
        int waiting[Gpu::kSlots], done = 0;
        std::fill(std::begin(waiting), std::end(waiting), -1);
        std::vector<int> failed;
        const auto by_cpu = [&](int i) {
            Mat rgb, covered;
            draw_tile(corner(i), rgb, covered);
            put(target, corner(i), rgb, covered);
        };
        try {
            const Attached attached(gpu);
            std::vector<uint32_t> data;
            const auto collect = [&](int slot) {
                if (waiting[slot] < 0) return;
                const cv::Point c = corner(waiting[slot]);
                gpu.read(slot, data);
                put_pixels(target, c, [&](int y, int x, int* v) { return unpack(data, y, x, v); });
                waiting[slot] = -1;
                done++;
            };
            int slot = 0;
            for (int i; (i = next++) < count; slot = (slot + 1) % Gpu::kSlots) {
                const std::vector<int> used = visible(corner(i));
                collect(slot);
                if (used.empty() || int(used.size()) > Gpu::kMaxLayers) { by_cpu(i); continue; }
                waiting[slot] = i;
                gpu.submit(slot, corner(i), used);
            }
            for (int k = 0; k < Gpu::kSlots; k++) collect((slot + k) % Gpu::kSlots);
        } catch (const std::exception&) {
            // Sürücü yarı yolda bıraktıysa alınmış karolar CPU'da yeniden hesaplanır; sonuç eksik kalmaz.
            for (const int i : waiting) if (i >= 0) by_cpu(i);
        }
        return done;
    }

    // GPU'yu açar ve gerçek bir karoda sınar: CPU ile aynı sonucu vermeli ve bir çekirdekten yavaş olmamalı.
    std::unique_ptr<Gpu> open_gpu(const cv::Rect& wanted, GpuUse use, RenderStats& stats) const {
        if (use == GpuUse::Off || photos_.size() > 32) return nullptr;
        std::vector<GpuPhoto> photos;
        for (const Photo& p : photos_)
            photos.push_back({&p.pixels->view, &p.seam, &p.gain, p.low_box, p.from_canvas, p.center, p.half,
                              &p.shift, p.shift_box, p.shift_scale});
        auto gpu = Gpu::create(photos, {lens_.k1, lens_.k2, low_, info_.bits > 8, kTile, kMargin, kLevels, available_memory() / 3});
        if (!gpu) return nullptr;
        stats.gpu = gpu->name();
        // En çok fotoğrafın buluştuğu karo en zorudur.
        cv::Point hardest(-1, -1);
        size_t most = 0;
        for (int y = wanted.y / kTile * kTile; y < wanted.br().y; y += kTile)
            for (int x = wanted.x / kTile * kTile; x < wanted.br().x; x += kTile) {
                const size_t n = visible({x, y}).size();
                if (n > most && n <= size_t(Gpu::kMaxLayers)) { most = n; hardest = {x, y}; }
            }
        if (!most) return nullptr;
        try {
            const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
            Mat rgb, covered;
            const double t0 = now();
            draw_tile(hardest, rgb, covered);
            const double cpu_time = now() - t0;
            std::vector<uint32_t> data;
            gpu->attach();
            double gpu_time = 1e9;
            for (int round = 0; round < 3; round++) {  // ilk tur derleme ve doku yüklemeyi de içerir
                const double t = now();
                gpu->submit(0, hardest, visible(hardest));
                gpu->read(0, data);
                gpu_time = std::min(gpu_time, now() - t);
            }
            gpu->detach();
            const double max = info_.bits > 8 ? 65535 : 255, unit = max / 255;
            double sum = 0;
            int distant = 0, mismatch = 0;
            for (int y = 0; y < kTile; y++)
                for (int x = 0; x < kTile; x++) {
                    int v[3];
                    const bool full = unpack(data, y, x, v), expected = covered.at<uchar>(y, x);
                    mismatch += full != expected;
                    if (!full || !expected) continue;
                    for (int k = 0; k < 3; k++) {
                        const double d = std::abs(std::clamp<double>(rgb.at<cv::Vec3f>(y, x)[k], 0, max) - v[k]) / unit;
                        sum += d;
                        distant += d > 2;
                    }
                }
            constexpr double pixels = double(kTile) * kTile;
            const bool same = mismatch < pixels * 1e-3 && sum / (3 * pixels) < 0.35 && distant < pixels * 3e-3;
            if (same && (use == GpuUse::Only || gpu_time < cpu_time)) return gpu;
        } catch (const std::exception&) {
        }
        return nullptr;
    }

    // Tuvalin boyutunu, ölçeğini ve her fotoğrafın yerini belirler.
    void place(const Photo& reference) {
        // En yakından çekilmiş fotoğrafın ayrıntısı kaybolmasın: gerekirse tuval büyütülür.
        double smallest = 1;
        for (const Photo& p : photos_) {
            const double m = magnification(p.pose, {0, 0}) * reference.half / p.half;
            if (m < 0.2 || m > 5) throw Error(ErrorCode::Tilted, "scale");
            smallest = std::min(smallest, m);
        }
        const double scale = 1 / smallest < 1.1 ? 1 : std::min(1 / smallest, kMaxScale);

        std::vector<cv::Rect2d> boxes;
        cv::Rect2d all;
        for (const Photo& p : photos_) {
            double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
            for (int i = 0; i <= 32; i++)
                for (const Point2d e : {Point2d(i / 32.0, 0), Point2d(i / 32.0, 1), Point2d(0, i / 32.0), Point2d(1, i / 32.0)}) {
                    const Point2d u = lens_.undistort(p.normalize({e.x * (p.width - 1), e.y * (p.height - 1)}));
                    const double m = magnification(p.pose, u) * reference.half / p.half;
                    if (m < 0.1 || m > 8) throw Error(ErrorCode::Tilted, "perspective");
                    const Point2d c = reference.pixel(apply(p.pose, u)) * scale;
                    x0 = std::min(x0, c.x); x1 = std::max(x1, c.x); y0 = std::min(y0, c.y); y1 = std::max(y1, c.y);
                }
            boxes.emplace_back(x0, y0, x1 - x0, y1 - y0);
            all = boxes.size() == 1 ? boxes[0] : all | boxes.back();
        }
        const Point2d origin(std::floor(all.x + 1e-6), std::floor(all.y + 1e-6));
        const double width = std::ceil(all.br().x - 1e-6) - origin.x + 1, height = std::ceil(all.br().y - 1e-6) - origin.y + 1;
        if (width * height > 1e9 || width > 60000 || height > 60000) throw Error(ErrorCode::Tilted, "canvas too large");
        info_.width = int(width);
        info_.height = int(height);
        low_ = std::min(1.0, std::sqrt(kLowPixels / (width * height)));

        const double k = 1 / (scale * reference.half);
        const Matx33d to_reference(k, 0, origin.x * k - reference.center.x / reference.half,
                                   0, k, origin.y * k - reference.center.y / reference.half, 0, 0, 1);
        to_reference_ = to_reference;
        const cv::Rect canvas(0, 0, info_.width, info_.height), low(0, 0, low_width(), low_height());
        for (size_t i = 0; i < photos_.size(); i++) {
            Photo& p = photos_[i];
            p.from_canvas = p.pose.inv() * to_reference;
            const cv::Rect2d b(boxes[i].tl() - origin, boxes[i].size());
            const auto around = [](double x0, double y0, double x1, double y1) {
                return cv::Rect(cv::Point(int(std::floor(x0)) - 1, int(std::floor(y0)) - 1),
                                cv::Point(int(std::ceil(x1)) + 2, int(std::ceil(y1)) + 2));
            };
            p.box = around(b.x, b.y, b.br().x, b.br().y) & canvas;
            p.low_box = around(b.x * low_, b.y * low_, b.br().x * low_, b.br().y * low_) & low;
        }
    }

    int low_width() const { return std::max(1, int(std::ceil(info_.width * low_))); }
    int low_height() const { return std::max(1, int(std::ceil(info_.height * low_))); }

    // Fotoğrafı `scale` ölçeğindeki tuvalin `box` bölümüne taşır: 0-255 arası CV_32FC3.
    void view(const Photo& p, double scale, const cv::Rect& box, Mat& image, Mat& valid) const {
        Mat mx(box.size(), CV_32F), my(box.size(), CV_32F);
        valid.create(box.size(), CV_8U);
        for (int y = 0; y < box.height; y++)
            map_row(p, lens_, (box.x + 0.5) / scale - 0.5, (box.y + y + 0.5) / scale - 0.5, 1 / scale, box.width,
                    mx.ptr<float>(y), my.ptr<float>(y), valid.ptr(y));
        // Kaynağı önce küçük tuvalin ölçeğine indir ki örnekleme titreşmesin.
        const double shrink = std::clamp(std::sqrt(double(cv::countNonZero(valid)) / (double(p.width) * p.height)), 1e-3, 1.0);
        Mat small;
        cv::resize(p.pixels->view, small, {}, shrink, shrink, cv::INTER_AREA);
        small.convertTo(small, CV_32F, small.depth() == CV_16U ? 1 / 257.0 : 1.0);
        const double sx = double(small.cols) / p.width, sy = double(small.rows) / p.height;
        cv::remap(small, image, (mx + 0.5) * sx - 0.5, (my + 0.5) * sy - 0.5, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        image.setTo(cv::Scalar::all(0), valid == 0);
    }

    // Kaba hizalamadan sonra kalan kaymayı ölçer; fotoğrafları örtüştükleri yerde birbirine uyacak biçimde esnetir.
    void bend(const std::vector<Match>& matches) {
        const double scale = std::min(1.0, std::sqrt(kFlowPixels / (double(info_.width) * info_.height)));
        const cv::Size size(std::max(1, int(std::ceil(info_.width * scale))), std::max(1, int(std::ceil(info_.height * scale))));
        const Matx33d to_canvas = to_reference_.inv();
        const auto locate = [&](const Photo& p, Point2d pixel) {
            const Point2d c = apply(to_canvas, apply(p.pose, lens_.undistort(p.normalize(pixel))));
            return cv::Point2f((c + Point2d(0.5, 0.5)) * scale - Point2d(0.5, 0.5));
        };
        std::vector<ElasticPair> pairs;
        std::vector<float> lengths{0};
        for (const Match& m : matches) {
            ElasticPair pair{m.a, m.b, {}, {}};
            for (size_t i = 0; i < m.size(); i++) {
                pair.p.push_back(locate(photos_[size_t(m.a)], m.p[i]));
                pair.q.push_back(locate(photos_[size_t(m.b)], m.q[i]));
                lengths.push_back(float(cv::norm(pair.q.back() - pair.p.back())));
            }
            pairs.push_back(std::move(pair));
        }
        std::sort(lengths.begin(), lengths.end());
        const int margin = int(std::min(lengths[lengths.size() * 98 / 100] * 1.3f, float(size.width + size.height) / 12)) + 16;

        std::vector<ElasticLayer> layers(photos_.size());
        parallel(int(photos_.size()), [&](int i) {
            const Photo& p = photos_[size_t(i)];
            ElasticLayer& l = layers[size_t(i)];
            const cv::Point a(int(p.box.x * scale) - margin, int(p.box.y * scale) - margin);
            const cv::Point b(int(p.box.br().x * scale) + margin + 1, int(p.box.br().y * scale) + margin + 1);
            l.box = cv::Rect(a, b) & cv::Rect({0, 0}, size);
            Mat image;
            view(p, scale, l.box, image, l.covered);
            cv::cvtColor(image, image, cv::COLOR_RGB2GRAY);
            image.convertTo(l.gray, CV_8U);
        });
        const std::vector<ElasticField> fields = elastic_fields(layers, pairs, size);
        const int wide = int(std::ceil(margin / scale)), low = int(std::ceil(wide * low_));
        for (size_t i = 0; i < photos_.size(); i++) {
            Photo& p = photos_[i];
            fields[i].shift.convertTo(p.shift, CV_32F, 1 / scale);
            p.harsh = fields[i].harsh;
            p.shift_box = layers[i].box;
            p.shift_scale = scale;
            const auto grow = [](cv::Rect r, int by, cv::Size limit) {
                return cv::Rect(r.x - by, r.y - by, r.width + 2 * by, r.height + 2 * by) & cv::Rect({0, 0}, limit);
            };
            p.box = grow(p.box, wide, {info_.width, info_.height});
            p.low_box = grow(p.low_box, low, {low_width(), low_height()});
        }
    }

    // Kayma haritasıyla aynı ızgaradaki bir haritayı `scale` ölçekli tuvalin corner'dan başlayan bölümüne taşır.
    static Mat on_flow(const Photo& p, const Mat& map, double scale, cv::Point corner, cv::Size size) {
        Mat mx(size, CV_32F), my(size, CV_32F), out;
        for (int y = 0; y < size.height; y++)
            for (int x = 0; x < size.width; x++) {
                mx.at<float>(y, x) = float((corner.x + x + 0.5) / scale * p.shift_scale - 0.5 - p.shift_box.x);
                my.at<float>(y, x) = float((corner.y + y + 0.5) / scale * p.shift_scale - 0.5 - p.shift_box.y);
            }
        cv::remap(map, out, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        return out;
    }

    // masks: dikiş ölçeğinde her fotoğrafın payı. Esnemeyi fotoğrafların birbirine değdiği kenarla sınırlar.
    void relax(const std::vector<Mat>& masks, const std::vector<cv::Point>& corners, cv::Size size) {
        parallel(int(photos_.size()), [&](int index) {
            const size_t i = size_t(index);
            Photo& p = photos_[i];
            // Bu fotoğrafın payı ile ötekilerinki arasındaki sınır
            Mat mine = Mat::zeros(size, CV_8U), others = Mat::zeros(size, CV_8U);
            for (size_t k = 0; k < masks.size(); k++) {
                const cv::Rect box = cv::Rect(corners[k], masks[k].size()) & cv::Rect({0, 0}, size);
                (k == i ? mine : others)(box) |= masks[k](box - corners[k]);
            }
            const Mat wide = Mat::ones(5, 5, CV_8U);
            cv::dilate(mine, mine, wide);
            cv::dilate(others, others, wide);
            const Mat border = mine & others;
            if (!cv::countNonZero(border)) return;
            Mat distance;
            cv::distanceTransform(border == 0, distance, cv::DIST_L2, 5);
            // Karıştırma dikişin 64 piksel çevresine yayılır; orada esneme aynen kalmalı.
            const double scale = double(size.width) / info_.width;
            Mat near(p.shift.size(), CV_32F), mx(near.size(), CV_32F), my(near.size(), CV_32F);
            for (int y = 0; y < near.rows; y++)
                for (int x = 0; x < near.cols; x++) {
                    mx.at<float>(y, x) = float((p.shift_box.x + x + 0.5) / p.shift_scale * scale - 0.5);
                    my.at<float>(y, x) = float((p.shift_box.y + y + 0.5) / p.shift_scale * scale - 0.5);
                }
            cv::remap(distance, near, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            near *= p.shift_scale / scale;
            p.shift = stabilize_field(p.shift, near, float((64 + 3 / scale) * p.shift_scale),
                                      float(0.08 * (info_.width + info_.height) * p.shift_scale));
        });
    }

    // Küçük tuvalde ışığı eşitler, dikiş yolunu bulur, önizlemeyi ve kırpma alanını hazırlar.
    template <class Report>
    void compose(const Report& report) {
        const size_t n = photos_.size();
        std::vector<Mat> image(n), valid(n), feather(n);
        const auto look = [&] {
            parallel(int(n), [&](int index) {
                const size_t i = size_t(index);
                const cv::Rect box = photos_[i].low_box;
                view(photos_[i], low_, box, image[i], valid[i]);
                Mat padded;
                cv::copyMakeBorder(valid[i], padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
                cv::distanceTransform(padded, padded, cv::DIST_L2, 5);
                feather[i] = padded(cv::Rect(1, 1, box.width, box.height)).clone();
            });
            equalize(image, valid, feather);
        };
        look();
        report(91);

        const double seam = std::min(1.0, std::sqrt(kSeamPixels / (double(low_width()) * low_height())));
        std::vector<Mat> sources(n), masks(n), harsh(n);
        std::vector<cv::Point> corners(n);
        for (size_t i = 0; i < n; i++) {
            const cv::Rect& box = photos_[i].low_box;
            corners[i] = {cvRound(box.x * seam), cvRound(box.y * seam)};
            const cv::Size size(std::max(1, cvRound(box.br().x * seam) - corners[i].x), std::max(1, cvRound(box.br().y * seam) - corners[i].y));
            cv::resize(image[i], sources[i], size, 0, 0, cv::INTER_AREA);
            Mat mask;
            cv::resize(valid[i], mask, size, 0, 0, cv::INTER_AREA);
            Mat(mask == 255).copyTo(masks[i]);
            if (!photos_[i].harsh.empty()) harsh[i] = on_flow(photos_[i], photos_[i].harsh, seam * low_, corners[i], size);
        }
        for (size_t i = 0; i < n; i++)
            for (size_t j = i + 1; j < n; j++) cut_seam(sources[i], sources[j], corners[i], corners[j], masks[i], masks[j], harsh[i], harsh[j]);
        if (!photos_[0].shift.empty()) {
            // Dikişin yeri belli oldu: esneme yalnızca orada kalsın, sonra her şeye son hâliyle yeniden bakılsın.
            report(95);
            for (Photo& p : photos_) p.harsh.release();
            relax(masks, corners, {cvRound(low_width() * seam) + 1, cvRound(low_height() * seam) + 1});
            look();
        }
        report(98);

        const cv::Size size(low_width(), low_height());
        Mat best = Mat::zeros(size, CV_32F), covered = Mat::zeros(size, CV_8U), picture = Mat::zeros(size, CV_32FC3), safe = Mat::zeros(size, CV_8U);
        for (size_t i = 0; i < n; i++) {
            Photo& p = photos_[i];
            masks[i].convertTo(p.seam, CV_32F, 1 / 255.0);
            cv::resize(p.seam, p.seam, p.low_box.size(), 0, 0, cv::INTER_LINEAR);
            cv::blur(p.seam, p.seam, {3, 3}, {-1, -1}, cv::BORDER_REPLICATE);
            // Dikiş bulucunun sahipsiz bıraktığı yerlerde merkeze yakın olan kazansın.
            p.seam += feather[i] * (1e-3 / std::max(1, std::max(size.width, size.height)));
            Mat view = best(p.low_box), wins = (p.seam > view) & valid[i];
            p.seam.copyTo(view, wins);
            image[i].copyTo(picture(p.low_box), wins);
            Mat deep_inside = feather[i] > 3;
            deep_inside.copyTo(safe(p.low_box), wins);
            covered(p.low_box).setTo(255, valid[i]);
        }

        // Dikişe ya da fotoğraf kenarına yakın yerde örtüşen fotoğrafların hepsi aday sayılır.
        needed_ = Mat::zeros(size, CV_32S);
        for (size_t i = 0; i < std::min<size_t>(n, 32); i++) {
            const Photo& p = photos_[i];
            const cv::Rect& box = p.low_box;
            const Mat view = best(box);
            for (int y = 0; y < box.height; y++)
                for (int x = 0; x < box.width; x++)
                    if (valid[i].at<uchar>(y, x) && (p.seam.at<float>(y, x) >= view.at<float>(y, x) || safe.at<uchar>(box.y + y, box.x + x) == 0))
                        needed_.at<int>(box.y + y, box.x + x) |= int(1u << i);
        }

        Thumbnail& t = info_.preview;
        t.width = size.width;
        t.height = size.height;
        t.rgba.assign(size_t(size.area()) * 4, 0);
        for (int y = 0; y < size.height; y++)
            for (int x = 0; x < size.width; x++) {
                if (!covered.at<uchar>(y, x)) continue;
                uint8_t* o = &t.rgba[(size_t(y) * size_t(size.width) + size_t(x)) * 4];
                for (int c = 0; c < 3; c++) o[c] = cv::saturate_cast<uchar>(picture.at<cv::Vec3f>(y, x)[c]);
                o[3] = 255;
            }

        // Küçük tuvalin bir pikseli tuvalde birçok piksel eder: sınırdan bir piksel içeride kal.
        Mat inside;
        cv::erode(covered, inside, Mat::ones(3, 3, CV_8U), {-1, -1}, 1, cv::BORDER_CONSTANT, 255);
        const Rect r = largest_inside(inside);
        const int x0 = int(std::ceil(r.x / low_)), y0 = int(std::ceil(r.y / low_));
        const int x1 = std::min(info_.width, int((r.x + r.width) / low_)), y1 = std::min(info_.height, int((r.y + r.height) / low_));
        info_.inner = x1 > x0 && y1 > y0 ? Rect{x0, y0, x1 - x0, y1 - y0} : Rect{0, 0, info_.width, info_.height};
    }

    // Pozlama, beyaz dengesi, köşe kararması ve gölge farklarını giderir.
    void equalize(std::vector<Mat>& image, const std::vector<Mat>& valid, const std::vector<Mat>& feather) {
        const int n = int(photos_.size());
        // 1) Her fotoğraf için tek çarpan: örtüşen alanların ortalaması eşitlensin, toplam değişim az olsun.
        Mat A = Mat::zeros(n, n, CV_64F), b = Mat::zeros(n, 3, CV_64F), gains;
        for (int i = 0; i < n; i++) A.at<double>(i, i) = 0.02;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                const cv::Rect box = photos_[size_t(i)].low_box & photos_[size_t(j)].low_box;
                if (box.empty()) continue;
                const Mat a = image[size_t(i)](box - photos_[size_t(i)].low_box.tl()), c = image[size_t(j)](box - photos_[size_t(j)].low_box.tl());
                const Mat both = valid[size_t(i)](box - photos_[size_t(i)].low_box.tl()) & valid[size_t(j)](box - photos_[size_t(j)].low_box.tl());
                cv::Vec3d sum_a, sum_c;
                int count = 0;
                for (int y = 0; y < box.height; y++)
                    for (int x = 0; x < box.width; x++) {
                        if (!both.at<uchar>(y, x)) continue;
                        const cv::Vec3f &u = a.at<cv::Vec3f>(y, x), &v = c.at<cv::Vec3f>(y, x);
                        if (std::max({u[0], u[1], u[2], v[0], v[1], v[2]}) > 250) continue;  // doymuş piksel yanıltır
                        sum_a += u;
                        sum_c += v;
                        count++;
                    }
                if (count < 50) continue;
                const double w = double(count) / std::max(1, std::min(cv::countNonZero(valid[size_t(i)]), cv::countNonZero(valid[size_t(j)])));
                A.at<double>(i, i) += w; A.at<double>(j, j) += w; A.at<double>(i, j) -= w; A.at<double>(j, i) -= w;
                for (int k = 0; k < 3; k++) {
                    const double ratio = std::log((sum_c[k] / count + 1) / (sum_a[k] / count + 1));
                    b.at<double>(i, k) += w * ratio;
                    b.at<double>(j, k) -= w * ratio;
                }
            }
        cv::solve(A, b, gains, cv::DECOMP_CHOLESKY);
        std::vector<cv::Scalar> factor;
        for (int i = 0; i < n; i++) {
            factor.emplace_back(std::exp(gains.at<double>(i, 0)), std::exp(gains.at<double>(i, 1)), std::exp(gains.at<double>(i, 2)));
            cv::multiply(image[size_t(i)], factor.back(), image[size_t(i)]);
        }

        // 2) Yer yer kalan fark: her fotoğrafın yumuşatılmış parlaklığı, fotoğraf kenarına doğru sönen
        //    ağırlıklarla alınan ortalamaya çekilir. Örtüşmeyen yerde çarpan 1'dir.
        const cv::Size size(low_width(), low_height());
        Mat target = Mat::zeros(size, CV_32FC3), weight = Mat::zeros(size, CV_32F);
        for (int i = 0; i < n; i++) {
            const Mat& f = feather[size_t(i)];
            const Mat channels[3] = {f, f, f};
            Mat w3;
            cv::merge(channels, 3, w3);
            cv::accumulateProduct(image[size_t(i)], w3, target(photos_[size_t(i)].low_box));
            cv::accumulate(f, weight(photos_[size_t(i)].low_box));
        }
        for (int y = 0; y < size.height; y++)
            for (int x = 0; x < size.width; x++) target.at<cv::Vec3f>(y, x) *= 1 / std::max(weight.at<float>(y, x), 1e-6f);
        for (int i = 0; i < n; i++) {
            Photo& p = photos_[size_t(i)];
            Mat wanted = Mat::zeros(p.low_box.size(), CV_32FC3), own, common;
            target(p.low_box).copyTo(wanted, valid[size_t(i)]);
            const double sigma = std::max(2.0, std::max(p.low_box.width, p.low_box.height) / 40.0);
            Mat m, m3;
            valid[size_t(i)].convertTo(m, CV_32F, 1 / 255.0);
            cv::GaussianBlur(m, m, {}, sigma, sigma, cv::BORDER_CONSTANT);
            cv::cvtColor(cv::max(m, 1e-3f), m3, cv::COLOR_GRAY2BGR);
            cv::GaussianBlur(image[size_t(i)], own, {}, sigma, sigma, cv::BORDER_CONSTANT);
            cv::GaussianBlur(wanted, common, {}, sigma, sigma, cv::BORDER_CONSTANT);
            // Küçük sabit, çok karanlık yerde oranın patlamasını önler.
            const Mat above = common / m3 + cv::Scalar::all(2), below = own / m3 + cv::Scalar::all(2);
            Mat gain = above / below;
            gain = cv::min(cv::max(gain, 0.4), 2.5);
            cv::multiply(image[size_t(i)], gain, image[size_t(i)]);
            cv::multiply(gain, factor[size_t(i)], gain);
            cv::resize(gain, p.gain, {std::max(2, gain.cols / kGainStep), std::max(2, gain.rows / kGainStep)}, 0, 0, cv::INTER_AREA);
        }
    }

    // Bir karoyu tam çözünürlükte hesaplar. rgb: kTile x kTile float, çıktı ölçeğinde.
    void draw_tile(cv::Point corner, Mat& rgb, Mat& covered) const {
        // Tek fotoğraflı karoda karıştırılacak bir şey yoktur; pay hesaplanmaz.
        const std::vector<int> candidates = visible(corner);
        const int margin = candidates.size() > 1 ? kMargin : 0, S = kTile + 2 * margin;
        const cv::Rect area(corner.x - margin, corner.y - margin, S, S), inner(margin, margin, kTile, kTile);
        struct Layer { const Photo* photo; Mat mx, my, valid; };
        std::vector<Layer> layers;
        Mat best(S, S, CV_32F, cv::Scalar(-1)), label(S, S, CV_16S, cv::Scalar(-1));
        for (const int index : candidates) {
            const Photo& p = photos_[size_t(index)];
            if ((p.box & area).empty()) continue;
            Layer l{&p, Mat(S, S, CV_32F), Mat(S, S, CV_32F), Mat(S, S, CV_8U)};
            for (int y = 0; y < S; y++)
                map_row(p, lens_, area.x, area.y + y, 1, S, l.mx.ptr<float>(y), l.my.ptr<float>(y), l.valid.ptr(y));
            if (!cv::countNonZero(l.valid)) continue;
            Mat weight;
            low_lookup(p.seam, p, area, weight);
            const short id = short(layers.size());
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++)
                    if (l.valid.at<uchar>(y, x) && weight.at<float>(y, x) > best.at<float>(y, x)) {
                        best.at<float>(y, x) = weight.at<float>(y, x);
                        label.at<short>(y, x) = id;
                    }
            layers.push_back(std::move(l));
        }
        covered = Mat(label(inner) >= 0);
        rgb = Mat::zeros(kTile, kTile, CV_32FC3);
        if (!cv::countNonZero(covered)) return;

        std::vector<Mat> image, mask;
        std::vector<size_t> used;
        for (size_t i = 0; i < layers.size(); i++) {
            Mat m = label == int(i);
            if (!cv::countNonZero(m)) continue;
            used.push_back(i);
            mask.push_back(m);
            image.push_back(sample(layers[i].mx, layers[i].my, layers[i].valid, *layers[i].photo, area));
        }
        Mat hard = Mat::zeros(S, S, CV_32FC3);
        for (size_t i = 0; i < used.size(); i++) image[i].copyTo(hard, mask[i]);
        if (used.size() == 1) {
            hard(inner).copyTo(rgb);
            return;
        }
        mask[0].setTo(255, label < 0);

        // Çok bantlı karıştırma: ince ayrıntı keskin, geniş ton farkları yumuşak geçer.
        std::vector<Mat> sum(kLevels + 1);
        for (size_t i = 0; i < used.size(); i++) {
            // Fotoğrafın kapsamadığı yer ortak görüntüyle dolar; orada karıştırılacak fark kalmaz.
            hard.copyTo(image[i], layers[used[i]].valid == 0);
            Mat level = image[i], w;
            mask[i].convertTo(w, CV_32F, 1 / 255.0);
            for (int k = 0; k <= kLevels; k++) {
                Mat detail = level, next, next_w, up;
                if (k < kLevels) {
                    cv::pyrDown(level, next);
                    cv::pyrUp(next, up, level.size());
                    detail = level - up;
                    cv::pyrDown(w, next_w);
                }
                Mat w3;
                cv::cvtColor(w, w3, cv::COLOR_GRAY2BGR);
                if (sum[size_t(k)].empty()) sum[size_t(k)] = detail.mul(w3);
                else sum[size_t(k)] += detail.mul(w3);
                level = next;
                w = next_w;
            }
        }
        Mat result = sum[kLevels];
        for (int k = kLevels - 1; k >= 0; k--) {
            Mat up;
            cv::pyrUp(result, up, sum[size_t(k)].size());
            result = up + sum[size_t(k)];
        }
        result(inner).copyTo(rgb);
    }

    // Küçük tuvalde duran haritayı (daha da küçültülmüş olabilir) tam çözünürlükte okur.
    void low_lookup(const Mat& map, const Photo& p, const cv::Rect& area, Mat& out) const {
        const double sx = double(map.cols) / p.low_box.width, sy = double(map.rows) / p.low_box.height;
        // out(x) = map(ax + b)
        const Matx33d to_map(low_ * sx, 0, ((area.x + 0.5) * low_ - p.low_box.x) * sx - 0.5,
                             0, low_ * sy, ((area.y + 0.5) * low_ - p.low_box.y) * sy - 0.5, 0, 0, 1);
        Mat mx(area.size(), CV_32F), my(area.size(), CV_32F);
        for (int y = 0; y < area.height; y++)
            for (int x = 0; x < area.width; x++) {
                mx.at<float>(y, x) = float(to_map(0, 0) * x + to_map(0, 2));
                my.at<float>(y, x) = float(to_map(1, 1) * y + to_map(1, 2));
            }
        cv::remap(map, out, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    }

    Mat sample(const Mat& mx, const Mat& my, const Mat& valid, const Photo& p, const cv::Rect& area) const {
        // cv::minMaxLoc maskeyle kullanılmaz: x86 OpenCV'sindeki IPP maskenin sonundan ötesini okuyup çökebiliyor.
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (int y = 0; y < valid.rows; y++) {
            const float *u = mx.ptr<float>(y), *v = my.ptr<float>(y);
            const uchar* ok = valid.ptr(y);
            for (int x = 0; x < valid.cols; x++) {
                if (!ok[x]) continue;
                x0 = std::min(x0, u[x]); x1 = std::max(x1, u[x]);
                y0 = std::min(y0, v[x]); y1 = std::max(y1, v[x]);
            }
        }
        const Mat& full = p.pixels->view;
        const cv::Rect roi = cv::Rect(cv::Point(int(x0) - 6, int(y0) - 6), cv::Point(int(x1) + 8, int(y1) + 8)) &
                             cv::Rect(0, 0, full.cols, full.rows);
        // Çıktı ölçeği: 8 bitte 0–255, derin görselde 0–65535.
        const double unit = info_.bits > 8 && full.depth() == CV_8U ? 257 : 1;
        Mat source, out, gain;
        full(roi).convertTo(source, CV_32F, unit);
        cv::remap(source, out, mx - roi.x, my - roi.y, cv::INTER_LANCZOS4, cv::BORDER_REFLECT_101);
        low_lookup(p.gain, p, area, gain);
        out = out.mul(gain);
        out.setTo(cv::Scalar::all(0), valid == 0);
        return out;
    }
};

}  // namespace

std::unique_ptr<Stitcher> Stitcher::align(const std::vector<Reader>& files, const std::string& cache_dir,
                                          const Progress& progress, bool elastic) {
    return std::make_unique<Panorama>(files, cache_dir, progress, elastic);
}

}  // namespace engine
