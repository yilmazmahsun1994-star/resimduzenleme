#include "gpu.h"

#include <EGL/egl.h>
#include <GLES3/gl31.h>

#include <cmath>
#include <stdexcept>

namespace engine {
namespace {

using cv::Mat;
using cv::Matx33d;

const char* const kHeader = R"(#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp isampler2D;
precision highp image2D;
precision highp iimage2D;
layout(local_size_x = 16, local_size_y = 16) in;
)";

// Karo pikselinin fotoğraftaki yeri; 1/32 piksele yuvarlanır (cv::remap ile aynı).
const char* const kWarp = R"(
uniform mat3 toPhoto;
uniform vec4 lens;      // k1, k2, yarı köşegen, -
uniform vec2 center;
uniform vec2 last;      // genişlik - 1, yükseklik - 1
uniform vec4 lowMap;    // karo -> küçük harita: ax, bx, ay, by
layout(binding = 4) uniform sampler2D shift;
uniform vec4 shiftMap;  // karo -> esneme haritası
uniform bool elastic;
vec2 bend(vec2 at) {
    if (!elastic) return at;
    vec2 top = vec2(textureSize(shift, 0));
    vec2 q = clamp(at * shiftMap.xz + shiftMap.yw - 0.5, vec2(0.0), top - 1.001), f = fract(q);
    ivec2 i = ivec2(q);
    vec2 a = texelFetch(shift, i, 0).rg, b = texelFetch(shift, i + ivec2(1, 0), 0).rg;
    vec2 c = texelFetch(shift, i + ivec2(0, 1), 0).rg, d = texelFetch(shift, i + 1, 0).rg;
    return at + mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
bool place(ivec2 at, out vec2 p) {
    vec3 c = toPhoto * vec3(bend(vec2(at)), 1.0);
    p = vec2(-1.0);
    if (c.z <= 1e-9) return false;
    vec2 u = c.xy / c.z;
    if (any(greaterThan(abs(u), vec2(1.2)))) return false;
    float r2 = dot(u, u);
    p = u * (1.0 + r2 * (lens.x + r2 * lens.y)) * lens.z + center;
    return all(greaterThanEqual(p, vec2(-0.01))) && all(lessThanEqual(p, last + 0.01));
}
vec4 smoothFetch(sampler2D map, ivec2 at, vec2 scale) {
    ivec2 size = textureSize(map, 0);
    vec2 p = (vec2(at) * lowMap.xz + lowMap.yw) * scale - 0.5;
    vec2 f = fract(p);
    ivec2 i = ivec2(floor(p)), top = size - 1;
    vec4 a = texelFetch(map, clamp(i, ivec2(0), top), 0), b = texelFetch(map, clamp(i + ivec2(1, 0), ivec2(0), top), 0);
    vec4 c = texelFetch(map, clamp(i + ivec2(0, 1), ivec2(0), top), 0), d = texelFetch(map, clamp(i + 1, ivec2(0), top), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
)";

const char* const kLabel = R"(
layout(binding = 0) uniform sampler2D seam;
layout(binding = 0, r32f) uniform image2D best;
layout(binding = 1, r32i) uniform iimage2D label;
uniform vec2 seamScale;
uniform int id;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (id == 0) {
        imageStore(best, at, vec4(-1.0));
        imageStore(label, at, ivec4(-1));
        memoryBarrierImage();
    }
    vec2 p;
    if (!place(at, p)) return;
    float w = smoothFetch(seam, at, seamScale).r;
    if (w > (id == 0 ? -1.0 : imageLoad(best, at).r)) {
        imageStore(best, at, vec4(w));
        imageStore(label, at, ivec4(id));
    }
}
)";

// single: karoda tek fotoğraf var; etiket haritası olmadan doğrudan yaz.
const char* const kSample = R"(
layout(binding = 0) uniform usampler2D photo;
layout(binding = 1) uniform sampler2D gain;
layout(binding = 2) uniform sampler2D kernel;
layout(binding = 3) uniform isampler2D label;
layout(binding = 0, rgba32f) writeonly uniform image2D color;
layout(binding = 1, rgba32f) writeonly uniform image2D hard;
uniform vec2 gainScale;
uniform float unit;
uniform int id;
uniform bool single;
int mirror(int i, int top) { i = abs(i); return i > top ? 2 * top - i : i; }
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    vec2 p;
    vec4 value = vec4(0.0);
    if (place(at, p)) {
        ivec2 q = ivec2(round(p * 32.0)), i = q >> 5, f = q & 31, top = ivec2(last);
        vec3 sum = vec3(0.0);
        for (int y = 0; y < 8; y++) {
            vec3 line = vec3(0.0);
            int row = mirror(i.y + y - 3, top.y);
            for (int x = 0; x < 8; x++)
                line += vec3(texelFetch(photo, ivec2(mirror(i.x + x - 3, top.x), row), 0).rgb) * texelFetch(kernel, ivec2(x, f.x), 0).r;
            sum += line * texelFetch(kernel, ivec2(y, f.y), 0).r;
        }
        value = vec4(sum * unit * smoothFetch(gain, at, gainScale).rgb, 1.0);
    }
    imageStore(color, at, value);
    if (single) return;
    int owner = texelFetch(label, at, 0).r;
    if (owner == id) imageStore(hard, at, value);
    else if (owner < 0 && id == 0) imageStore(hard, at, vec4(0.0));
}
)";

// Alfa kanalı ağırlığı taşır; böylece görüntü ve maske aynı geçişte küçülür.
const char* const kPrepare = R"(
layout(binding = 0) uniform sampler2D color;
layout(binding = 1) uniform sampler2D hard;
layout(binding = 2) uniform isampler2D label;
layout(binding = 0, rgba32f) writeonly uniform image2D target;
uniform int id;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    vec4 c = texelFetch(color, at, 0);
    if (c.a < 0.5) c = texelFetch(hard, at, 0);
    int owner = texelFetch(label, at, 0).r;
    imageStore(target, at, vec4(c.rgb, owner == id || (owner < 0 && id == 0) ? 1.0 : 0.0));
}
)";

const char* const kDown = R"(
layout(binding = 0) uniform sampler2D source;
layout(binding = 0, rgba32f) writeonly uniform image2D target;
int mirror(int i, int top) { i = abs(i); return i > top ? 2 * top - i : i; }
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy), top = textureSize(source, 0) - 1;
    if (any(greaterThanEqual(at, imageSize(target)))) return;
    const float k[5] = float[5](0.0625, 0.25, 0.375, 0.25, 0.0625);
    vec4 sum = vec4(0.0);
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 5; x++)
            sum += texelFetch(source, ivec2(mirror(2 * at.x + x - 2, top.x), mirror(2 * at.y + y - 2, top.y)), 0) * (k[x] * k[y]);
    imageStore(target, at, sum);
}
)";

const char* const kUp = R"(
vec4 enlarged(sampler2D small, ivec2 at) {
    ivec2 top = textureSize(small, 0) - 1, i = at >> 1;
    vec3 even = vec3(0.125, 0.75, 0.125), odd = vec3(0.0, 0.5, 0.5);
    vec3 kx = (at.x & 1) == 0 ? even : odd, ky = (at.y & 1) == 0 ? even : odd;
    vec4 sum = vec4(0.0);
    for (int y = 0; y < 3; y++)
        for (int x = 0; x < 3; x++)
            sum += texelFetch(small, clamp(i + ivec2(x - 1, y - 1), ivec2(0), top), 0) * (kx[x] * ky[y]);
    return sum;
}
)";

const char* const kGather = R"(
layout(binding = 0) uniform sampler2D level;
layout(binding = 1) uniform sampler2D below;
layout(binding = 2) uniform sampler2D before;
layout(binding = 0, rgba32f) writeonly uniform image2D target;
uniform bool coarsest, first;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(at, imageSize(target)))) return;
    vec4 c = texelFetch(level, at, 0);
    vec3 detail = coarsest ? c.rgb : c.rgb - enlarged(below, at).rgb;
    vec3 sum = detail * c.a;
    if (!first) sum += texelFetch(before, at, 0).rgb;
    imageStore(target, at, vec4(sum, 1.0));
}
)";

const char* const kCollapse = R"(
layout(binding = 0) uniform sampler2D detail;
layout(binding = 1) uniform sampler2D below;
layout(binding = 0, rgba32f) writeonly uniform image2D target;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(at, imageSize(target)))) return;
    imageStore(target, at, texelFetch(detail, at, 0) + enlarged(below, at));
}
)";

const char* const kPack = R"(
layout(binding = 0) uniform sampler2D source;
layout(binding = 1) uniform isampler2D label;
layout(std430, binding = 0) writeonly buffer Out { uint data[]; };
uniform int margin, tile;
uniform bool deep, single;
void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(at, ivec2(tile)))) return;
    vec4 c = texelFetch(source, at + margin, 0);
    uint full = (single ? c.a > 0.5 : texelFetch(label, at + margin, 0).r >= 0) ? 255u : 0u;
    uvec3 v = uvec3(clamp(c.rgb, 0.0, deep ? 65535.0 : 255.0) + 0.5);
    int i = at.y * tile + at.x;
    if (deep) {
        data[2 * i] = v.r | v.g << 16;
        data[2 * i + 1] = v.b | full << 16;
    } else {
        data[i] = v.r | v.g << 8 | v.b << 16 | full << 24;
    }
}
)";

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

GLuint compile(const std::string& body) {
    const std::string text = kHeader + body;
    const char* p = text.c_str();
    const GLuint shader = glCreateShader(GL_COMPUTE_SHADER), program = glCreateProgram();
    glShaderSource(shader, 1, &p, nullptr);
    glCompileShader(shader);
    glAttachShader(program, shader);
    glLinkProgram(program);
    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[600] = {};
        glGetShaderInfoLog(shader, sizeof log - 1, nullptr, log);
        glDeleteShader(shader);
        glDeleteProgram(program);
        throw std::runtime_error(log);
    }
    glDeleteShader(shader);
    return program;
}

class GlesGpu final : public Gpu {
public:
    GlesGpu(const std::vector<GpuPhoto>& photos, const GpuSettings& settings)
        : photos_(photos), set_(settings), size_(settings.tile + 2 * settings.margin), textures_(photos.size()) {
        try {
            open();
        } catch (...) {
            close();
            throw;
        }
    }
    ~GlesGpu() override { close(); }

    void attach() override { require(eglMakeCurrent(display_, surface_, surface_, context_), "eglMakeCurrent"); }
    void detach() override { eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT); }
    const std::string& name() const override { return name_; }

    void submit(int slot, cv::Point corner, const std::vector<int>& used) override {
        const cv::Point origin = corner - cv::Point(set_.margin, set_.margin);
        const int n = int(used.size());
        for (const int i : used) load(i, used);
        const bool single = n == 1;
        if (!single)
            for (int k = 0; k < n; k++) {
                use(label_program_);
                warp(photos_[size_t(used[size_t(k)])], origin);
                texture(0, textures_[size_t(used[size_t(k)])].seam);
                scale("seamScale", *photos_[size_t(used[size_t(k)])].seam, photos_[size_t(used[size_t(k)])].low_box);
                glUniform1i(at("id"), k);
                image(0, best_, GL_READ_WRITE, GL_R32F);
                image(1, label_, GL_READ_WRITE, GL_R32I);
                run(size_);
            }
        for (int k = 0; k < n; k++) {
            const GpuPhoto& p = photos_[size_t(used[size_t(k)])];
            const Loaded& t = textures_[size_t(used[size_t(k)])];
            use(sample_program_);
            warp(p, origin);
            texture(0, t.pixels);
            texture(1, t.gain);
            texture(2, kernel_);
            texture(3, label_);
            scale("gainScale", *p.gain, p.low_box);
            glUniform1f(at("unit"), set_.deep && p.pixels->depth() == CV_8U ? 257.f : 1.f);
            glUniform1i(at("id"), k);
            glUniform1i(at("single"), single);
            image(0, color_[k], GL_WRITE_ONLY, GL_RGBA32F);
            image(1, hard_, GL_WRITE_ONLY, GL_RGBA32F);
            run(size_);
        }
        GLuint result = color_[0];
        if (!single) {
            for (int k = 0; k < n; k++) {
                use(prepare_program_);
                texture(0, color_[k]);
                texture(1, hard_);
                texture(2, label_);
                glUniform1i(at("id"), k);
                image(0, level_[0], GL_WRITE_ONLY, GL_RGBA32F);
                run(size_);
                for (int l = 0; l < set_.levels; l++) {
                    use(down_program_);
                    texture(0, level_[size_t(l)]);
                    image(0, level_[size_t(l) + 1], GL_WRITE_ONLY, GL_RGBA32F);
                    run(size_ >> (l + 1));
                }
                for (int l = 0; l <= set_.levels; l++) {
                    use(gather_program_);
                    texture(0, level_[size_t(l)]);
                    texture(1, level_[size_t(std::min(l + 1, set_.levels))]);
                    texture(2, sum_[(k + 1) & 1][size_t(l)]);
                    glUniform1i(at("coarsest"), l == set_.levels);
                    glUniform1i(at("first"), k == 0);
                    image(0, sum_[k & 1][size_t(l)], GL_WRITE_ONLY, GL_RGBA32F);
                    run(size_ >> l);
                }
            }
            // Toplamlar son yazılan takımda; sonuç level_ üzerine kurulur.
            result = sum_[(n - 1) & 1][size_t(set_.levels)];
            for (int l = set_.levels - 1; l >= 0; l--) {
                use(collapse_program_);
                texture(0, sum_[(n - 1) & 1][size_t(l)]);
                texture(1, result);
                image(0, level_[size_t(l)], GL_WRITE_ONLY, GL_RGBA32F);
                run(size_ >> l);
                result = level_[size_t(l)];
            }
        }
        use(pack_program_);
        texture(0, result);
        texture(1, label_);
        glUniform1i(at("margin"), set_.margin);
        glUniform1i(at("tile"), set_.tile);
        glUniform1i(at("deep"), set_.deep);
        glUniform1i(at("single"), single);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, output_[slot]);
        glDispatchCompute(GLuint(set_.tile + 15) / 16, GLuint(set_.tile + 15) / 16, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glFlush();
        require(glGetError() == GL_NO_ERROR, "GL error");
    }

    void read(int slot, std::vector<uint32_t>& out) override {
        out.resize(output_words());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, output_[slot]);
        const void* p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, GLsizeiptr(out.size() * 4), GL_MAP_READ_BIT);
        require(p, "map");
        std::memcpy(out.data(), p, out.size() * 4);
        require(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER), "unmap");
        require(glGetError() == GL_NO_ERROR, "GL error");
    }

private:
    struct Loaded { GLuint pixels = 0, seam = 0, gain = 0, shift = 0; uint64_t bytes = 0, used = 0; };

    size_t output_words() const { return size_t(set_.tile) * size_t(set_.tile) * (set_.deep ? 2 : 1); }

    void open() {
        display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        require(display_ != EGL_NO_DISPLAY && eglInitialize(display_, nullptr, nullptr), "EGL");
        eglBindAPI(EGL_OPENGL_ES_API);
        const EGLint wanted[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, 0x40 /* ES3 */, EGL_NONE};
        EGLConfig config;
        EGLint count = 0;
        require(eglChooseConfig(display_, wanted, &config, 1, &count) && count, "EGL config");
        const EGLint version[] = {0x3098, 3, 0x30FB, 1, EGL_NONE};  // OpenGL ES 3.1
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, version);
        require(context_ != EGL_NO_CONTEXT, "no OpenGL ES 3.1");
        const EGLint area[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
        surface_ = eglCreatePbufferSurface(display_, config, area);
        require(surface_ != EGL_NO_SURFACE, "pbuffer");
        attach();
        if (const auto* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER))) name_ = renderer;

        GLint limit = 0;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &limit);
        for (const GpuPhoto& p : photos_) require(std::max(p.pixels->cols, p.pixels->rows) <= limit, "photo too large");

        label_program_ = compile(std::string(kWarp) + kLabel);
        sample_program_ = compile(std::string(kWarp) + kSample);
        prepare_program_ = compile(kPrepare);
        down_program_ = compile(kDown);
        gather_program_ = compile(std::string(kUp) + kGather);
        collapse_program_ = compile(std::string(kUp) + kCollapse);
        pack_program_ = compile(kPack);

        best_ = blank(size_, GL_R32F);
        label_ = blank(size_, GL_R32I);
        hard_ = blank(size_, GL_RGBA32F);
        for (GLuint& t : color_) t = blank(size_, GL_RGBA32F);
        for (int l = 0; l <= set_.levels; l++) {
            level_.push_back(blank(size_ >> l, GL_RGBA32F));
            for (auto& s : sum_) s.push_back(blank(size_ >> l, GL_RGBA32F));
        }
        glGenBuffers(kSlots, output_);
        for (const GLuint b : output_) {
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
            glBufferData(GL_SHADER_STORAGE_BUFFER, GLsizeiptr(output_words() * 4), nullptr, GL_DYNAMIC_READ);
        }
        // cv::INTER_LANCZOS4 ile aynı çekirdek
        Mat table(32, 8, CV_32F);
        for (int f = 0; f < 32; f++) {
            double w[8], sum = 0;
            for (int i = 0; i < 8; i++) {
                const double d = f / 32.0 + 3 - i, a = CV_PI * d;
                w[i] = std::abs(d) < 1e-9 ? 1 : std::sin(a) * std::sin(a / 4) * 4 / (a * a);
                sum += w[i];
            }
            for (int i = 0; i < 8; i++) table.at<float>(f, i) = float(w[i] / sum);
        }
        kernel_ = upload(table);
        require(glGetError() == GL_NO_ERROR, "GL setup");
        detach();
    }

    void close() {
        if (display_ == EGL_NO_DISPLAY) return;
        // Bağlam silinince bütün dokular, tamponlar ve programlar da silinir.
        eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (surface_ != EGL_NO_SURFACE) eglDestroySurface(display_, surface_);
        if (context_ != EGL_NO_CONTEXT) eglDestroyContext(display_, context_);
        // eglTerminate çağrılmaz: görüntü bağlantısını uygulamanın arayüzü de kullanıyor.
    }

    GLuint make(GLsizei width, GLsizei height, GLenum format) {
        GLuint t = 0;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexStorage2D(GL_TEXTURE_2D, 1, format, width, height);
        for (const GLenum f : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER}) glTexParameteri(GL_TEXTURE_2D, f, GL_NEAREST);
        return t;
    }
    GLuint blank(int size, GLenum format) { return make(size, size, format); }

    GLuint upload(const Mat& m) {
        GLenum inside = GL_R32F, format = GL_RED, type = GL_FLOAT;
        if (m.type() == CV_32FC3) { inside = GL_RGB32F; format = GL_RGB; }
        if (m.type() == CV_32FC2) { inside = GL_RG32F; format = GL_RG; }
        if (m.type() == CV_8UC3) { inside = GL_RGB8UI; format = GL_RGB_INTEGER; type = GL_UNSIGNED_BYTE; }
        if (m.type() == CV_16UC3) { inside = GL_RGB16UI; format = GL_RGB_INTEGER; type = GL_UNSIGNED_SHORT; }
        CV_Assert(m.isContinuous());
        const GLuint t = make(m.cols, m.rows, inside);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, m.cols, m.rows, format, type, m.data);
        return t;
    }

    // Fotoğrafı GPU belleğine alır; sınır aşılırsa en eski kullanılanı çıkarır.
    void load(int i, const std::vector<int>& keep) {
        Loaded& t = textures_[size_t(i)];
        t.used = ++clock_;
        if (t.pixels) return;
        const uint64_t bytes = uint64_t(photos_[size_t(i)].pixels->total()) * (photos_[size_t(i)].pixels->depth() == CV_16U ? 8 : 4);
        while (loaded_ + bytes > set_.memory) {
            Loaded* oldest = nullptr;
            for (size_t k = 0; k < textures_.size(); k++)
                if (textures_[k].pixels && std::find(keep.begin(), keep.end(), int(k)) == keep.end() &&
                    (!oldest || textures_[k].used < oldest->used)) oldest = &textures_[k];
            if (!oldest) break;
            glDeleteTextures(1, &oldest->pixels);
            oldest->pixels = 0;
            loaded_ -= oldest->bytes;
        }
        t.pixels = upload(*photos_[size_t(i)].pixels);
        if (!t.seam) { t.seam = upload(*photos_[size_t(i)].seam); t.gain = upload(*photos_[size_t(i)].gain); }
        if (!t.shift && !photos_[size_t(i)].shift->empty()) t.shift = upload(*photos_[size_t(i)].shift);
        t.bytes = bytes;
        loaded_ += bytes;
    }

    void use(GLuint program) { glUseProgram(program_ = program); }
    GLint at(const char* uniform) const { return glGetUniformLocation(program_, uniform); }
    static void texture(GLuint unit, GLuint t) { glActiveTexture(GL_TEXTURE0 + unit); glBindTexture(GL_TEXTURE_2D, t); }
    static void image(GLuint unit, GLuint t, GLenum access, GLenum format) {
        glBindImageTexture(unit, t, 0, GL_FALSE, 0, access, format);
    }
    static void run(int size) {
        glDispatchCompute(GLuint(size + 15) / 16, GLuint(size + 15) / 16, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    }

    void warp(const GpuPhoto& p, cv::Point origin) {
        // Karonun köşesi çift duyarlıkta matrise katılır; gölgelendirici yalnızca küçük sayılarla çalışır.
        Matx33d m = p.from_canvas * Matx33d(1, 0, origin.x, 0, 1, origin.y, 0, 0, 1);
        const double middle = m(2, 0) * size_ / 2 + m(2, 1) * size_ / 2 + m(2, 2);
        m = m * (1 / std::abs(middle));
        float f[9];
        for (int i = 0; i < 9; i++) f[i] = float(m.val[i]);
        glUniformMatrix3fv(at("toPhoto"), 1, GL_TRUE, f);
        glUniform4f(at("lens"), float(set_.k1), float(set_.k2), float(p.half), 0);
        glUniform2f(at("center"), float(p.center.x), float(p.center.y));
        glUniform2f(at("last"), float(p.pixels->cols - 1), float(p.pixels->rows - 1));
        glUniform4f(at("lowMap"), float(set_.low), float((origin.x + 0.5) * set_.low - p.low_box.x),
                    float(set_.low), float((origin.y + 0.5) * set_.low - p.low_box.y));
        glUniform1i(at("elastic"), !p.shift->empty());
        if (p.shift->empty()) return;
        const double s = p.shift_scale;
        glUniform4f(at("shiftMap"), float(s), float((origin.x + 0.5) * s - p.shift_box.x), float(s), float((origin.y + 0.5) * s - p.shift_box.y));
        texture(4, textures_[size_t(&p - photos_.data())].shift);
    }
    void scale(const char* uniform, const Mat& map, const cv::Rect& box) const {
        glUniform2f(at(uniform), float(map.cols) / float(box.width), float(map.rows) / float(box.height));
    }

    std::vector<GpuPhoto> photos_;
    GpuSettings set_;
    int size_;
    std::string name_ = "GPU";
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    EGLSurface surface_ = EGL_NO_SURFACE;
    std::vector<Loaded> textures_;
    uint64_t loaded_ = 0, clock_ = 0;
    GLuint program_ = 0, label_program_ = 0, sample_program_ = 0, prepare_program_ = 0, down_program_ = 0,
           gather_program_ = 0, collapse_program_ = 0, pack_program_ = 0;
    GLuint best_ = 0, label_ = 0, hard_ = 0, kernel_ = 0, color_[kMaxLayers] = {}, output_[kSlots] = {};
    std::vector<GLuint> level_, sum_[2];
};

}  // namespace

std::unique_ptr<Gpu> Gpu::create(const std::vector<GpuPhoto>& photos, const GpuSettings& settings) noexcept {
    try {
        return std::make_unique<GlesGpu>(photos, settings);
    } catch (...) {
        return nullptr;
    }
}

}  // namespace engine
