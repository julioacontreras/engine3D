#include "assets/Bc6h.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include <glm/gtc/packing.hpp>

namespace engine::bc6h {
namespace {

// The one-region modes (BC6H mode numbers 11-14 of the D3D / Khronos tables).
struct ModeInfo {
    std::uint8_t bits;        // the 5 mode bits as stored (low bit first)
    int endpoint_bits;        // precision of endpoint 0
    int delta_bits;           // stored bits of endpoint 1 (== endpoint_bits: not transformed)
    bool transformed;
};
constexpr std::array<ModeInfo, 4> kModes{{
    {0x03, 10, 10, false},  // mode 11
    {0x07, 11, 9, true},    // mode 12
    {0x0B, 12, 8, true},    // mode 13
    {0x0F, 16, 4, true},    // mode 14
}};

// Field layout after the mode bits: (field, bit), field 0-2 endpoint 0 R G B ("W"), 3-5 endpoint 1
// or its delta ("X"). Endpoint 0's high bits are stored after the delta, most significant first.
struct FieldBit {
    std::uint8_t field;
    std::uint8_t bit;
};
using Layout = std::array<FieldBit, 60>;

constexpr Layout make_layout(int mode) {
    Layout l{};
    int n = 0;
    for (int c = 0; c < 3; ++c) {
        for (int b = 0; b < 10; ++b) l[n++] = {static_cast<std::uint8_t>(c), static_cast<std::uint8_t>(b)};
    }
    const ModeInfo& m = kModes[static_cast<std::size_t>(mode)];
    for (int c = 0; c < 3; ++c) {
        for (int b = 0; b < m.delta_bits; ++b) l[n++] = {static_cast<std::uint8_t>(3 + c), static_cast<std::uint8_t>(b)};
        for (int b = m.endpoint_bits - 1; b >= 10; --b) l[n++] = {static_cast<std::uint8_t>(c), static_cast<std::uint8_t>(b)};
    }
    return l;
}
constexpr std::array<Layout, 4> kLayouts{make_layout(0), make_layout(1), make_layout(2), make_layout(3)};

constexpr std::array<int, 16> kWeights{0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
constexpr int kHeaderBits = 65;  // 5 mode bits + 60 endpoint bits

int unquantize(int comp, int bits) {
    if (bits >= 15) return comp;
    if (comp == 0) return 0;
    if (comp == (1 << bits) - 1) return 0xFFFF;
    return ((comp << 16) + 0x8000) >> bits;
}

int interpolate(int a, int b, int w) { return ((64 - w) * a + w * b + 32) >> 6; }
int finish(int u) { return (u * 31) >> 6; }  // interpolation space -> half-float bits

// The stored value of `bits` whose unquantized value is closest to u (0 .. 65535).
int quantize(float u, int bits) {
    const int max = (1 << bits) - 1;
    const int guess = std::clamp(static_cast<int>(std::lround(u * static_cast<float>(1 << bits) / 65536.0f - 0.5f)), 0, max);
    int best = guess;
    float best_err = std::numeric_limits<float>::max();
    for (int c = std::max(guess - 1, 0); c <= std::min(guess + 1, max); ++c) {
        const float e = std::abs(static_cast<float>(unquantize(c, bits)) - u);
        if (e < best_err) {
            best_err = e;
            best = c;
        }
    }
    return best;
}

std::uint16_t to_half(float v) {
    if (!(v > 0.0f)) return 0;  // negative, zero, NaN
    v = std::min(v, 65504.0f);
    return std::min<std::uint16_t>(glm::packHalf1x16(v), 0x7BFF);
}

void set_bits(std::uint8_t* block, int pos, int count, std::uint32_t value) {
    for (int i = 0; i < count; ++i, ++pos) {
        if ((value >> i) & 1u) block[pos >> 3] |= static_cast<std::uint8_t>(1u << (pos & 7));
    }
}
std::uint32_t get_bits(const std::uint8_t* block, int pos, int count) {
    std::uint32_t v = 0;
    for (int i = 0; i < count; ++i, ++pos) v |= static_cast<std::uint32_t>((block[pos >> 3] >> (pos & 7)) & 1u) << i;
    return v;
}

struct Candidate {
    std::array<int, 3> q0{}, q1{};  // stored endpoints (quantized, not delta-coded)
    std::array<std::uint8_t, 16> index{};
    double error = std::numeric_limits<double>::max();
};

// Indices and error of endpoints (q0, q1) for the texels' half bits `h`.
void assign(const ModeInfo& m, Candidate& c, const std::array<std::array<int, 3>, 16>& h) {
    std::array<std::array<int, 3>, 16> palette{};
    for (int k = 0; k < 16; ++k) {
        for (int ch = 0; ch < 3; ++ch) {
            palette[static_cast<std::size_t>(k)][static_cast<std::size_t>(ch)] =
                finish(interpolate(unquantize(c.q0[static_cast<std::size_t>(ch)], m.endpoint_bits),
                                   unquantize(c.q1[static_cast<std::size_t>(ch)], m.endpoint_bits),
                                   kWeights[static_cast<std::size_t>(k)]));
        }
    }
    double total = 0.0;
    for (std::size_t t = 0; t < 16; ++t) {
        std::int64_t best = std::numeric_limits<std::int64_t>::max();
        std::uint8_t best_k = 0;
        for (std::size_t k = 0; k < 16; ++k) {
            std::int64_t e = 0;
            for (std::size_t ch = 0; ch < 3; ++ch) {
                const std::int64_t d = palette[k][ch] - h[t][ch];
                e += d * d;
            }
            if (e < best) {
                best = e;
                best_k = static_cast<std::uint8_t>(k);
            }
        }
        c.index[t] = best_k;
        total += static_cast<double>(best);
    }
    c.error = total;
}

// Endpoints in interpolation space -> stored values (delta range applied for transformed modes).
bool quantize_endpoints(const ModeInfo& m, const glm::vec3& e0, const glm::vec3& e1, Candidate& c) {
    const int lo = -(1 << (m.delta_bits - 1)), hi = (1 << (m.delta_bits - 1)) - 1;
    for (int ch = 0; ch < 3; ++ch) {
        const auto i = static_cast<std::size_t>(ch);
        c.q0[i] = quantize(e0[ch], m.endpoint_bits);
        c.q1[i] = quantize(e1[ch], m.endpoint_bits);
        if (m.transformed) {
            const int d = std::clamp(c.q1[i] - c.q0[i], lo, hi);
            c.q1[i] = c.q0[i] + d;
        }
    }
    return true;
}

bool delta_fits(const ModeInfo& m, const Candidate& c) {
    if (!m.transformed) return true;
    const int lo = -(1 << (m.delta_bits - 1)), hi = (1 << (m.delta_bits - 1)) - 1;
    for (std::size_t ch = 0; ch < 3; ++ch) {
        const int d = c.q1[ch] - c.q0[ch];
        if (d < lo || d > hi) return false;
    }
    return true;
}

}  // namespace

std::size_t encoded_size(std::uint32_t width, std::uint32_t height) {
    return std::size_t{(width + 3) / 4} * ((height + 3) / 4) * kBlockBytes;
}

void encode_block(const glm::vec3 texels[16], std::uint8_t out[kBlockBytes]) {
    std::array<std::array<int, 3>, 16> h{};
    std::array<glm::vec3, 16> u{};  // targets in interpolation space
    glm::vec3 mean(0.0f);
    for (std::size_t t = 0; t < 16; ++t) {
        for (int ch = 0; ch < 3; ++ch) {
            h[t][static_cast<std::size_t>(ch)] = to_half(texels[t][ch]);
            u[t][ch] = std::min(static_cast<float>(h[t][static_cast<std::size_t>(ch)]) * 64.0f / 31.0f, 65535.0f);
        }
        mean += u[t];
    }
    mean /= 16.0f;
    // Principal axis (power iteration on the covariance).
    glm::mat3 cov(0.0f);
    for (const glm::vec3& v : u) {
        const glm::vec3 d = v - mean;
        cov += glm::outerProduct(d, d);
    }
    glm::vec3 axis(0.57735f);
    for (int it = 0; it < 8; ++it) {
        const glm::vec3 next = cov * axis;
        const float len = glm::length(next);
        if (!(len > 1e-6f)) break;
        axis = next / len;
    }
    float pmin = std::numeric_limits<float>::max(), pmax = -pmin;
    for (const glm::vec3& v : u) {
        const float p = glm::dot(v - mean, axis);
        pmin = std::min(pmin, p);
        pmax = std::max(pmax, p);
    }
    const glm::vec3 e0 = glm::clamp(mean + axis * pmin, 0.0f, 65535.0f);
    const glm::vec3 e1 = glm::clamp(mean + axis * pmax, 0.0f, 65535.0f);

    Candidate best;
    int best_mode = 0;
    for (int mi = 0; mi < static_cast<int>(kModes.size()); ++mi) {
        const ModeInfo& m = kModes[static_cast<std::size_t>(mi)];
        Candidate c;
        quantize_endpoints(m, e0, e1, c);
        assign(m, c, h);
        // Least-squares refinement of the endpoints over the chosen indices.
        for (int it = 0; it < 2; ++it) {
            double A = 0, B = 0, C = 0;
            glm::dvec3 X0(0.0), X1(0.0);
            for (std::size_t t = 0; t < 16; ++t) {
                const double a = kWeights[c.index[t]] / 64.0;
                A += (1 - a) * (1 - a);
                B += a * (1 - a);
                C += a * a;
                X0 += glm::dvec3(u[t]) * (1 - a);
                X1 += glm::dvec3(u[t]) * a;
            }
            const double det = A * C - B * B;
            if (std::abs(det) < 1e-9) break;
            const glm::vec3 r0 = glm::clamp(glm::vec3((X0 * C - X1 * B) / det), 0.0f, 65535.0f);
            const glm::vec3 r1 = glm::clamp(glm::vec3((X1 * A - X0 * B) / det), 0.0f, 65535.0f);
            Candidate r;
            quantize_endpoints(m, r0, r1, r);
            assign(m, r, h);
            if (r.error < c.error) c = r;
            else break;
        }
        // Anchor texel 0 stores 3 index bits: its index must be < 8.
        if (c.index[0] >= 8) {
            std::swap(c.q0, c.q1);
            for (std::uint8_t& i : c.index) i = static_cast<std::uint8_t>(15 - i);
            if (!delta_fits(m, c)) continue;
        }
        if (c.error < best.error) {
            best = c;
            best_mode = mi;
        }
        if (best.error == 0.0) break;
    }

    std::memset(out, 0, kBlockBytes);
    const ModeInfo& m = kModes[static_cast<std::size_t>(best_mode)];
    set_bits(out, 0, 5, m.bits);
    std::array<std::uint32_t, 6> fields{};
    const std::uint32_t delta_mask = (1u << m.delta_bits) - 1u;
    for (std::size_t ch = 0; ch < 3; ++ch) {
        fields[ch] = static_cast<std::uint32_t>(best.q0[ch]);
        fields[3 + ch] = m.transformed ? static_cast<std::uint32_t>(best.q1[ch] - best.q0[ch]) & delta_mask
                                       : static_cast<std::uint32_t>(best.q1[ch]);
    }
    const Layout& layout = kLayouts[static_cast<std::size_t>(best_mode)];
    for (std::size_t i = 0; i < layout.size(); ++i) {
        set_bits(out, 5 + static_cast<int>(i), 1, (fields[layout[i].field] >> layout[i].bit) & 1u);
    }
    int pos = kHeaderBits;
    for (std::size_t t = 0; t < 16; ++t) {
        const int bits = t == 0 ? 3 : 4;
        set_bits(out, pos, bits, best.index[t]);
        pos += bits;
    }
}

bool decode_block(const std::uint8_t block[kBlockBytes], glm::vec3 out[16]) {
    const auto mode_bits = static_cast<std::uint8_t>(get_bits(block, 0, 5));
    int mi = -1;
    for (std::size_t i = 0; i < kModes.size(); ++i) {
        if (kModes[i].bits == mode_bits) mi = static_cast<int>(i);
    }
    if (mi < 0) {
        for (int t = 0; t < 16; ++t) out[t] = glm::vec3(0.0f);
        return false;
    }
    const ModeInfo& m = kModes[static_cast<std::size_t>(mi)];
    std::array<std::uint32_t, 6> fields{};
    const Layout& layout = kLayouts[static_cast<std::size_t>(mi)];
    for (std::size_t i = 0; i < layout.size(); ++i) {
        fields[layout[i].field] |= get_bits(block, 5 + static_cast<int>(i), 1) << layout[i].bit;
    }
    std::array<int, 3> e0{}, e1{};
    const int mask = (1 << m.endpoint_bits) - 1;
    for (std::size_t ch = 0; ch < 3; ++ch) {
        e0[ch] = static_cast<int>(fields[ch]);
        if (m.transformed) {
            int d = static_cast<int>(fields[3 + ch]);
            if (d & (1 << (m.delta_bits - 1))) d -= 1 << m.delta_bits;  // sign extension
            e1[ch] = (e0[ch] + d) & mask;
        } else {
            e1[ch] = static_cast<int>(fields[3 + ch]);
        }
        e0[ch] = unquantize(e0[ch], m.endpoint_bits);
        e1[ch] = unquantize(e1[ch], m.endpoint_bits);
    }
    int pos = kHeaderBits;
    for (int t = 0; t < 16; ++t) {
        const int bits = t == 0 ? 3 : 4;
        const int w = kWeights[get_bits(block, pos, bits)];
        pos += bits;
        for (int ch = 0; ch < 3; ++ch) {
            const auto half = static_cast<std::uint16_t>(
                finish(interpolate(e0[static_cast<std::size_t>(ch)], e1[static_cast<std::size_t>(ch)], w)));
            out[t][ch] = glm::unpackHalf1x16(half);
        }
    }
    return true;
}

void encode_image(std::span<const glm::vec3> texels, std::uint32_t width, std::uint32_t height,
                  std::span<std::uint8_t> out, std::uint32_t threads) {
    const std::uint32_t bw = (width + 3) / 4, bh = (height + 3) / 4;
    if (width == 0 || height == 0 || texels.size() < std::size_t{width} * height || out.size() < encoded_size(width, height)) {
        return;
    }
    auto rows = [&](std::uint32_t r0, std::uint32_t r1) {
        glm::vec3 block[16];
        for (std::uint32_t by = r0; by < r1; ++by) {
            for (std::uint32_t bx = 0; bx < bw; ++bx) {
                for (std::uint32_t y = 0; y < 4; ++y) {
                    for (std::uint32_t x = 0; x < 4; ++x) {
                        const std::uint32_t sx = std::min(bx * 4 + x, width - 1), sy = std::min(by * 4 + y, height - 1);
                        block[y * 4 + x] = texels[std::size_t{sy} * width + sx];
                    }
                }
                encode_block(block, out.data() + (std::size_t{by} * bw + bx) * kBlockBytes);
            }
        }
    };
    if (threads == 0) threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    threads = std::min(threads, bh);
    if (threads <= 1) {
        rows(0, bh);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (std::uint32_t t = 0; t < threads; ++t) pool.emplace_back(rows, bh * t / threads, bh * (t + 1) / threads);
    for (std::thread& t : pool) t.join();
}

void decode_image(std::span<const std::uint8_t> blocks, std::uint32_t width, std::uint32_t height,
                  std::span<glm::vec3> out) {
    const std::uint32_t bw = (width + 3) / 4, bh = (height + 3) / 4;
    if (blocks.size() < encoded_size(width, height) || out.size() < std::size_t{width} * height) return;
    glm::vec3 texels[16];
    for (std::uint32_t by = 0; by < bh; ++by) {
        for (std::uint32_t bx = 0; bx < bw; ++bx) {
            decode_block(blocks.data() + (std::size_t{by} * bw + bx) * kBlockBytes, texels);
            for (std::uint32_t y = 0; y < 4; ++y) {
                for (std::uint32_t x = 0; x < 4; ++x) {
                    const std::uint32_t px = bx * 4 + x, py = by * 4 + y;
                    if (px < width && py < height) out[std::size_t{py} * width + px] = texels[y * 4 + x];
                }
            }
        }
    }
}

}  // namespace engine::bc6h
