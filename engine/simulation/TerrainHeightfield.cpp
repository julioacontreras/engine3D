#include "simulation/TerrainHeightfield.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>

#include "assets/Image.h"
#include "core/JobSystem.h"
#include "core/Profiler.h"
#include "simulation/TerrainNoise.h"

namespace engine::terrain {

bool is_power_of_two(std::uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

namespace {

bool read_file(const std::string& path, std::vector<std::byte>& out, std::string& error) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        error = std::format("cannot open {}", path);
        return false;
    }
    const std::streamsize n = f.tellg();
    f.seekg(0);
    out.resize(static_cast<std::size_t>(std::max<std::streamsize>(n, 0)));
    if (n > 0 && !f.read(reinterpret_cast<char*>(out.data()), n)) {
        error = std::format("cannot read {}", path);
        return false;
    }
    return true;
}

// Heights from a heightmap file, resampled (bilinear) onto the grid.
bool load_heightmap(const TerrainShape& shape, TerrainHeightfield& out, std::string& error) {
    std::vector<std::byte> bytes;
    if (!read_file(shape.heightmap_file, bytes, error)) return false;
    ImageGray16 img;
    const std::string& f = shape.heightmap_file;
    const bool raw = f.size() > 4 && (f.ends_with(".r16") || f.ends_with(".R16") || f.ends_with(".raw"));
    if (raw) {
        const std::size_t count = bytes.size() / 2;
        const auto side = static_cast<std::uint32_t>(std::lround(std::sqrt(static_cast<double>(count))));
        if (bytes.size() % 2 != 0 || std::size_t{side} * side != count || side < 2) {
            error = std::format("{}: a raw .r16 heightmap must hold a square of 16-bit samples ({} bytes is not)",
                                shape.heightmap, bytes.size());
            return false;
        }
        img.width = img.height = side;
        img.pixels.resize(count);
        for (std::size_t i = 0; i < count; ++i) {  // little-endian
            img.pixels[i] = static_cast<std::uint16_t>(std::to_integer<unsigned>(bytes[2 * i]) |
                                                       (std::to_integer<unsigned>(bytes[2 * i + 1]) << 8));
        }
    } else if (!decode_image_gray16(bytes, img, error)) {
        error = std::format("{}: {}", shape.heightmap, error);
        return false;
    }
    if (img.width < 2 || img.height < 2) {
        error = std::format("{}: the heightmap is too small ({}x{})", shape.heightmap, img.width, img.height);
        return false;
    }
    if (img.from_8bit) {
        out.warning = std::format("{} has 8 bits per sample: heights come in {} steps of {:.2f} m (use a 16-bit PNG)",
                                  shape.heightmap, 256, shape.height / 255.0f);
    }
    if (img.width != img.height) {
        out.warning += std::format("{}{} is {}x{}, not square: it is stretched over the terrain",
                                   out.warning.empty() ? "" : "; ", shape.heightmap, img.width, img.height);
    }
    const std::uint32_t n = out.samples;
    const float sx = static_cast<float>(img.width - 1) / static_cast<float>(n - 1);
    const float sy = static_cast<float>(img.height - 1) / static_cast<float>(n - 1);
    const float scale = shape.height / 65535.0f;
    for (std::uint32_t j = 0; j < n; ++j) {
        const float y = static_cast<float>(j) * sy;
        const auto y0 = std::min(static_cast<std::uint32_t>(y), img.height - 2);
        const float fy = y - static_cast<float>(y0);
        for (std::uint32_t i = 0; i < n; ++i) {
            const float x = static_cast<float>(i) * sx;
            const auto x0 = std::min(static_cast<std::uint32_t>(x), img.width - 2);
            const float fx = x - static_cast<float>(x0);
            auto px = [&](std::uint32_t a, std::uint32_t b) {
                return static_cast<float>(img.pixels[std::size_t{b} * img.width + a]);
            };
            const float top = px(x0, y0) + (px(x0 + 1, y0) - px(x0, y0)) * fx;
            const float bottom = px(x0, y0 + 1) + (px(x0 + 1, y0 + 1) - px(x0, y0 + 1)) * fx;
            out.heights[std::size_t{j} * n + i] = (top + (bottom - top) * fy) * scale;
        }
    }
    return true;
}

void build_node_levels(TerrainHeightfield& t) {
    const std::uint32_t res = t.samples - 1;
    std::uint32_t nodes = res / kNodeCells;
    TerrainHeightfield::NodeLevel level0;
    level0.nodes = nodes;
    level0.min_max.resize(std::size_t{nodes} * nodes);
    for (std::uint32_t b = 0; b < nodes; ++b) {
        for (std::uint32_t a = 0; a < nodes; ++a) {
            float lo = std::numeric_limits<float>::max(), hi = -std::numeric_limits<float>::max();
            for (std::uint32_t j = b * kNodeCells; j <= (b + 1) * kNodeCells; ++j) {
                for (std::uint32_t i = a * kNodeCells; i <= (a + 1) * kNodeCells; ++i) {
                    const float h = t.sample(i, j);
                    lo = std::min(lo, h);
                    hi = std::max(hi, h);
                }
            }
            level0.min_max[std::size_t{b} * nodes + a] = glm::vec2(lo, hi);
        }
    }
    t.node_levels.push_back(std::move(level0));
    while (nodes > 1) {
        const TerrainHeightfield::NodeLevel& fine = t.node_levels.back();
        TerrainHeightfield::NodeLevel coarse;
        coarse.nodes = nodes / 2;
        coarse.min_max.resize(std::size_t{coarse.nodes} * coarse.nodes);
        for (std::uint32_t b = 0; b < coarse.nodes; ++b) {
            for (std::uint32_t a = 0; a < coarse.nodes; ++a) {
                glm::vec2 m(std::numeric_limits<float>::max(), -std::numeric_limits<float>::max());
                for (std::uint32_t k = 0; k < 4; ++k) {
                    const glm::vec2 c = fine.min_max[std::size_t{2 * b + (k >> 1)} * fine.nodes + 2 * a + (k & 1)];
                    m = glm::vec2(std::min(m.x, c.x), std::max(m.y, c.y));
                }
                coarse.min_max[std::size_t{b} * coarse.nodes + a] = m;
            }
        }
        nodes = coarse.nodes;
        t.node_levels.push_back(std::move(coarse));
    }
}

}  // namespace

bool validate_shape(const TerrainShape& s, std::string& error) {
    if (!is_power_of_two(s.resolution) || s.resolution < kMinResolution || s.resolution > kMaxResolution) {
        error = std::format("resolution must be a power of two from {} to {} (grid cells per side), got {}",
                            kMinResolution, kMaxResolution, s.resolution);
        return false;
    }
    if (!(s.size >= 16.0f && s.size <= 65536.0f)) {
        error = std::format("size must be in [16, 65536] metres, got {}", s.size);
        return false;
    }
    if (!(s.height >= 0.0f && s.height <= 20000.0f)) {
        error = std::format("height must be in [0, 20000] metres, got {}", s.height);
        return false;
    }
    if (!s.procedural() && s.heightmap_file.empty()) {
        error = std::format("heightmap \"{}\" was not resolved to a file", s.heightmap);
        return false;
    }
    return true;
}

glm::vec3 TerrainHeightfield::sample_normal(std::uint32_t i, std::uint32_t j) const {
    const std::uint32_t last = samples - 1;
    const std::uint32_t i0 = i > 0 ? i - 1 : 0, i1 = std::min(i + 1, last);
    const std::uint32_t j0 = j > 0 ? j - 1 : 0, j1 = std::min(j + 1, last);
    const float dx = (sample(i1, j) - sample(i0, j)) / (static_cast<float>(i1 - i0) * spacing);
    const float dz = (sample(i, j1) - sample(i, j0)) / (static_cast<float>(j1 - j0) * spacing);
    return glm::normalize(glm::vec3(-dx, 1.0f, -dz));
}

float TerrainHeightfield::height_at(float x, float z) const {
    if (heights.empty()) return 0.0f;
    const float res = static_cast<float>(samples - 1);
    const float gx = std::clamp(x / spacing, 0.0f, res);
    const float gz = std::clamp(z / spacing, 0.0f, res);
    const auto ci = std::min(static_cast<std::uint32_t>(gx), samples - 2);
    const auto cj = std::min(static_cast<std::uint32_t>(gz), samples - 2);
    const float fx = gx - static_cast<float>(ci);
    const float fz = gz - static_cast<float>(cj);
    const float h00 = sample(ci, cj), h10 = sample(ci + 1, cj);
    const float h01 = sample(ci, cj + 1), h11 = sample(ci + 1, cj + 1);
    // Diagonal from (i, j) to (i + 1, j + 1), as Jolt's height field and the renderer.
    if (fx >= fz) return h00 + fx * (h10 - h00) + fz * (h11 - h10);
    return h00 + fz * (h01 - h00) + fx * (h11 - h01);
}

glm::vec3 TerrainHeightfield::normal_at(float x, float z) const {
    if (heights.empty()) return glm::vec3(0.0f, 1.0f, 0.0f);
    const float res = static_cast<float>(samples - 1);
    const float gx = std::clamp(x / spacing, 0.0f, res);
    const float gz = std::clamp(z / spacing, 0.0f, res);
    const auto ci = std::min(static_cast<std::uint32_t>(gx), samples - 2);
    const auto cj = std::min(static_cast<std::uint32_t>(gz), samples - 2);
    const float fx = gx - static_cast<float>(ci);
    const float fz = gz - static_cast<float>(cj);
    const glm::vec3 n = glm::mix(glm::mix(sample_normal(ci, cj), sample_normal(ci + 1, cj), fx),
                                 glm::mix(sample_normal(ci, cj + 1), sample_normal(ci + 1, cj + 1), fx), fz);
    return glm::normalize(n);
}

std::shared_ptr<const TerrainHeightfield> build_heightfield(const TerrainShape& shape, JobSystem* jobs,
                                                            std::string& error) {
    ENGINE_PROFILE_FUNCTION();
    if (!validate_shape(shape, error)) return nullptr;
    const auto start = std::chrono::steady_clock::now();
    auto out = std::make_shared<TerrainHeightfield>();
    out->shape = shape;
    out->samples = shape.samples();
    out->spacing = shape.spacing();
    out->size = shape.size;
    const std::uint32_t n = out->samples;
    out->heights.resize(std::size_t{n} * n);

    if (shape.procedural()) {
        const NoiseParams params = make_noise_params(shape);
        float* heights = out->heights.data();
        constexpr std::uint32_t kRowsPerJob = 16;
        const std::uint32_t chunks = (n + kRowsPerJob - 1) / kRowsPerJob;
        auto rows = [&](std::uint32_t chunk) {
            const std::uint32_t end = std::min((chunk + 1) * kRowsPerJob, n);
            for (std::uint32_t j = chunk * kRowsPerJob; j < end; ++j) {
                for (std::uint32_t i = 0; i < n; ++i) heights[std::size_t{j} * n + i] = sample_height(params, i, j);
            }
        };
        if (jobs != nullptr && jobs->worker_count() > 0) {
            jobs->parallel_for(chunks, rows, JobPriority::Background);
        } else {
            for (std::uint32_t c = 0; c < chunks; ++c) rows(c);
        }
    } else if (!load_heightmap(shape, *out, error)) {
        return nullptr;
    }

    const auto [lo, hi] = std::minmax_element(out->heights.begin(), out->heights.end());
    out->min_height = *lo;
    out->max_height = *hi;
    build_node_levels(*out);
    out->build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return out;
}

}  // namespace engine::terrain
