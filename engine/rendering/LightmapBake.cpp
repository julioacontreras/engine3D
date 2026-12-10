#include "rendering/LightmapBake.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <thread>

#include "assets/GltfLoader.h"
#include "assets/LightmapFile.h"
#include "simulation/TerrainHeightfield.h"

namespace engine::lightmap {
namespace {

float luminance(glm::vec3 c) { return glm::dot(c, glm::vec3(0.2126f, 0.7152f, 0.0722f)); }

// Runs body(y0, y1) over `rows` split across threads.
template <typename Fn>
void parallel_rows(std::uint32_t rows, std::uint32_t threads, Fn&& body) {
    if (threads == 0) threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    threads = std::min(threads, std::max(rows, 1u));
    if (threads <= 1) {
        body(0u, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (std::uint32_t t = 0; t < threads; ++t) {
        const std::uint32_t y0 = rows * t / threads, y1 = rows * (t + 1) / threads;
        pool.emplace_back([&body, y0, y1] { body(y0, y1); });
    }
    for (std::thread& t : pool) t.join();
}

// Closest point of segment ab to p: distance and the parameter along it.
float segment_distance(glm::vec2 p, glm::vec2 a, glm::vec2 b, float& t) {
    const glm::vec2 ab = b - a;
    const float len2 = glm::dot(ab, ab);
    t = len2 > 0.0f ? std::clamp(glm::dot(p - a, ab) / len2, 0.0f, 1.0f) : 0.0f;
    return glm::length(p - (a + ab * t));
}

}  // namespace

void pack_rects(std::span<PackRect> rects, std::uint32_t max_size, std::uint32_t& page_size, std::uint32_t& layers) {
    max_size = std::max(max_size, 64u);
    std::uint32_t largest = 1;
    for (PackRect& r : rects) {
        if (r.width > max_size || r.height > max_size) {
            const float s = static_cast<float>(max_size) / static_cast<float>(std::max(r.width, r.height));
            r.width = std::max(1u, static_cast<std::uint32_t>(static_cast<float>(r.width) * s));
            r.height = std::max(1u, static_cast<std::uint32_t>(static_cast<float>(r.height) * s));
        }
        r.width = std::max(r.width, 1u);
        r.height = std::max(r.height, 1u);
        largest = std::max({largest, r.width, r.height});
    }
    // The smallest multiple of 128 texels that holds the largest rect, grown in steps of 128 while
    // the rects' area would fill more than 70% of a page (shelves waste some).
    const auto round_up = [](std::uint32_t v) { return (v + 127u) / 128u * 128u; };
    page_size = std::max(128u, round_up(largest));
    std::uint64_t area = 0;
    for (const PackRect& r : rects) area += std::uint64_t{r.width} * r.height;
    while (page_size + 128u <= max_size && area > std::uint64_t{page_size} * page_size * 7 / 10) page_size += 128u;
    page_size = std::min(page_size, std::max(max_size, largest));

    std::vector<std::uint32_t> order(rects.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return rects[a].height > rects[b].height; });
    layers = rects.empty() ? 0 : 1;
    std::uint32_t x = 0, y = 0, shelf = 0, layer = 0;
    for (std::uint32_t i : order) {
        PackRect& r = rects[i];
        if (x + r.width > page_size) {  // next shelf
            x = 0;
            y += shelf;
            shelf = 0;
        }
        if (y + r.height > page_size) {  // next page
            ++layer;
            x = y = shelf = 0;
            layers = layer + 1;
        }
        r.layer = layer;
        r.x = x;
        r.y = y;
        x += r.width;
        shelf = std::max(shelf, r.height);
    }
}

bool in_mesh(const ModelData& model, const ModelPrimitive& p, std::int32_t mesh) {
    if (p.skinned()) return false;
    if (mesh < 0) return true;
    const auto k = static_cast<std::size_t>(mesh);
    return k < model.meshes.size() && p.mesh == k && p.node == model.meshes[k].first_node;
}

bool mesh_uv2_bounds(const ModelData& model, std::int32_t mesh, glm::vec2& min, glm::vec2& max) {
    if (model.uv2.size() != model.vertices.size()) return false;
    min = glm::vec2(1.0f);
    max = glm::vec2(0.0f);
    bool any = false;
    for (const ModelPrimitive& p : model.primitives) {
        if (!in_mesh(model, p, mesh)) continue;
        for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count; ++i) {
            const glm::vec2 uv = model.uv2[model.indices[i]];
            min = glm::min(min, uv);
            max = glm::max(max, uv);
            any = true;
        }
    }
    min = glm::clamp(min, glm::vec2(0.0f), glm::vec2(1.0f));
    max = glm::clamp(max, glm::vec2(0.0f), glm::vec2(1.0f));
    return any && max.x > min.x && max.y > min.y;
}

void rasterize_instance(const ModelData& model, const glm::mat4& world, glm::vec4 so, std::uint32_t size,
                        float texel_size, std::uint32_t instance, std::span<Texel> page, std::int32_t mesh) {
    if (model.uv2.size() != model.vertices.size() || page.size() < std::size_t{size} * size) return;
    const glm::mat3 linear(world);
    const glm::mat3 normal_matrix = glm::transpose(glm::inverse(linear));
    const float fs = static_cast<float>(size);
    const int isize = static_cast<int>(size);
    for (const ModelPrimitive& p : model.primitives) {
        if (!in_mesh(model, p, mesh)) continue;
        for (std::uint32_t i = p.first_index; i + 2 < p.first_index + p.index_count; i += 3) {
            const std::uint32_t v[3] = {model.indices[i], model.indices[i + 1], model.indices[i + 2]};
            glm::vec2 t[3];
            glm::vec3 wp[3];
            for (int k = 0; k < 3; ++k) {
                t[k] = (model.uv2[v[k]] * glm::vec2(so.x, so.y) + glm::vec2(so.z, so.w)) * fs;
                wp[k] = glm::vec3(world * glm::vec4(model.vertices[v[k]].position, 1.0f));
            }
            const float area = (t[1].x - t[0].x) * (t[2].y - t[0].y) - (t[2].x - t[0].x) * (t[1].y - t[0].y);
            if (std::abs(area) < 1e-10f) continue;
            glm::vec3 ng = glm::cross(wp[1] - wp[0], wp[2] - wp[0]);
            if (glm::length(ng) < 1e-20f) continue;
            ng = glm::normalize(ng);
            const glm::vec3 n_avg = normal_matrix * (model.vertices[v[0]].normal + model.vertices[v[1]].normal +
                                                     model.vertices[v[2]].normal);
            if (glm::dot(ng, n_avg) < 0.0f) ng = -ng;
            const int x0 = std::max(0, static_cast<int>(std::floor(std::min({t[0].x, t[1].x, t[2].x}) - 1.0f)));
            const int x1 = std::min(isize - 1, static_cast<int>(std::ceil(std::max({t[0].x, t[1].x, t[2].x}) + 1.0f)));
            const int y0 = std::max(0, static_cast<int>(std::floor(std::min({t[0].y, t[1].y, t[2].y}) - 1.0f)));
            const int y1 = std::min(isize - 1, static_cast<int>(std::ceil(std::max({t[0].y, t[1].y, t[2].y}) + 1.0f)));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const glm::vec2 c(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
                    float w0 = ((t[1].x - c.x) * (t[2].y - c.y) - (t[2].x - c.x) * (t[1].y - c.y)) / area;
                    float w1 = ((t[2].x - c.x) * (t[0].y - c.y) - (t[0].x - c.x) * (t[2].y - c.y)) / area;
                    float w2 = 1.0f - w0 - w1;
                    float quality = 1.0f;  // 1 inside; 2 + distance near an edge
                    if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) {
                        float best = 1e30f;
                        for (int e = 0; e < 3; ++e) {
                            float s = 0.0f;
                            const float d = segment_distance(c, t[e], t[(e + 1) % 3], s);
                            if (d < best) {
                                best = d;
                                glm::vec3 w(0.0f);
                                w[e] = 1.0f - s;
                                w[(e + 1) % 3] = s;
                                w0 = w.x;
                                w1 = w.y;
                                w2 = w.z;
                            }
                        }
                        if (best > 0.75f) continue;
                        quality = 2.0f + best;
                    }
                    Texel& tx = page[static_cast<std::size_t>(y) * size + static_cast<std::size_t>(x)];
                    if (tx.position.w != 0.0f && tx.position.w <= quality) continue;
                    const glm::vec3 pos = wp[0] * w0 + wp[1] * w1 + wp[2] * w2;
                    glm::vec3 n = normal_matrix * (model.vertices[v[0]].normal * w0 + model.vertices[v[1]].normal * w1 +
                                                   model.vertices[v[2]].normal * w2);
                    n = glm::length(n) > 1e-12f ? glm::normalize(n) : ng;
                    if (glm::dot(n, ng) < 0.0f) n = -n;
                    tx.position = glm::vec4(pos, quality);
                    tx.normal = glm::vec4(n, texel_size);
                    tx.geometric = glm::vec4(ng, static_cast<float>(instance));
                }
            }
        }
    }
}

std::uint64_t terrain_signature(const terrain::TerrainHeightfield& h) {
    // FNV-1a over the placement and a 65 x 65 grid of heights (a full hash of millions of heights
    // would cost milliseconds at every scene commit; an edit that changes no grid sample and no
    // extreme is not detected).
    std::uint64_t f = 1469598103934665603ull;
    const auto mix = [&f](const void* data, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < n; ++i) f = (f ^ b[i]) * 1099511628211ull;
    };
    mix(&h.samples, sizeof(h.samples));
    mix(&h.size, sizeof(h.size));
    mix(&h.min_height, sizeof(h.min_height));
    mix(&h.max_height, sizeof(h.max_height));
    if (h.samples < 2 || h.heights.size() < std::size_t{h.samples} * h.samples) return f;
    constexpr std::uint32_t kGrid = 65;
    for (std::uint32_t j = 0; j < kGrid; ++j) {
        for (std::uint32_t i = 0; i < kGrid; ++i) {
            const float v = h.sample(i * (h.samples - 1) / (kGrid - 1), j * (h.samples - 1) / (kGrid - 1));
            mix(&v, sizeof(v));
        }
    }
    return f;
}

std::uint32_t terrain_lightmap_texels(const terrain::TerrainHeightfield& h, float texels_per_unit,
                                      std::uint32_t max_size) {
    const float wanted = std::ceil(h.size * std::max(texels_per_unit, 1e-3f));
    const auto limit = static_cast<float>(std::max(max_size, 2 * kTerrainBorder + 16) - 2 * kTerrainBorder);
    return static_cast<std::uint32_t>(std::clamp(wanted, 16.0f, limit));
}

void rasterize_terrain(const terrain::TerrainHeightfield& h, const glm::vec3& origin, std::uint32_t cells,
                       std::uint32_t texels, glm::vec4 so, std::uint32_t size, std::uint32_t instance,
                       std::span<Texel> page) {
    if (h.samples < 2 || h.size <= 0.0f || texels == 0 || page.size() < std::size_t{size} * size) return;
    const std::uint32_t n = cells == 0 ? h.samples - 1 : std::min(cells, h.samples - 1);
    const float cell = h.size / static_cast<float>(n);
    const auto vertex = [&](std::uint32_t i, std::uint32_t j) {
        const float x = static_cast<float>(i) * cell, z = static_cast<float>(j) * cell;
        return glm::vec3(x, h.height_at(x, z), z);
    };
    const float texel_size = h.size / static_cast<float>(texels);
    const float fs = static_cast<float>(size);
    for (std::uint32_t ty = 0; ty < texels; ++ty) {
        for (std::uint32_t tx = 0; tx < texels; ++tx) {
            const glm::vec2 uv((static_cast<float>(tx) + 0.5f) / static_cast<float>(texels),
                               (static_cast<float>(ty) + 0.5f) / static_cast<float>(texels));
            const glm::vec2 page_uv = uv * glm::vec2(so.x, so.y) + glm::vec2(so.z, so.w);
            const auto px = static_cast<std::int64_t>(std::floor(page_uv.x * fs));
            const auto py = static_cast<std::int64_t>(std::floor(page_uv.y * fs));
            if (px < 0 || py < 0 || px >= static_cast<std::int64_t>(size) || py >= static_cast<std::int64_t>(size)) continue;
            // The point on the ray-traced copy's triangle (RayTracedOutdoor: cells split along
            // (i, j) - (i + 1, j + 1)), so its rays leave the surface they would otherwise start under.
            const float x = uv.x * h.size, z = uv.y * h.size;
            const auto i = std::min(static_cast<std::uint32_t>(x / cell), n - 1);
            const auto j = std::min(static_cast<std::uint32_t>(z / cell), n - 1);
            const float fx = std::clamp(x / cell - static_cast<float>(i), 0.0f, 1.0f);
            const float fz = std::clamp(z / cell - static_cast<float>(j), 0.0f, 1.0f);
            const glm::vec3 a = vertex(i, j), b = vertex(i + 1, j), c = vertex(i, j + 1), d = vertex(i + 1, j + 1);
            glm::vec3 p, ng;
            if (fx >= fz) {  // triangle a, d, b
                p = a + fx * (b - a) + fz * (d - b);
                ng = glm::cross(d - a, b - a);
            } else {  // triangle a, c, d
                p = a + fz * (c - a) + fx * (d - c);
                ng = glm::cross(c - a, d - a);
            }
            ng = glm::length(ng) > 1e-20f ? glm::normalize(ng) : glm::vec3(0.0f, 1.0f, 0.0f);
            if (ng.y < 0.0f) ng = -ng;
            glm::vec3 nrm = h.normal_at(x, z);
            if (glm::dot(nrm, ng) < 0.0f) nrm = ng;
            Texel& t = page[static_cast<std::size_t>(py) * size + static_cast<std::size_t>(px)];
            t.position = glm::vec4(p + origin, 1.0f);
            t.normal = glm::vec4(nrm, texel_size);
            t.geometric = glm::vec4(ng, static_cast<float>(instance));
        }
    }
}

void resolve_means(std::span<const Texel> gbuffer, std::span<const Accumulated> sums, std::uint32_t size,
                   std::span<FilterTexel> out) {
    const std::size_t n = std::size_t{size} * size;
    if (gbuffer.size() < n || sums.size() < n || out.size() < n) return;
    // Means and the noise of each mean (standard deviation of the luminance mean).
    for (std::size_t i = 0; i < n; ++i) {
        const Accumulated& a = sums[i];
        const float count = a.radiance.w;
        out[i] = FilterTexel{};
        if (gbuffer[i].position.w == 0.0f || count <= 0.0f || a.moments.y > 0.5f * count) continue;
        const glm::vec3 color = glm::vec3(a.radiance) / count;
        const glm::vec3 dir = a.direction.w > 0.0f ? glm::vec3(a.direction) / a.direction.w : glm::vec3(0.0f);
        const float mean = luminance(color);
        const float var = std::max(a.moments.x / count - mean * mean, 0.0f);
        out[i].color = glm::vec4(color, std::sqrt(var / count));
        out[i].direction = glm::vec4(dir, 1.0f);
    }
}

void atrous_filter(std::span<const Texel> gbuffer, std::uint32_t size, std::span<FilterTexel> texels,
                   std::uint32_t threads) {
    const std::size_t n = std::size_t{size} * size;
    if (gbuffer.size() < n || texels.size() < n) return;
    static constexpr float kKernel[5] = {1.0f / 16.0f, 1.0f / 4.0f, 3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f};
    std::vector<FilterTexel> next(n);
    const int isize = static_cast<int>(size);
    float sigma_scale = 1.0f;
    for (int step : kAtrousSteps) {
        parallel_rows(size, threads, [&](std::uint32_t r0, std::uint32_t r1) {
            for (std::uint32_t y = r0; y < r1; ++y) {
                for (std::uint32_t x = 0; x < size; ++x) {
                    const std::size_t i = std::size_t{y} * size + x;
                    next[i] = texels[i];
                    if (texels[i].direction.w == 0.0f) continue;
                    const glm::vec3 p = glm::vec3(gbuffer[i].position);
                    const glm::vec3 nrm = glm::vec3(gbuffer[i].normal);
                    const float texel = std::max(gbuffer[i].normal.w, 1e-4f);
                    const float lum = luminance(glm::vec3(texels[i].color));
                    const float sl = 4.0f * texels[i].color.w * sigma_scale + 0.02f * lum + 1e-5f;
                    glm::vec3 cs(0.0f), ds(0.0f);
                    float ws = 0.0f;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const int qy = static_cast<int>(y) + dy * step;
                        if (qy < 0 || qy >= isize) continue;
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int qx = static_cast<int>(x) + dx * step;
                            if (qx < 0 || qx >= isize) continue;
                            const std::size_t q = static_cast<std::size_t>(qy) * size + static_cast<std::size_t>(qx);
                            if (texels[q].direction.w == 0.0f) continue;
                            const glm::vec3 pq = glm::vec3(gbuffer[q].position) - p;
                            const float dist = glm::length(pq);
                            if (dist > 3.0f * texel * static_cast<float>(step) + 1e-4f) continue;  // another chart
                            const float plane = std::abs(glm::dot(nrm, pq)) / texel;
                            const float wn = std::pow(std::max(glm::dot(nrm, glm::vec3(gbuffer[q].normal)), 0.0f), 32.0f);
                            const glm::vec3 qc = glm::vec3(texels[q].color);
                            const float wl = std::exp(-std::abs(luminance(qc) - lum) / sl);
                            const float w = kKernel[dx + 2] * kKernel[dy + 2] * wn * wl * std::exp(-plane);
                            cs += qc * w;
                            ds += glm::vec3(texels[q].direction) * w;
                            ws += w;
                        }
                    }
                    if (ws > 0.0f) {
                        next[i].color = glm::vec4(cs / ws, texels[i].color.w);
                        next[i].direction = glm::vec4(ds / ws, 1.0f);
                    }
                }
            }
        });
        std::copy(next.begin(), next.end(), texels.begin());
        sigma_scale *= 0.5f;  // the noise left after each pass
    }
}

void finish_resolve(std::span<const FilterTexel> texels, std::uint32_t size, std::span<Resolved> out,
                    std::uint32_t dilate) {
    const std::size_t n = std::size_t{size} * size;
    if (texels.size() < n || out.size() < n) return;
    std::vector<glm::vec3> color(n), dir(n);
    std::vector<std::uint8_t> valid(n);
    for (std::size_t i = 0; i < n; ++i) {
        color[i] = glm::vec3(texels[i].color);
        dir[i] = glm::vec3(texels[i].direction);
        valid[i] = texels[i].direction.w != 0.0f ? 1 : 0;
    }
    const int isize = static_cast<int>(size);
    // Dilation into the padding (and texels inside geometry).
    std::vector<std::uint8_t> next_valid(valid);
    for (std::uint32_t pass = 0; pass < dilate; ++pass) {
        next_valid = valid;
        for (int y = 0; y < isize; ++y) {
            for (int x = 0; x < isize; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * size + static_cast<std::size_t>(x);
                if (valid[i]) continue;
                glm::vec3 c(0.0f), d(0.0f);
                float w = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int qx = x + dx, qy = y + dy;
                        if (qx < 0 || qy < 0 || qx >= isize || qy >= isize) continue;
                        const std::size_t q = static_cast<std::size_t>(qy) * size + static_cast<std::size_t>(qx);
                        if (!valid[q]) continue;
                        c += color[q];
                        d += dir[q];
                        w += 1.0f;
                    }
                }
                if (w > 0.0f) {
                    color[i] = c / w;
                    dir[i] = d / w;
                    next_valid[i] = 1;
                }
            }
        }
        valid.swap(next_valid);
    }
    for (std::size_t i = 0; i < n; ++i) {
        out[i].valid = valid[i] != 0;
        out[i].irradiance = valid[i] ? glm::max(color[i], glm::vec3(0.0f)) : glm::vec3(0.0f);
        const float len = glm::length(dir[i]);
        out[i].direction = len > 1.0f ? dir[i] / len : dir[i];
    }
}

void resolve_page(std::span<const Texel> gbuffer, std::span<const Accumulated> sums, std::uint32_t size,
                  std::span<Resolved> out, std::uint32_t dilate, std::uint32_t threads) {
    const std::size_t n = std::size_t{size} * size;
    if (gbuffer.size() < n || sums.size() < n || out.size() < n) return;
    std::vector<FilterTexel> texels(n);
    resolve_means(gbuffer, sums, size, texels);
    atrous_filter(gbuffer, size, texels, threads);
    finish_resolve(texels, size, out, dilate);
}

void encode_page(std::span<const Resolved> page, std::span<std::uint32_t> irradiance, std::span<std::uint32_t> direction) {
    const std::size_t n = std::min({page.size(), irradiance.size(), direction.size()});
    for (std::size_t i = 0; i < n; ++i) {
        irradiance[i] = pack_rgb9e5(page[i].irradiance);
        const glm::vec3 d = glm::clamp(page[i].direction * 0.5f + 0.5f, 0.0f, 1.0f);
        const auto b = [](float v) { return static_cast<std::uint32_t>(std::lround(v * 255.0f)); };
        direction[i] = b(d.x) | (b(d.y) << 8) | (b(d.z) << 16) | (255u << 24);
    }
}

}  // namespace engine::lightmap
