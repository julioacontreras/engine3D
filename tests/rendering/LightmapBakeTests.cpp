// Baked lightmaps, CPU side (Phase 10b): page packing, the texel G-buffer raster, the denoise and
// dilation, RGB9E5, and the bundle files round trip.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>

#include <glm/gtc/matrix_transform.hpp>

#include "assets/GltfLoader.h"
#include "assets/LightmapFile.h"
#include "rendering/LightmapBake.h"

using namespace engine;
using Catch::Approx;

TEST_CASE("lightmap packing: rects never overlap and stay inside their page", "[lightmap]") {
    std::vector<lightmap::PackRect> rects;
    std::mt19937 rng(7);
    for (int i = 0; i < 200; ++i) {
        const std::uint32_t s = 8 + rng() % 120;
        rects.push_back({s, 8 + static_cast<std::uint32_t>(rng() % 120)});
    }
    rects.push_back({3000, 3000});  // larger than a page: shrunk to it
    std::uint32_t size = 0, layers = 0;
    lightmap::pack_rects(rects, 1024, size, layers);
    CHECK(size == 1024);
    CHECK(layers >= 2);
    for (std::size_t i = 0; i < rects.size(); ++i) {
        const lightmap::PackRect& a = rects[i];
        CHECK(a.x + a.width <= size);
        CHECK(a.y + a.height <= size);
        CHECK(a.layer < layers);
        for (std::size_t j = i + 1; j < rects.size(); ++j) {
            const lightmap::PackRect& b = rects[j];
            if (a.layer != b.layer) continue;
            const bool apart = a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y;
            CHECK(apart);
        }
    }
    // Deterministic.
    std::vector<lightmap::PackRect> again(rects.size());
    for (std::size_t i = 0; i < rects.size(); ++i) again[i] = {rects[i].width, rects[i].height};
    std::uint32_t s2 = 0, l2 = 0;
    lightmap::pack_rects(again, 1024, s2, l2);
    for (std::size_t i = 0; i < rects.size(); ++i) CHECK((again[i].x == rects[i].x && again[i].y == rects[i].y));
}

TEST_CASE("lightmap raster: a quad covers its texels with world positions and normals", "[lightmap]") {
    ModelData m;
    for (const glm::vec2 c : {glm::vec2(0, 0), glm::vec2(1, 0), glm::vec2(1, 1), glm::vec2(0, 1)}) {
        MeshVertex v{};
        v.position = glm::vec3(c.x * 2.0f, 0.0f, c.y * 2.0f);  // a 2 m floor
        v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        m.vertices.push_back(v);
        m.uv2.push_back(c * 0.5f + 0.25f);  // the middle half of the atlas
    }
    m.indices = {0, 2, 1, 0, 3, 2};
    ModelPrimitive p;
    p.index_count = 6;
    m.primitives.push_back(p);
    const std::uint32_t size = 32;
    std::vector<lightmap::Texel> page(size * size);
    const glm::mat4 world = glm::translate(glm::mat4(1.0f), glm::vec3(10.0f, 1.0f, 0.0f));
    lightmap::rasterize_instance(m, world, glm::vec4(1.0f, 1.0f, 0.0f, 0.0f), size, 0.125f, 3, page);
    std::size_t inside = 0, edge = 0;
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const lightmap::Texel& t = page[y * size + x];
            if (t.position.w == 1.0f) {
                ++inside;
                CHECK(x >= 8);
                CHECK(x < 24);
                // UV (x + 0.5) / 32 -> floor x = (u - 0.25) x 4 + 10.
                CHECK(t.position.x == Approx(((static_cast<float>(x) + 0.5f) / 32.0f - 0.25f) * 4.0f + 10.0f).margin(1e-4));
                CHECK(t.position.y == Approx(1.0f));
                CHECK(t.normal.y == Approx(1.0f));
                CHECK(t.geometric.w == 3.0f);
            } else if (t.position.w >= 2.0f) {
                ++edge;
            }
        }
    }
    CHECK(inside == 16 * 16);
    CHECK(edge == 16 * 4 + 4);  // the ring of texels the quad grazes (within 0.75 texel of its edges)
}

TEST_CASE("lightmap resolve: noise is filtered, edges kept, padding dilated", "[lightmap]") {
    const std::uint32_t size = 32;
    std::vector<lightmap::Texel> g(size * size);
    std::vector<lightmap::Accumulated> sums(size * size);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> noise(-0.3f, 0.3f);
    for (std::uint32_t y = 4; y < 28; ++y) {
        for (std::uint32_t x = 4; x < 28; ++x) {
            const std::size_t i = y * size + x;
            // Two walls at right angles (normals differ): left half lit 1, right half 0.2.
            const bool left = x < 16;
            g[i].position = glm::vec4(left ? 0.0f : 0.1f * static_cast<float>(x - 16), static_cast<float>(y) * 0.1f,
                                      left ? 0.1f * static_cast<float>(x) : 1.6f, 1.0f);
            g[i].normal = glm::vec4(left ? glm::vec3(1, 0, 0) : glm::vec3(0, 0, -1), 0.1f);
            const float v = (left ? 1.0f : 0.2f) * (1.0f + noise(rng));
            sums[i].radiance = glm::vec4(glm::vec3(v) * 16.0f, 16.0f);
            sums[i].direction = glm::vec4(g[i].normal.x, 0.0f, g[i].normal.z, 1.0f) * 16.0f;
            // Per-path variance 0.2 (the mean of 16 paths is noisy by ~0.11).
            sums[i].moments = glm::vec4((v * v + 0.2f) * 16.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    std::vector<lightmap::Resolved> out(size * size);
    lightmap::resolve_page(g, sums, size, out, 2, 2);
    float before_left = 0.0f, after_left = 0.0f, after_right = 0.0f, worst_right = 0.0f;
    int n_left = 0, n_right = 0;
    for (std::uint32_t y = 6; y < 26; ++y) {
        for (std::uint32_t x = 6; x < 26; ++x) {
            const std::size_t i = y * size + x;
            const float v = out[i].irradiance.g;
            if (x < 15) {
                before_left += std::abs(sums[i].radiance.g / 16.0f - 1.0f);
                after_left += std::abs(v - 1.0f);
                ++n_left;
            }
            if (x > 16) {
                after_right += std::abs(v - 0.2f);
                worst_right = std::max(worst_right, v);
                ++n_right;
            }
        }
    }
    INFO("left before " << before_left / n_left << ", after " << after_left / n_left << "; right " << after_right / n_right);
    CHECK(after_left < 0.5f * before_left);   // noise halved at least
    CHECK(worst_right < 0.35f);               // the bright wall (1.0) did not bleed onto the dark one (0.2)
    CHECK(out[3 * size + 10].valid);   // dilated one texel out
    CHECK(out[2 * size + 10].valid);   // and two
    CHECK_FALSE(out[0].valid);
}

TEST_CASE("RGB9E5 round trip and the bundle files", "[lightmap]") {
    for (const glm::vec3 c : {glm::vec3(0.0f), glm::vec3(1.0f, 0.5f, 0.25f), glm::vec3(1000.0f, 3.0f, 0.001f),
                              glm::vec3(0.02f, 0.03f, 0.04f)}) {
        const glm::vec3 d = lightmap::unpack_rgb9e5(lightmap::pack_rgb9e5(c));
        const float m = std::max({c.r, c.g, c.b});
        for (int k = 0; k < 3; ++k) CHECK(std::abs(d[k] - c[k]) <= m / 256.0f + 1e-6f);
    }
    CHECK(lightmap::pack_rgb9e5(glm::vec3(-1.0f, NAN, 0.0f)) == 0u);

    lightmap::LightmapBundle b;
    b.mode = lightmap::Mode::Full;
    b.size = 64;
    b.layers = 2;
    for (std::uint32_t i = 0; i < 64 * 64 * 2; ++i) {
        b.irradiance.push_back(lightmap::pack_rgb9e5(glm::vec3(static_cast<float>(i % 97) * 0.01f)));
        b.direction.push_back(0xFF808080u + (i % 7));
    }
    lightmap::InstanceRecord r;
    r.entity = "hall";
    r.model = "assets/Hall.glb";
    r.geometry_hash = 0xDEADBEEF12345678ull;
    r.world = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f));
    r.layer = 1;
    r.scale_offset = glm::vec4(0.5f, 0.25f, 0.125f, 0.0f);
    b.instances.push_back(r);
    b.probes.valid = true;
    b.probes.counts = glm::uvec3(2, 3, 4);
    b.probes.origin = glm::vec3(-1.0f);
    b.probes.spacing = glm::vec3(1.5f);
    b.probes.width = 16;
    b.probes.height = 8;
    b.probes.texels.assign(16 * 8 * 4, 0x3C00);
    const std::filesystem::path folder = std::filesystem::temp_directory_path() / "engine_tests_lightmap_bundle";
    std::string error;
    REQUIRE(lightmap::write_bundle(folder, b, lightmap::BakeInfo{}, error));
    lightmap::LightmapBundle read;
    REQUIRE(lightmap::read_bundle(folder, read, error));
    CHECK(read.mode == lightmap::Mode::Full);
    CHECK(read.size == 64);
    CHECK(read.layers == 2);
    CHECK(read.irradiance == b.irradiance);
    CHECK(read.direction == b.direction);
    REQUIRE(read.instances.size() == 1);
    CHECK(read.instances[0].entity == "hall");
    CHECK(read.instances[0].geometry_hash == r.geometry_hash);
    CHECK(read.instances[0].world == r.world);
    CHECK(read.instances[0].layer == 1u);
    CHECK(read.instances[0].scale_offset == r.scale_offset);
    CHECK(read.probes.valid);
    CHECK(read.probes.counts == b.probes.counts);
    CHECK(read.probes.texels == b.probes.texels);
    std::filesystem::remove_all(folder);
    CHECK_FALSE(lightmap::read_bundle(folder, read, error));
}
