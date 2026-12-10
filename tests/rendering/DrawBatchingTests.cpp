#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <array>
#include <random>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "rendering/Camera.h"
#include "rendering/DrawBatching.h"
#include "rendering/DrawCulling.h"
#include "rendering/ShadowCascades.h"
#include "rendering/Skinning.h"

using namespace engine;

// ---- Culling math -----------------------------------------------------------------------------

TEST_CASE("frustum culling keeps boxes in view and rejects boxes behind, beside and past the far plane",
          "[culling]") {
    const glm::mat4 proj = perspective_reverse_z(glm::radians(60.0f), 16.0f / 9.0f, 0.1f, 100.0f);
    const glm::mat4 view = glm::lookAt(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    const FrustumPlanes planes = frustum_planes(proj * view);
    auto visible = [&](glm::vec3 c, float h) { return box_visible(planes, c - glm::vec3(h), c + glm::vec3(h)); };
    REQUIRE(visible({0.0f, 0.0f, -10.0f}, 0.5f));
    REQUIRE_FALSE(visible({0.0f, 0.0f, 10.0f}, 0.5f));    // behind
    REQUIRE_FALSE(visible({50.0f, 0.0f, -10.0f}, 0.5f));  // right of the frustum
    REQUIRE_FALSE(visible({0.0f, 30.0f, -10.0f}, 0.5f));  // above
    REQUIRE_FALSE(visible({0.0f, 0.0f, -150.0f}, 1.0f));  // past the far plane
    REQUIRE(visible({0.0f, 0.0f, -100.5f}, 1.0f));        // straddles the far plane
    REQUIRE(visible({0.0f, 0.0f, 0.0f}, 0.5f));           // contains the camera

    // Infinite far plane: distance alone never culls.
    const FrustumPlanes inf = frustum_planes(perspective_reverse_z(glm::radians(60.0f), 1.0f, 0.1f, 0.0f) * view);
    REQUIRE(box_visible(inf, glm::vec3(-1.0f, -1.0f, -1e5f), glm::vec3(1.0f, 1.0f, -1e5f + 2.0f)));
}

TEST_CASE("transformed bounds contain every transformed corner", "[culling]") {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    for (int t = 0; t < 50; ++t) {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(u(rng), u(rng), u(rng)));
        m = glm::rotate(m, u(rng), glm::normalize(glm::vec3(u(rng), u(rng), u(rng)) + glm::vec3(0.01f)));
        m = glm::scale(m, glm::vec3(0.5f + std::abs(u(rng))));
        const glm::vec3 mn(-1.0f, -2.0f, -0.5f), mx(1.0f, 0.5f, 2.0f);
        const Aabb box = transform_aabb(m, mn, mx);
        for (int i = 0; i < 8; ++i) {
            const glm::vec3 c((i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : mn.z);
            const glm::vec3 w = glm::vec3(m * glm::vec4(c, 1.0f));
            REQUIRE(glm::all(glm::greaterThanEqual(w, box.min - 1e-4f)));
            REQUIRE(glm::all(glm::lessThanEqual(w, box.max + 1e-4f)));
        }
    }
}

TEST_CASE("cascade overlap (the GPU test) matches the light-space test of cascade_overlaps", "[culling][shadows]") {
    CascadeSettings settings;
    settings.max_distance = 40.0f;
    CascadeView view;
    view.position = glm::vec3(1.0f, 2.0f, 3.0f);
    view.forward = glm::normalize(glm::vec3(0.3f, -0.1f, -1.0f));
    view.aspect = 16.0f / 9.0f;
    const glm::vec3 sun = glm::normalize(glm::vec3(0.3f, -1.0f, 0.2f));
    const CascadeSetup s = compute_cascades(view, sun, glm::vec3(-60.0f), glm::vec3(60.0f), settings);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-50.0f, 50.0f);
    int agree = 0, total = 0;
    for (int t = 0; t < 400; ++t) {
        const glm::vec3 c(u(rng), u(rng) * 0.2f, u(rng));
        const glm::vec3 h(0.5f + std::abs(u(rng)) * 0.05f);
        for (std::uint32_t k = 0; k < kShadowCascades; ++k) {
            // gpu_cull.slang inCascade(): xy extents of the 8 transformed corners against [-1, 1].
            glm::vec2 lo(1e30f), hi(-1e30f);
            for (int i = 0; i < 8; ++i) {
                const glm::vec3 p = c + glm::vec3((i & 1) ? h.x : -h.x, (i & 2) ? h.y : -h.y, (i & 4) ? h.z : -h.z);
                const glm::vec2 q = glm::vec2(s.view_proj[k] * glm::vec4(p, 1.0f));
                lo = glm::min(lo, q);
                hi = glm::max(hi, q);
            }
            const bool gpu = hi.x >= -1.0f && hi.y >= -1.0f && lo.x <= 1.0f && lo.y <= 1.0f;
            const bool cpu = cascade_overlaps(s, k, c - h, c + h);
            // The CPU test uses the light-space box around the sphere (radius), the matrix maps
            // that same square to [-1, 1]: identical except for rounding at the edge.
            agree += gpu == cpu ? 1 : 0;
            ++total;
        }
    }
    REQUIRE(agree >= total - 4);
}

// ---- Hi-Z pyramid (occlusion culling) -----------------------------------------------------------

namespace {

// CPU mirror of cull_hiz.slang: level 0 from the depth image, each level from the previous.
std::vector<std::vector<float>> build_hiz(const std::vector<float>& depth, std::uint32_t w, std::uint32_t h,
                                          std::uint32_t levels) {
    std::vector<std::vector<float>> out(levels);
    const std::vector<float>* src = &depth;
    std::uint32_t sw = w, sh = h;
    for (std::uint32_t l = 0; l < levels; ++l) {
        const std::uint32_t dw = hiz_level_size(w, l), dh = hiz_level_size(h, l);
        out[l].assign(std::size_t{dw} * dh, 1.0f);
        for (std::uint32_t y = 0; y < dh; ++y) {
            for (std::uint32_t x = 0; x < dw; ++x) {
                const int bx = static_cast<int>(x) * 2, by = static_cast<int>(y) * 2;
                int ex = x == dw - 1 ? static_cast<int>(sw) - bx : 2;
                int ey = y == dh - 1 ? static_cast<int>(sh) - by : 2;
                ex = std::max(ex, 1);
                ey = std::max(ey, 1);
                float m = 1.0f;
                for (int j = 0; j < ey; ++j) {
                    for (int i = 0; i < ex; ++i) {
                        const int cx = std::min(bx + i, static_cast<int>(sw) - 1);
                        const int cy = std::min(by + j, static_cast<int>(sh) - 1);
                        m = std::min(m, (*src)[static_cast<std::size_t>(cy) * sw + cx]);
                    }
                }
                out[l][std::size_t{y} * dw + x] = m;
            }
        }
        src = &out[l];
        sw = dw;
        sh = dh;
    }
    return out;
}

}  // namespace

TEST_CASE("Hi-Z levels are conservative: every pixel's texel holds at most its depth", "[culling][hiz]") {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (const auto& [w, h] : {std::pair{37u, 23u}, std::pair{64u, 64u}, std::pair{101u, 3u}, std::pair{1715u, 965u}}) {
        std::vector<float> depth(std::size_t{w} * h);
        for (float& d : depth) d = u(rng);
        const std::uint32_t levels = hiz_level_count(w, h, 12);
        const auto hiz = build_hiz(depth, w, h, levels);
        REQUIRE(hiz_level_size(w, levels - 1) * hiz_level_size(h, levels - 1) >= 1);
        for (std::uint32_t l = 0; l < levels; ++l) {
            const std::uint32_t lw = hiz_level_size(w, l), lh = hiz_level_size(h, l);
            for (std::uint32_t y = 0; y < h; y += (h > 200 ? 7 : 1)) {
                for (std::uint32_t x = 0; x < w; x += (w > 200 ? 7 : 1)) {
                    const std::uint32_t tx = std::min(x >> (l + 1), lw - 1), ty = std::min(y >> (l + 1), lh - 1);
                    REQUIRE(hiz[l][std::size_t{ty} * lw + tx] <= depth[std::size_t{y} * w + x]);
                }
            }
        }
    }
}

TEST_CASE("Hi-Z level choice: at most 2x2 texels that cover the whole rectangle", "[culling][hiz]") {
    std::mt19937 rng(5);
    std::uniform_int_distribution<std::uint32_t> u(0, 1700);
    for (int t = 0; t < 2000; ++t) {
        std::uint32_t x0 = u(rng), x1 = u(rng), y0 = u(rng) % 960, y1 = u(rng) % 960;
        if (x0 > x1) std::swap(x0, x1);
        if (y0 > y1) std::swap(y0, y1);
        const std::uint32_t level = hiz_level_for_rect(x0, y0, x1, y1);
        const std::uint32_t s = level + 1;
        REQUIRE((x1 >> s) - (x0 >> s) <= 1);
        REQUIRE((y1 >> s) - (y0 >> s) <= 1);
        if (level > 0) {  // the level below would need more texels
            REQUIRE(((x1 >> level) - (x0 >> level) > 1 || (y1 >> level) - (y0 >> level) > 1));
        }
    }
}

// ---- Level of detail --------------------------------------------------------------------------

TEST_CASE("LOD selection picks the coarsest level within the pixel threshold", "[lod]") {
    const std::array<float, 4> errors = {0.0f, 0.001f, 0.004f, 0.02f};  // model units
    // 1 px threshold; pixels per unit at the object's distance decide.
    REQUIRE(select_lod(errors, 5000.0f, 1.0f, 0, 0.0f) == 0);  // LOD1 error 5 px
    REQUIRE(select_lod(errors, 500.0f, 1.0f, 0, 0.0f) == 1);   // LOD1 0.5 px, LOD2 2 px
    REQUIRE(select_lod(errors, 100.0f, 1.0f, 0, 0.0f) == 2);   // LOD2 0.4 px, LOD3 2 px
    REQUIRE(select_lod(errors, 10.0f, 1.0f, 0, 0.0f) == 3);
    REQUIRE(select_lod(errors, std::numeric_limits<float>::infinity(), 1.0f, 3, 0.25f) == 0);  // inside the box
    const std::array<float, 1> single = {0.0f};
    REQUIRE(select_lod(single, 1.0f, 1.0f, 0, 0.25f) == 0);
    // Bias: a larger threshold reaches coarser levels sooner.
    REQUIRE(select_lod(errors, 500.0f, lod_threshold_pixels(1.0f), 0, 0.0f) == 2);
    REQUIRE(lod_threshold_pixels(0.0f) == Catch::Approx(1.0f));
}

TEST_CASE("LOD hysteresis: no flipping at a boundary distance, switches once outside the band", "[lod]") {
    const std::array<float, 3> errors = {0.0f, 0.01f, 0.05f};
    const float h = 0.25f, threshold = 1.0f, proj = 1000.0f, scale = 1.0f;
    auto ppu = [&](float distance) { return proj * scale / distance; };
    // LOD1 reaches 1 px at distance 10 (error 0.01 * 1000 / 10).
    std::uint32_t lod = select_lod(errors, ppu(9.0f), threshold, 0, h);
    REQUIRE(lod == 0);
    // Walking away: stays at 0 until LOD1's error is below 0.75 px (distance > 13.33).
    for (float d = 9.0f; d < 13.2f; d += 0.05f) {
        lod = select_lod(errors, ppu(d), threshold, lod, h);
        REQUIRE(lod == 0);
    }
    lod = select_lod(errors, ppu(13.5f), threshold, lod, h);
    REQUIRE(lod == 1);
    // Jitter around 10-13 m keeps LOD 1 (inside the band), no flips.
    std::uint32_t flips = 0;
    for (int i = 0; i < 200; ++i) {
        const float d = 11.5f + 1.4f * std::sin(static_cast<float>(i) * 0.7f);
        const std::uint32_t next = select_lod(errors, ppu(d), threshold, lod, h);
        flips += next != lod ? 1u : 0u;
        lod = next;
    }
    REQUIRE(flips == 0);
    REQUIRE(lod == 1);
    // Coming closer than 10 m (LOD1 > 1 px) refines immediately.
    REQUIRE(select_lod(errors, ppu(9.9f), threshold, lod, h) == 0);
    // Without hysteresis the same jitter flips.
    lod = 1;
    flips = 0;
    for (int i = 0; i < 200; ++i) {
        const float d = 10.0f + 0.5f * std::sin(static_cast<float>(i) * 0.7f);
        const std::uint32_t next = select_lod(errors, ppu(d), threshold, lod, 0.0f);
        flips += next != lod ? 1u : 0u;
        lod = next;
    }
    REQUIRE(flips > 10);
}

TEST_CASE("LOD helpers: projection scale, axis scale, distance to box", "[lod]") {
    REQUIRE(lod_projection_scale(glm::radians(90.0f), 1000.0f) == Catch::Approx(500.0f));
    const glm::mat4 m = glm::scale(glm::rotate(glm::mat4(1.0f), 0.7f, glm::vec3(0, 1, 0)), glm::vec3(2.0f, 3.0f, 0.5f));
    REQUIRE(max_axis_scale(m) == Catch::Approx(3.0f));
    REQUIRE(distance_to_box(glm::vec3(0.0f), glm::vec3(-1.0f), glm::vec3(1.0f)) == 0.0f);
    REQUIRE(distance_to_box(glm::vec3(4.0f, 0.0f, 0.0f), glm::vec3(-1.0f), glm::vec3(1.0f)) == Catch::Approx(3.0f));
    REQUIRE(distance_to_box(glm::vec3(4.0f, 5.0f, 0.0f), glm::vec3(-1.0f), glm::vec3(1.0f)) ==
            Catch::Approx(5.0f));  // (3, 4, 0)
}

// ---- Instancing batches --------------------------------------------------------------------------

TEST_CASE("instancing: objects of the same mesh, material and LOD share one batch range", "[instancing]") {
    // Two models: model A has items {0, 1} with 3 LODs, model B one item with 1 LOD.
    // Batch ids as the renderer assigns them: item base + lod.
    const std::uint32_t a0 = 0, a1 = 3, b0 = 6;  // 7 batches
    // Recording order (pipeline, model, material): B's batch first, then A's.
    const std::vector<std::uint32_t> order = {6, 3, 4, 5, 0, 1, 2};
    BatchTable t;
    t.begin(7);
    struct Obj {
        std::uint32_t batch;
    };
    std::vector<Obj> objects;
    for (int i = 0; i < 100; ++i) objects.push_back({a0 + 0});    // 100 near bottles, LOD 0
    for (int i = 0; i < 40; ++i) objects.push_back({a0 + 2});     // 40 far bottles, LOD 2
    for (int i = 0; i < 100; ++i) objects.push_back({a1 + 0});    // their second item, LOD 0
    for (int i = 0; i < 3; ++i) objects.push_back({b0});
    std::shuffle(objects.begin(), objects.end(), std::mt19937(1));
    for (const Obj& o : objects) t.add(o.batch);
    t.finish(order);

    // One instanced draw per used batch: 4 draws for 243 objects.
    REQUIRE(t.active().size() == 4);
    REQUIRE(std::vector<std::uint32_t>(t.active().begin(), t.active().end()) == std::vector<std::uint32_t>{6, 3, 0, 2});
    REQUIRE(t.count(a0) == 100);
    REQUIRE(t.count(a0 + 2) == 40);
    REQUIRE(t.count(a0 + 1) == 0);
    REQUIRE(t.count(b0) == 3);
    REQUIRE(t.total() == 243);
    // Ranges are contiguous in recording order and do not overlap.
    std::uint32_t expected = 0;
    for (const std::uint32_t b : t.active()) {
        REQUIRE(t.first(b) == expected);
        expected += t.count(b);
    }
    REQUIRE(expected == t.total());

    // Filling the ranges (as the CPU fallback and the GPU culling shader do: first + counter).
    std::vector<std::uint32_t> cursor(7, 0), list(t.total(), ~0u);
    for (std::uint32_t i = 0; i < objects.size(); ++i) {
        const std::uint32_t b = objects[i].batch;
        list[t.first(b) + cursor[b]++] = pack_draw_entry(i, b - (b >= a1 && b < b0 ? a1 : 0));
    }
    REQUIRE(std::none_of(list.begin(), list.end(), [](std::uint32_t e) { return e == ~0u; }));
    for (const std::uint32_t b : t.active()) {
        for (std::uint32_t k = 0; k < t.count(b); ++k) {
            REQUIRE(objects[list[t.first(b) + k] & kEntryInstanceMask].batch == b);
        }
    }

    // Next frame reuses the table without stale counts.
    t.begin(7);
    t.add(b0);
    t.finish(order);
    REQUIRE(t.active().size() == 1);
    REQUIRE(t.count(a0) == 0);
    REQUIRE(t.first(b0) == 0);
}

TEST_CASE("draw entries pack the instance and the LOD", "[instancing]") {
    const std::uint32_t e = pack_draw_entry(123456, 3);
    REQUIRE((e & kEntryInstanceMask) == 123456);
    REQUIRE(((e >> 24) & 0xFu) == 3);
}

TEST_CASE("shadow casters use the coarsest level below half a cascade texel, never finer than the camera's",
          "[lod][shadows]") {
    const std::array<float, 4> errors = {0.0f, 0.001f, 0.004f, 0.02f};
    REQUIRE(shadow_lod(errors, 1.0f, 0.002f, 0.5f, 0) == 1);  // half texel = 1 mm
    REQUIRE(shadow_lod(errors, 1.0f, 0.05f, 0.5f, 0) == 3);   // far cascade: coarsest
    REQUIRE(shadow_lod(errors, 2.0f, 0.002f, 0.5f, 0) == 0);  // scaled-up instance: errors double
    REQUIRE(shadow_lod(errors, 1.0f, 0.002f, 0.5f, 2) == 2);  // camera already coarser
    const std::uint32_t w = pack_cull_batch(1234, 2, {0, 1, 2, 3});
    REQUIRE((w & (kMaxBatchIds - 1)) == 1234);
    REQUIRE(((w >> 22) & 3u) == 2);
    for (std::uint32_t c = 0; c < 4; ++c) REQUIRE(((w >> (24 + 2 * c)) & 3u) == c);
}

// ---- GPU skinning (Skinning.h) ------------------------------------------------------------------

namespace {

// A model with an unskinned primitive (vertices 0..2), a skinned one (3..6) and another
// unskinned one after it (7..9).
ModelData skinning_test_model() {
    ModelData m;
    m.vertices.resize(10);
    m.skin_vertices.resize(10);
    m.indices = {0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9};
    ModelPrimitive a;
    a.first_index = 0;
    a.index_count = 3;
    ModelPrimitive b;
    b.first_index = 3;
    b.index_count = 6;
    b.skin = 0;
    ModelPrimitive c;
    c.first_index = 9;
    c.index_count = 3;
    m.primitives = {a, b, c};
    for (std::uint32_t v = 3; v <= 6; ++v) {
        m.skin_vertices[v].joints = {static_cast<std::uint16_t>(v - 3), 0, 0, 0};
        m.skin_vertices[v].weights = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    }
    // A joint index with zero weight does not count toward the palette size.
    m.skin_vertices[6].joints[1] = 40;
    return m;
}

}  // namespace

TEST_CASE("skinned vertex range spans the skinned primitives and their weighted joints", "[skinning]") {
    const ModelData m = skinning_test_model();
    const SkinnedVertexRange r = skinned_vertex_range(m);
    REQUIRE(r.valid());
    REQUIRE(r.first == 3);
    REQUIRE(r.end == 7);
    REQUIRE(r.count() == 4);
    REQUIRE(r.palette_size == 4);  // joints 0..3 carry weight; joint 40 has weight 0

    ModelData unskinned = m;
    unskinned.skin_vertices.clear();  // loaded without animations
    REQUIRE_FALSE(skinned_vertex_range(unskinned).valid());

    ModelData no_skinned_primitive = m;
    no_skinned_primitive.primitives[1].skin = -1;
    REQUIRE_FALSE(skinned_vertex_range(no_skinned_primitive).valid());

    ModelData mismatched = m;
    mismatched.skin_vertices.pop_back();  // not parallel to the vertices: not trusted
    REQUIRE_FALSE(skinned_vertex_range(mismatched).valid());
}

TEST_CASE("a skinning range is used only when both palettes hold it and it covers the GPU mesh's joints",
          "[skinning]") {
    anim::SkinningFrame frame;
    frame.matrices.resize(30);
    frame.previous_matrices.resize(30);
    anim::SkinRange r;
    r.offset = 6;
    r.count = 24;
    REQUIRE(skin_range_usable(r, frame, 24));
    REQUIRE(skin_range_usable(r, frame, 20));       // a smaller palette is read in range
    REQUIRE_FALSE(skin_range_usable(r, frame, 25));  // stale GPU mesh after a hot reload: unskinned
    REQUIRE_FALSE(skin_range_usable(r, frame, 0));   // the GPU mesh has no skinning data

    anim::SkinRange none;  // count 0: not skinned
    REQUIRE_FALSE(skin_range_usable(none, frame, 24));

    anim::SkinRange past = r;
    past.offset = 7;  // 7 + 24 > 30
    REQUIRE_FALSE(skin_range_usable(past, frame, 24));
    frame.previous_matrices.resize(20);  // last frame's palettes must hold it too
    REQUIRE_FALSE(skin_range_usable(r, frame, 24));
}

TEST_CASE("skinned vertex capacities round up to whole granules", "[skinning]") {
    REQUIRE(skinned_capacity_for(0) == kSkinnedVertexGranule);
    REQUIRE(skinned_capacity_for(1) == kSkinnedVertexGranule);
    REQUIRE(skinned_capacity_for(kSkinnedVertexGranule) == kSkinnedVertexGranule);
    REQUIRE(skinned_capacity_for(1729) % kSkinnedVertexGranule == 0);
    REQUIRE(skinned_capacity_for(1729) >= 1729);
    REQUIRE(skinned_capacity_for(1729) < 1729 + kSkinnedVertexGranule);
}

TEST_CASE("instance data carries the skinning word after the matrices", "[skinning]") {
    // shaders/include/instancing.slang reads InstanceData as three float4x4 then a uint4.
    REQUIRE(offsetof(gpu::InstanceData, skin) == 3 * sizeof(glm::mat4));
    const gpu::InstanceData d = pack_instance(glm::mat4(1.0f), glm::mat4(1.0f));
    REQUIRE(d.skin == glm::uvec4(0u));  // unskinned unless the renderer sets it
    // shaders/skinning.slang (skinVertices) reads SkinDispatch as uint4 counts, uint4 morph, then the jobs.
    REQUIRE(offsetof(gpu::SkinDispatch, morph) == sizeof(glm::uvec4));
    REQUIRE(offsetof(gpu::SkinDispatch, jobs) == 2 * sizeof(glm::uvec4));
    REQUIRE(offsetof(gpu::SkinJob, morph_offset) == 3 * sizeof(std::uint32_t));
}
