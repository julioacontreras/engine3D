#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "TempGameFolder.h"
#include "assets/ClusterLod.h"
#include "assets/GltfLoader.h"

using namespace engine;

namespace {

// A welded icosphere (no seams: uv from the direction) with a little relief, appended to `model` as
// one primitive. 20 * 4^subdivisions triangles.
void add_icosphere(ModelData& model, std::uint32_t subdivisions, glm::vec3 center, float radius) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<glm::vec3> pos = {{-1, t, 0}, {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
                                  {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
    for (glm::vec3& p : pos) p = glm::normalize(p);
    std::vector<std::uint32_t> tri = {0, 11, 5, 0, 5,  1,  0, 1, 7, 0, 7,  10, 0, 10, 11, 1, 5, 9, 5, 11,
                                      4, 11, 10, 2, 10, 7,  6, 7, 1, 8, 3,  9,  4, 3,  4,  2, 3, 2, 6, 3,
                                      6, 8,  3,  8, 9,  4,  9, 5, 2, 4, 11, 6,  2, 10, 8,  6, 7, 9, 8, 1};
    for (std::uint32_t s = 0; s < subdivisions; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mid;
        auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            const auto key = std::minmax(a, b);
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            pos.push_back(glm::normalize(pos[a] + pos[b]));
            const auto i = static_cast<std::uint32_t>(pos.size() - 1);
            mid.emplace(key, i);
            return i;
        };
        std::vector<std::uint32_t> next;
        for (std::size_t i = 0; i < tri.size(); i += 3) {
            const std::uint32_t a = tri[i], b = tri[i + 1], c = tri[i + 2];
            const std::uint32_t ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
            next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        tri = std::move(next);
    }
    const auto base = static_cast<std::uint32_t>(model.vertices.size());
    for (const glm::vec3& n : pos) {
        const float relief = 1.0f + 0.05f * std::sin(n.x * 9.0f) * std::sin(n.y * 7.0f) * std::sin(n.z * 8.0f);
        model.vertices.push_back(MeshVertex{center + n * radius * relief, n, glm::vec4(1, 0, 0, 1),
                                            glm::vec2(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f)});
    }
    ModelPrimitive p;
    p.first_index = static_cast<std::uint32_t>(model.indices.size());
    for (std::uint32_t i : tri) model.indices.push_back(base + i);
    p.index_count = static_cast<std::uint32_t>(tri.size());
    p.bounds_min = center - glm::vec3(radius * 1.05f);
    p.bounds_max = center + glm::vec3(radius * 1.05f);
    p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
    model.primitives.push_back(p);
}

// Edges (by position) used by a number of triangles other than two: holes or overlaps in a cut of
// a closed surface. Triangles whose corners share a position are skipped (zero area).
std::size_t open_edges(const ModelData& m, const std::vector<std::uint32_t>& indices) {
    std::map<std::array<float, 3>, std::uint32_t> ids;
    auto id = [&](std::uint32_t v) {
        const glm::vec3 p = m.vertices[v].position;
        return ids.emplace(std::array<float, 3>{p.x, p.y, p.z}, static_cast<std::uint32_t>(ids.size())).first->second;
    };
    std::map<std::pair<std::uint32_t, std::uint32_t>, int> edges;
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        const std::uint32_t a = id(indices[i]), b = id(indices[i + 1]), c = id(indices[i + 2]);
        if (a == b || b == c || c == a) continue;
        ++edges[std::minmax(a, b)];
        ++edges[std::minmax(b, c)];
        ++edges[std::minmax(c, a)];
    }
    std::size_t bad = 0;
    for (const auto& [e, n] : edges) bad += n != 2 ? 1 : 0;
    return bad;
}

std::multiset<std::array<std::uint32_t, 3>> triangle_set(const std::uint32_t* idx, std::size_t count) {
    std::multiset<std::array<std::uint32_t, 3>> out;
    for (std::size_t i = 0; i < count; i += 3) {
        std::array<std::uint32_t, 3> t{idx[i], idx[i + 1], idx[i + 2]};
        while (!(t[0] <= t[1] && t[0] <= t[2])) std::rotate(t.begin(), t.begin() + 1, t.end());
        out.insert(t);
    }
    return out;
}

bool contains(const glm::vec4& outer, const glm::vec4& inner) {
    return glm::length(glm::vec3(outer) - glm::vec3(inner)) + inner.w <= outer.w * 1.0001f + 1e-5f;
}

const VirtualGeometryOptions kOn{VirtualGeometryMode::On, 0};

}  // namespace

TEST_CASE("the cluster DAG keeps full detail at threshold 0 and coarsens monotonically", "[assets][clusters]") {
    ModelData model;
    add_icosphere(model, 6, glm::vec3(0.0f), 1.0f);  // 81920 triangles
    const auto data = build_virtual_geometry(model, kOn, nullptr);
    REQUIRE(data != nullptr);
    REQUIRE(data->primitives.size() == 1);
    const VirtualPrimitive& p = data->primitives[0];
    CHECK(p.leaf_triangles == model.primitives[0].index_count / 3);
    CHECK(p.level_count > 4);

    // Every cluster: at most 128 triangles; its own error and sphere inside its group's.
    for (std::uint32_t i = p.first_cluster; i < p.first_cluster + p.cluster_count; ++i) {
        const VirtualCluster& c = data->clusters[i];
        REQUIRE(c.triangles() > 0);
        REQUIRE(c.triangles() <= kClusterMaxTriangles);
        REQUIRE(c.lod_error <= c.parent_error);
        REQUIRE(contains(c.parent_sphere, c.lod_sphere));
    }
    // Threshold 0: exactly the original triangles.
    const std::vector<std::uint32_t> full = virtual_geometry_cut(*data, p, 0.0f);
    CHECK(triangle_set(full.data(), full.size()) ==
          triangle_set(model.indices.data() + model.primitives[0].first_index, model.primitives[0].index_count));
    // Coarser thresholds draw fewer triangles; the coarsest is a single small cluster set.
    std::size_t previous = full.size();
    for (const float threshold : {0.001f, 0.004f, 0.016f, 0.064f, 1e29f}) {
        const std::size_t n = virtual_geometry_cut(*data, p, threshold).size();
        CHECK(n <= previous);
        previous = n;
    }
    CHECK(previous <= kClusterMaxTriangles * 3 * 2);
}

TEST_CASE("every cut through the cluster DAG is watertight", "[assets][clusters]") {
    ModelData model;
    add_icosphere(model, 6, glm::vec3(0.0f), 1.0f);
    const auto data = build_virtual_geometry(model, kOn, nullptr);
    REQUIRE(data != nullptr);
    const VirtualPrimitive& p = data->primitives[0];
    REQUIRE(open_edges(model, virtual_geometry_cut(*data, p, 0.0f)) == 0);
    SECTION("uniform thresholds") {
        for (const float threshold : {0.0005f, 0.002f, 0.008f, 0.03f, 0.1f, 1e29f}) {
            INFO("threshold " << threshold);
            CHECK(open_edges(model, virtual_geometry_cut(*data, p, threshold)) == 0);
        }
    }
    SECTION("perspective views that mix levels") {
        // Close to the surface: fine detail near the camera, coarse on the far side.
        for (const glm::vec3 camera : {glm::vec3(0, 0, 1.3f), glm::vec3(1.1f, 0.6f, 0.2f), glm::vec3(0, 3, 0),
                                       glm::vec3(-0.2f, -1.15f, 0.3f)}) {
            INFO("camera " << camera.x << " " << camera.y << " " << camera.z);
            const std::vector<std::uint32_t> cut = virtual_geometry_cut_perspective(*data, p, camera, 1.0f, 720.0f, 1.0f);
            CHECK(!cut.empty());
            CHECK(cut.size() < model.primitives[0].index_count);
            CHECK(open_edges(model, cut) == 0);
        }
    }
}

TEST_CASE("the group hierarchy reaches every cluster once", "[assets][clusters]") {
    ModelData model;
    add_icosphere(model, 5, glm::vec3(0.0f), 1.0f);
    const auto data = build_virtual_geometry(model, kOn, nullptr);
    REQUIRE(data != nullptr);
    const VirtualPrimitive& p = data->primitives[0];
    std::vector<int> seen(data->clusters.size(), 0);
    std::uint32_t depth = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> stack;
    for (std::uint32_t r = 0; r < p.level_count; ++r) stack.emplace_back(p.first_node + r, 1u);
    while (!stack.empty()) {
        const auto [n, d] = stack.back();
        stack.pop_back();
        depth = std::max(depth, d);
        const VirtualNode& node = data->nodes[n];
        if (node.leaf()) {
            for (std::uint32_t c = node.first; c < node.first + node.count; ++c) {
                ++seen[c];
                // The leaf's sphere and error are those of the cluster's group.
                REQUIRE(contains(node.sphere, data->clusters[c].parent_sphere));
                REQUIRE(node.error >= data->clusters[c].parent_error);
            }
        } else {
            for (std::uint32_t c = node.first; c < node.first + node.count; ++c) {
                REQUIRE(contains(node.sphere, data->nodes[c].sphere));
                REQUIRE(node.error >= data->nodes[c].error);
                stack.emplace_back(c, d + 1);
            }
        }
    }
    CHECK(depth == p.tree_depth);
    for (std::uint32_t c = p.first_cluster; c < p.first_cluster + p.cluster_count; ++c) REQUIRE(seen[c] == 1);
}

TEST_CASE("virtual geometry eligibility, parallel build and cache", "[assets][clusters]") {
    ModelData model;
    add_icosphere(model, 5, glm::vec3(0.0f), 1.0f);          // 20480 triangles
    add_icosphere(model, 2, glm::vec3(3.0f, 0, 0), 1.0f);    // 320: below the Auto threshold
    add_icosphere(model, 5, glm::vec3(6.0f, 0, 0), 1.0f);
    model.primitives[2].skin = 0;                             // skinned: never

    const VirtualGeometryOptions automatic{VirtualGeometryMode::Auto, 8192};
    CHECK(virtual_primitive_eligible(model, 0, automatic));
    CHECK_FALSE(virtual_primitive_eligible(model, 1, automatic));
    CHECK(virtual_primitive_eligible(model, 1, kOn));
    CHECK_FALSE(virtual_primitive_eligible(model, 2, kOn));
    CHECK_FALSE(virtual_primitive_eligible(model, 0, VirtualGeometryOptions{VirtualGeometryMode::Off, 0}));

    const auto serial = build_virtual_geometry(model, kOn, nullptr);
    REQUIRE(serial != nullptr);
    REQUIRE(serial->primitives.size() == 2);
    CHECK(serial->find(0) != nullptr);
    CHECK(serial->find(1) != nullptr);
    CHECK(serial->find(2) == nullptr);
    // Primitives built in another order (as a job system might): the same result.
    const auto reversed = build_virtual_geometry(
        model, kOn, [](std::uint32_t count, const std::function<void(std::uint32_t)>& body) {
            for (std::uint32_t i = count; i-- > 0;) body(i);
        });
    REQUIRE(reversed != nullptr);
    CHECK(reversed->indices == serial->indices);
    CHECK(reversed->clusters.size() == serial->clusters.size());
    CHECK(reversed->key == serial->key);

    test::TempGameFolder game;
    const std::filesystem::path file = virtual_geometry_file_path(game.path(), "assets/rocks/big rock.glb");
    CHECK(file.filename() == "assets_rocks_big rock.glb.vgeo");
    std::string error;
    REQUIRE(write_virtual_geometry_file(file, *serial, error));
    VirtualGeometryData read;
    REQUIRE(read_virtual_geometry_file(file, serial->key, read, error));
    CHECK(read.indices == serial->indices);
    CHECK(read.clusters.size() == serial->clusters.size());
    CHECK(read.nodes.size() == serial->nodes.size());
    CHECK(read.primitives.size() == serial->primitives.size());
    CHECK(std::memcmp(read.clusters.data(), serial->clusters.data(), read.clusters.size() * sizeof(VirtualCluster)) == 0);
    // Another geometry (or other options): not used.
    CHECK_FALSE(read_virtual_geometry_file(file, serial->key + 1, read, error));
    CHECK(virtual_geometry_key(model, automatic) != serial->key);
    ModelData moved = model;
    moved.vertices[0].position.x += 0.001f;
    CHECK(virtual_geometry_key(moved, kOn) != serial->key);
    // A truncated file: rejected.
    std::filesystem::resize_file(file, std::filesystem::file_size(file) / 2);
    CHECK_FALSE(read_virtual_geometry_file(file, serial->key, read, error));
}
