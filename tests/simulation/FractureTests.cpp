#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>

#include "simulation/Fracture.h"

using namespace engine;
using namespace engine::fracture;
using Catch::Approx;

namespace {

// A box with split vertices per face (24 vertices, like an exported glTF cube).
SourceMesh make_box(glm::vec3 half) {
    SourceMesh m;
    const glm::vec3 n[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const glm::vec3& normal : n) {
        // Two axes of the face with u x v = normal.
        const glm::vec3 u = std::abs(normal.x) > 0.5f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        const glm::vec3 v = glm::cross(normal, u);
        const glm::vec3 uu = glm::cross(v, normal);  // u' with u' x v = normal
        const auto base = static_cast<std::uint32_t>(m.vertices.size());
        const float s[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (const auto& c : s) {
            Vertex vx;
            vx.position = (normal + uu * c[0] + v * c[1]) * half;
            vx.normal = normal;
            vx.tangent = glm::vec4(uu, 1.0f);
            vx.uv = glm::vec2(c[0] * 0.5f + 0.5f, c[1] * 0.5f + 0.5f);
            m.vertices.push_back(vx);
        }
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    return m;
}

// Icosphere: shared vertices (exactly closed), `levels` subdivisions.
SourceMesh make_sphere(float radius, int levels) {
    const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
    std::vector<glm::vec3> p = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                                {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (auto& v : p) v = glm::normalize(v);
    std::vector<std::uint32_t> f = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2,
                                    10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4,
                                    11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
    for (int l = 0; l < levels; ++l) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mid;
        auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            const auto key = std::minmax(a, b);
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            p.push_back(glm::normalize(p[a] + p[b]));
            return mid[key] = static_cast<std::uint32_t>(p.size() - 1);
        };
        std::vector<std::uint32_t> g;
        for (std::size_t i = 0; i < f.size(); i += 3) {
            const std::uint32_t a = f[i], b = f[i + 1], c = f[i + 2];
            const std::uint32_t ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
            g.insert(g.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        f = std::move(g);
    }
    SourceMesh m;
    for (const glm::vec3& v : p) {
        Vertex vx;
        vx.position = v * radius;
        vx.normal = v;
        m.vertices.push_back(vx);
    }
    m.indices = f;
    return m;
}

// Torus around Y: a non-convex closed surface (cuts through it give caps with holes).
SourceMesh make_torus(float major, float minor, std::uint32_t nu, std::uint32_t nv) {
    SourceMesh m;
    for (std::uint32_t i = 0; i < nu; ++i) {
        for (std::uint32_t j = 0; j < nv; ++j) {
            const float u = 6.2831853f * static_cast<float>(i) / static_cast<float>(nu);
            const float v = 6.2831853f * static_cast<float>(j) / static_cast<float>(nv);
            Vertex vx;
            const glm::vec3 c(std::cos(u) * major, 0.0f, std::sin(u) * major);
            vx.normal = glm::vec3(std::cos(u) * std::cos(v), std::sin(v), std::sin(u) * std::cos(v));
            vx.position = c + vx.normal * minor;
            vx.uv = glm::vec2(static_cast<float>(i) / nu, static_cast<float>(j) / nv);
            m.vertices.push_back(vx);
        }
    }
    auto id = [&](std::uint32_t i, std::uint32_t j) { return (i % nu) * nv + (j % nv); };
    for (std::uint32_t i = 0; i < nu; ++i) {
        for (std::uint32_t j = 0; j < nv; ++j) {
            const std::uint32_t a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
            m.indices.insert(m.indices.end(), {a, d, c, a, c, b});
        }
    }
    return m;
}

void check_chunks(const SourceMesh& mesh, const Result& r, std::uint32_t interior) {
    const double input = mesh_volume(mesh.vertices, mesh.indices);
    double sum = 0.0;
    for (const Chunk& c : r.chunks) {
        INFO("chunk with " << c.indices.size() / 3 << " triangles");
        CHECK(open_edge_count(c.vertices, c.indices) == 0);
        const double v = mesh_volume(c.vertices, c.indices);
        CHECK(v > 0.0);
        CHECK(v == Approx(c.volume).epsilon(1e-3));
        sum += v;
        CHECK(c.interior_triangles > 0);
        CHECK(!c.hull_points.empty());
        CHECK(c.hull_points.size() <= kMaxHullPoints);
        bool has_interior = false;
        for (const Submesh& s : c.submeshes) has_interior |= s.material == interior;
        CHECK(has_interior);
        // The centroid lies inside the chunk's bounds.
        CHECK(glm::all(glm::greaterThanEqual(c.centroid, c.bounds_min - 1e-4f)));
        CHECK(glm::all(glm::lessThanEqual(c.centroid, c.bounds_max + 1e-4f)));
    }
    CHECK(sum == Approx(input).epsilon(1e-4));
    CHECK(r.input_volume == Approx(input).epsilon(1e-5));
}

}  // namespace

TEST_CASE("Voronoi fracture of a box: volumes add up and every chunk is closed", "[simulation][fracture]") {
    const SourceMesh box = make_box({1.0f, 0.5f, 0.25f});
    VoronoiParams p;
    p.chunks = 16;
    p.seed = 7;
    p.interior_material = 1;
    Result r;
    std::string error;
    REQUIRE(voronoi(box, p, r, error));
    CHECK(r.chunks.size() == 16);  // every site lies inside the box
    CHECK(r.sites_in_bounds == 0);
    CHECK(r.input_volume == Approx(1.0f));
    check_chunks(box, r, 1);
    // Cut faces: unit normals, flat (their normal is perpendicular to every edge of the face).
    for (const Chunk& c : r.chunks) {
        for (const Submesh& s : c.submeshes) {
            if (s.material != 1) continue;
            for (std::uint32_t i = s.first_index; i < s.first_index + s.index_count; i += 3) {
                const Vertex &a = c.vertices[c.indices[i]], &b = c.vertices[c.indices[i + 1]];
                CHECK(glm::length(a.normal) == Approx(1.0f));
                CHECK(std::abs(glm::dot(a.normal, b.position - a.position)) < 1e-4f);
            }
        }
    }
}

TEST_CASE("Voronoi fracture of a sphere and of a torus (caps with holes)", "[simulation][fracture]") {
    std::string error;
    SECTION("sphere") {
        const SourceMesh sphere = make_sphere(0.8f, 3);
        VoronoiParams p;
        p.chunks = 24;
        p.seed = 3;
        p.interior_material = 2;
        Result r;
        REQUIRE(voronoi(sphere, p, r, error));
        CHECK(r.chunks.size() == 24);
        check_chunks(sphere, r, 2);
    }
    SECTION("torus") {
        const SourceMesh torus = make_torus(1.0f, 0.3f, 48, 24);
        for (std::uint32_t seed : {1u, 2u, 9u}) {
            VoronoiParams p;
            p.chunks = 6;  // few big cells: some cut through the ring's hole
            p.seed = seed;
            p.interior_material = 1;
            Result r;
            REQUIRE(voronoi(torus, p, r, error));
            check_chunks(torus, r, 1);
        }
    }
}

TEST_CASE("Voronoi fracture is deterministic, serial or parallel", "[simulation][fracture]") {
    const SourceMesh sphere = make_sphere(1.0f, 2);
    VoronoiParams p;
    p.chunks = 12;
    p.seed = 42;
    Result a, b, c;
    std::string error;
    REQUIRE(voronoi(sphere, p, a, error));
    REQUIRE(voronoi(sphere, p, b, error));
    // A "parallel" runner that visits the cells backwards gives the same result.
    p.parallel_for = [](std::uint32_t n, const std::function<void(std::uint32_t)>& body) {
        for (std::uint32_t i = n; i-- > 0;) body(i);
    };
    REQUIRE(voronoi(sphere, p, c, error));
    for (const Result* other : {&b, &c}) {
        REQUIRE(other->chunks.size() == a.chunks.size());
        for (std::size_t i = 0; i < a.chunks.size(); ++i) {
            const Chunk &x = a.chunks[i], &y = other->chunks[i];
            REQUIRE(x.vertices.size() == y.vertices.size());
            CHECK(x.indices == y.indices);
            CHECK(std::memcmp(x.vertices.data(), y.vertices.data(), x.vertices.size() * sizeof(Vertex)) == 0);
            CHECK(x.centroid == y.centroid);
        }
    }
    // Another seed gives other pieces.
    p.seed = 43;
    Result d;
    REQUIRE(voronoi(sphere, p, d, error));
    CHECK(d.chunks[0].centroid != a.chunks[0].centroid);
}

TEST_CASE("Impact fracture puts more, smaller pieces near the point", "[simulation][fracture]") {
    const SourceMesh box = make_box({1.0f, 1.0f, 0.2f});
    VoronoiParams p;
    p.chunks = 20;
    p.has_impact = true;
    p.impact_point = glm::vec3(0.8f, 0.8f, 0.0f);
    p.impact_radius = 0.5f;
    p.impact_share = 0.6f;
    Result r;
    std::string error;
    REQUIRE(voronoi(box, p, r, error));
    check_chunks(box, r, 0);
    std::uint32_t near = 0;
    for (const Chunk& c : r.chunks) near += glm::length(c.site - p.impact_point) <= 0.5f ? 1u : 0u;
    CHECK(near >= 12);
}

TEST_CASE("Voronoi fracture rejects degenerate inputs", "[simulation][fracture]") {
    Result r;
    std::string error;
    VoronoiParams p;
    const SourceMesh box = make_box(glm::vec3(0.5f));
    SECTION("chunk count") {
        p.chunks = 1;
        CHECK_FALSE(voronoi(box, p, r, error));
        CHECK(error.find("chunks") != std::string::npos);
        p.chunks = kMaxChunks + 1;
        CHECK_FALSE(voronoi(box, p, r, error));
    }
    SECTION("no triangles") {
        CHECK_FALSE(voronoi(SourceMesh{}, p, r, error));
        CHECK(!error.empty());
    }
    SECTION("index out of range") {
        SourceMesh m = box;
        m.indices[4] = 999;
        CHECK_FALSE(voronoi(m, p, r, error));
        CHECK(error.find("out of range") != std::string::npos);
    }
    SECTION("non-finite position") {
        SourceMesh m = box;
        m.vertices[0].position.x = std::nanf("");
        CHECK_FALSE(voronoi(m, p, r, error));
        CHECK(error.find("non-finite") != std::string::npos);
    }
    SECTION("open surface") {
        SourceMesh m = box;
        m.indices.resize(m.indices.size() - 3);
        CHECK_FALSE(voronoi(m, p, r, error));
        CHECK(error.find("closed") != std::string::npos);
    }
    SECTION("flat (closed but no volume)") {
        SourceMesh m;
        m.vertices.resize(3);
        m.vertices[1].position = {1, 0, 0};
        m.vertices[2].position = {0, 1, 0};
        m.indices = {0, 1, 2, 0, 2, 1};
        CHECK_FALSE(voronoi(m, p, r, error));
        CHECK(error.find("volume") != std::string::npos);
    }
    SECTION("inside out is turned around") {
        SourceMesh m = box;
        for (std::size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
        p.chunks = 4;
        REQUIRE(voronoi(m, p, r, error));
        CHECK(r.flipped);
        double sum = 0.0;
        for (const Chunk& c : r.chunks) {
            CHECK(open_edge_count(c.vertices, c.indices) == 0);
            sum += mesh_volume(c.vertices, c.indices);
        }
        CHECK(sum == Approx(1.0));
    }
}

TEST_CASE("Voronoi fracture of a 10k-triangle model into 32 chunks (timing)", "[simulation][fracture]") {
    const SourceMesh torus = make_torus(1.0f, 0.35f, 100, 50);  // 10000 triangles
    REQUIRE(torus.indices.size() / 3 == 10000);
    VoronoiParams p;
    p.chunks = 32;
    p.seed = 5;
    p.interior_material = 1;
    Result r;
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(voronoi(torus, p, r, error));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::size_t tris = 0;
    for (const Chunk& c : r.chunks) tris += c.indices.size() / 3;
    std::printf("[fracture] 10000 triangles -> %zu chunks (%zu triangles) in %.1f ms (one thread)\n", r.chunks.size(),
                tris, ms);
    check_chunks(torus, r, 1);
}
