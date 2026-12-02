// Vegetation scatter (Phase 9c): the terrain material layer rules, a layer's placement rules,
// and the scatter itself (deterministic, density, bounds, rules respected, clearance above the
// sea and the beach, clustering).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simulation/TerrainHeightfield.h"
#include "simulation/VegetationScatter.h"

using namespace engine;
using namespace engine::vegetation;
using Catch::Approx;

namespace {

// A heightfield built by hand: height(x, z) for local coordinates, `cells` cells of `spacing` m.
template <typename Fn>
terrain::TerrainHeightfield make_heightfield(std::uint32_t cells, float spacing, Fn height) {
    terrain::TerrainHeightfield h;
    h.samples = cells + 1;
    h.spacing = spacing;
    h.size = static_cast<float>(cells) * spacing;
    h.shape.height = 100.0f;
    h.shape.resolution = cells;
    h.shape.size = h.size;
    h.heights.resize(std::size_t{h.samples} * h.samples);
    h.min_height = 1e30f;
    h.max_height = -1e30f;
    for (std::uint32_t j = 0; j < h.samples; ++j) {
        for (std::uint32_t i = 0; i < h.samples; ++i) {
            const float y = height(static_cast<float>(i) * spacing, static_cast<float>(j) * spacing);
            h.heights[std::size_t{j} * h.samples + i] = y;
            h.min_height = std::min(h.min_height, y);
            h.max_height = std::max(h.max_height, y);
        }
    }
    return h;
}

}  // namespace

TEST_CASE("vegetation: terrain layer weights follow the terrain shader's rules", "[vegetation]") {
    terrain::TerrainMaterial m;  // snow above 72% of the height, rock above 34 degrees
    const glm::vec3 flat(0.0f, 1.0f, 0.0f);
    const glm::vec3 steep = glm::normalize(glm::vec3(1.0f, 0.6f, 0.0f));  // about 59 degrees
    SurfaceWeights w = surface_weights(m, 10.0f, flat, 0.0f, 100.0f, 100.0f);
    CHECK(w.grass + w.dirt + w.rock + w.snow == Approx(1.0f));
    CHECK(w.grass > 0.5f);
    w = surface_weights(m, 10.0f, steep, 0.0f, 100.0f, 100.0f);
    CHECK(w.rock > 0.9f);
    w = surface_weights(m, 95.0f, flat, 0.0f, 100.0f, 100.0f);
    CHECK(w.snow > 0.9f);
    m.beach_height = 5.0f;
    w = surface_weights(m, 2.0f, flat, 0.0f, 100.0f, 100.0f);
    CHECK(w.dirt > 0.9f);
    CHECK(w.of(kGrass | kDirt) == Approx(w.grass + w.dirt));
}

TEST_CASE("vegetation: a layer's placement rules", "[vegetation]") {
    ModelLayer l;
    l.slope = {0.0f, 30.0f};
    l.height = {10.0f, 200.0f};
    l.surfaces = kGrass;
    l.water_margin = 1.0f;
    Site s;
    s.height = 50.0f;
    s.world_height = 50.0f;
    s.normal = glm::vec3(0.0f, 1.0f, 0.0f);
    s.surfaces = SurfaceWeights{};
    WaterLine water;
    CHECK(layer_allows(l, s, water));
    Site steep = s;
    steep.normal = glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f));  // 45 degrees
    CHECK_FALSE(layer_allows(l, steep, water));
    Site low = s;
    low.height = 5.0f;
    CHECK_FALSE(layer_allows(l, low, water));
    Site rocky = s;
    rocky.surfaces = {0.2f, 0.0f, 0.8f, 0.0f};
    CHECK_FALSE(layer_allows(l, rocky, water));
    l.surfaces = kGrass | kRock;
    CHECK(layer_allows(l, rocky, water));
    // The sea: world height must clear the sea level by the margin.
    water.has_sea = true;
    water.sea_level = 49.5f;
    CHECK_FALSE(layer_allows(l, s, water));
    water.sea_level = 48.0f;
    CHECK(layer_allows(l, s, water));
    // The beach line (local height).
    water.has_sea = false;
    water.beach_height = 49.5f;
    CHECK_FALSE(layer_allows(l, s, water));

    ModelLayer d;
    d.density = 0.01f;
    CHECK(cell_size(d) == Approx(10.0f));
    d.spacing = 4.0f;
    CHECK(cell_size(d) == 4.0f);
}

TEST_CASE("vegetation: scatter is deterministic, dense as asked and on the ground", "[vegetation]") {
    const terrain::TerrainHeightfield flat = make_heightfield(256, 1.0f, [](float, float) { return 20.0f; });
    ScatterInput in;
    in.heights = &flat;
    in.origin = glm::vec3(-128.0f, 5.0f, -128.0f);
    in.seed = 7;
    ModelLayer l;
    l.density = 0.02f;  // 0.02 / m^2 over 256 x 256 m: about 1311 instances
    l.cluster = 0.0f;
    l.height = {0.0f, 100.0f};
    l.scale = {0.5f, 2.0f};
    l.sink = 0.1f;
    const LayerResult a = scatter_layer(in, l, 0);
    const LayerResult b = scatter_layer(in, l, 0);
    REQUIRE(a.instances.size() == b.instances.size());
    for (std::size_t i = 0; i < a.instances.size(); ++i) {
        CHECK(a.instances[i].position == b.instances[i].position);
        CHECK(a.instances[i].seed == b.instances[i].seed);
    }
    const double expected = 0.02 * 256.0 * 256.0;
    CHECK(static_cast<double>(a.instances.size()) == Approx(expected).epsilon(0.1));
    for (const Instance& inst : a.instances) {
        CHECK(inst.position.x >= -128.0f);
        CHECK(inst.position.x <= 128.0f);
        CHECK(inst.position.z >= -128.0f);
        CHECK(inst.position.z <= 128.0f);
        CHECK(inst.scale >= 0.5f);
        CHECK(inst.scale <= 2.0f);
        CHECK(inst.position.y == Approx(25.0f - 0.1f * inst.scale));  // origin + ground - sink
        CHECK(inst.tilt_x == 0.0f);                                   // flat ground, upright
    }
    // Another layer index or seed scatters differently.
    const LayerResult c = scatter_layer(in, l, 1);
    REQUIRE_FALSE(c.instances.empty());
    CHECK(c.instances.front().position != a.instances.front().position);
}

TEST_CASE("vegetation: scatter respects slope, height, water and clusters", "[vegetation]") {
    // A ramp: flat below x = 100, a 45 degree slope above.
    const terrain::TerrainHeightfield ramp =
        make_heightfield(256, 1.0f, [](float x, float) { return x < 100.0f ? 10.0f : 10.0f + (x - 100.0f); });
    ScatterInput in;
    in.heights = &ramp;
    ModelLayer l;
    l.density = 0.05f;
    l.slope = {0.0f, 25.0f};
    l.surfaces = kAllSurfaces;
    l.cluster = 0.0f;
    LayerResult r = scatter_layer(in, l, 0);
    REQUIRE_FALSE(r.instances.empty());
    for (const Instance& inst : r.instances) CHECK(inst.position.x < 101.5f);

    // Only above 60 m (on the slope) and steep enough.
    l.slope = {30.0f, 60.0f};
    l.height = {60.0f, 1000.0f};
    r = scatter_layer(in, l, 0);
    REQUIRE_FALSE(r.instances.empty());
    for (const Instance& inst : r.instances) CHECK(inst.position.y >= 60.0f - l.sink * inst.scale - 1e-3f);

    // A sea at 50 m keeps everything below 50 + margin bare.
    l.slope = {0.0f, 90.0f};
    l.height = {-1e9f, 1e9f};
    in.water.has_sea = true;
    in.water.sea_level = 50.0f;
    l.water_margin = 2.0f;
    r = scatter_layer(in, l, 0);
    REQUIRE_FALSE(r.instances.empty());
    for (const Instance& inst : r.instances) CHECK(inst.position.y + l.sink * inst.scale >= 52.0f - 1e-3f);

    // Alignment tilts instances on the slope.
    l.align = 1.0f;
    r = scatter_layer(in, l, 0);
    REQUIRE_FALSE(r.instances.empty());
    CHECK(std::abs(r.instances.front().tilt_x) > 0.5f);

    // Clusters: about the same total, less even (more empty cells in clearings).
    const terrain::TerrainHeightfield flat = make_heightfield(512, 1.0f, [](float, float) { return 0.0f; });
    ScatterInput f;
    f.heights = &flat;
    ModelLayer even;
    even.density = 0.01f;
    even.cluster = 0.0f;
    even.height = {-10.0f, 10.0f};
    ModelLayer grove = even;
    grove.cluster = 1.0f;
    grove.cluster_size = 60.0f;
    const auto e = scatter_layer(f, even, 0).instances.size();
    const auto g = scatter_layer(f, grove, 0).instances.size();
    CHECK(static_cast<double>(g) == Approx(static_cast<double>(e)).epsilon(0.35));
    // Count instances per 32 m block: clustering raises the spread between blocks.
    auto spread = [&](const ModelLayer& layer) {
        std::vector<int> blocks(16 * 16, 0);
        for (const Instance& inst : scatter_layer(f, layer, 0).instances) {
            const int bx = std::clamp(static_cast<int>(inst.position.x / 32.0f), 0, 15);
            const int bz = std::clamp(static_cast<int>(inst.position.z / 32.0f), 0, 15);
            ++blocks[static_cast<std::size_t>(bz * 16 + bx)];
        }
        double mean = 0.0, var = 0.0;
        for (int n : blocks) mean += n;
        mean /= blocks.size();
        for (int n : blocks) var += (n - mean) * (n - mean);
        return var / blocks.size();
    };
    CHECK(spread(grove) > 2.0 * spread(even));
}

TEST_CASE("vegetation: surface names", "[vegetation]") {
    CHECK(surface_from_name("grass") == kGrass);
    CHECK(surface_from_name("rock") == kRock);
    CHECK(surface_from_name("lava") == 0u);
    CHECK(std::string(surface_name(kSnow)) == "snow");
}
