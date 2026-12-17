// Terrain water on the GPU (README "Terrain water"): a small shallow-water grid built by hand (a
// round lake and a river running out of it, dry ground around them) drawn by the real renderer
// headless. Where the lake is, the image must change (and hold no black or NaN pixels); where the
// ground is dry, and outside the grid, it must stay as it was without the water; a grid with no
// water draws nothing. Skipped without a GPU device.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "assets/GeneratedModel.h"
#include "assets/Image.h"
#include "platform/Input.h"
#include "rendering/Renderer.h"

using namespace engine;

namespace {

constexpr std::uint32_t kWidth = 320, kHeight = 180;
constexpr std::uint32_t kCells = 96;     // 1 m cells
constexpr float kOrigin = -48.0f;         // grid corner (x and z)
constexpr float kLakeRadius = 18.0f;
constexpr float kFloorY = -4.0f;

std::shared_ptr<ModelData> make_box(glm::vec3 center, glm::vec3 half, glm::vec4 color) {
    auto m = std::make_shared<ModelData>();
    ModelMaterial mat;
    mat.base_color_factor = color;
    mat.metallic_factor = 0.0f;
    mat.roughness_factor = 0.9f;
    m->materials.push_back(mat);
    const glm::vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < 3; ++a) {
        for (float sign : {-1.0f, 1.0f}) {
            const glm::vec3 n = axes[a] * sign;
            const glm::vec3 u = axes[(a + 1) % 3], v = axes[(a + 2) % 3] * sign;
            const auto base = static_cast<std::uint32_t>(m->vertices.size());
            for (const glm::vec2 s : {glm::vec2(-1, -1), glm::vec2(1, -1), glm::vec2(1, 1), glm::vec2(-1, 1)}) {
                MeshVertex mv{};
                mv.position = center + n * half + (u * s.x + v * s.y) * half;
                mv.normal = n;
                mv.tangent = glm::vec4(u, 1.0f);
                mv.uv = s * 0.5f + 0.5f;
                m->vertices.push_back(mv);
            }
            for (std::uint32_t i : {0u, 2u, 1u, 0u, 3u, 2u}) m->indices.push_back(base + i);
        }
    }
    ModelPrimitive p;
    p.index_count = static_cast<std::uint32_t>(m->indices.size());
    m->primitives.push_back(p);
    m->meshes.push_back(ModelMesh{"Box", 0, glm::mat4(1.0f)});
    std::string error;
    REQUIRE(finish_generated_model(*m, false, nullptr, error));
    return m;
}

// What the ground at world (x, z) is: 0 outside the grid, 1 lake (well inside), 2 river, 3 dry
// (well away from any water), 4 near a shore (not checked).
int classify(float x, float z) {
    if (x < kOrigin || z < kOrigin || x >= -kOrigin || z >= -kOrigin) return 0;
    const float r = std::sqrt(x * x + z * z);
    const bool river = x > 0.0f && std::abs(z) < 3.0f;
    if (r < kLakeRadius - 4.0f) return 1;
    if (river && r > kLakeRadius + 2.0f && x < -kOrigin - 4.0f) return 2;
    const bool near_river = x > -4.0f && std::abs(z) < 9.0f;
    if (r > kLakeRadius + 6.0f && !near_river) return 3;
    return 4;
}

struct Harness {
    Renderer renderer;
    Input input;
    RenderWorld world;
    std::vector<float> depth, bed, wetness;
    std::vector<glm::vec2> velocity;
    bool ok = false;
    glm::vec3 eye{0.0f, 42.0f, 46.0f};
    glm::vec3 at{0.0f, 0.0f, 0.0f};

    Harness() {
        RendererDesc desc;
        desc.shader_dir = ENGINE_SHADER_DIR;
        desc.offscreen_width = kWidth;
        desc.offscreen_height = kHeight;
        desc.offscreen_scale = 1.0f;
        desc.allow_screenshots = true;
        desc.show_debug_overlay = false;
        ok = renderer.init_headless(desc);
        world.has_camera = true;
        world.camera.world = glm::inverse(glm::lookAt(eye, at, glm::vec3(0, 1, 0)));
        RenderLight sun;
        sun.type = RenderLightType::Directional;
        sun.direction = glm::normalize(glm::vec3(-0.3f, -1.0f, -0.6f));
        sun.intensity = 30000.0f;
        world.lights.push_back(sun);
        RenderMeshInstance floor;
        floor.model = 0;
        floor.entity = 1;
        world.meshes.push_back(floor);
    }
    ~Harness() { renderer.shutdown(); }

    // The grid: a round lake of level 0 (a bowl down to 3 m), a river 6 m wide running out of it
    // along +x (0.4 m deep, 1.5 m/s), dry ground 1 m up elsewhere. `filled` false: no water.
    void build(bool filled) {
        const std::size_t n = std::size_t{kCells} * kCells;
        depth.assign(n, 0.0f);
        bed.assign(n, 1.0f);
        wetness.assign(n, 0.0f);
        velocity.assign(n, glm::vec2(0.0f));
        for (std::uint32_t j = 0; j < kCells; ++j) {
            for (std::uint32_t i = 0; i < kCells; ++i) {
                const float x = kOrigin + (static_cast<float>(i) + 0.5f) * 1.0f;
                const float z = kOrigin + (static_cast<float>(j) + 0.5f) * 1.0f;
                const std::size_t c = std::size_t{j} * kCells + i;
                const float r = std::sqrt(x * x + z * z);
                if (r < kLakeRadius) {
                    bed[c] = -3.0f * (1.0f - (r / kLakeRadius) * (r / kLakeRadius));
                    bed[c] = std::min(bed[c], -0.05f);
                } else if (x > 0.0f && std::abs(z) < 3.0f) {
                    bed[c] = -0.4f;
                    velocity[c] = glm::vec2(1.5f, 0.0f);
                }
                if (filled && bed[c] < 0.0f) {
                    depth[c] = -bed[c];
                    wetness[c] = 1.0f;
                }
            }
        }
        RenderWater& w = world.water;
        w.enabled = true;
        w.origin = glm::vec2(kOrigin);
        w.cell_size = 1.0f;
        w.cells_x = w.cells_z = kCells;
        w.min_depth = 0.002f;
        w.depth = depth;
        w.bed = bed;
        w.velocity = velocity;
        w.wetness = wetness;
        w.revision += 1;
        w.generation = filled ? 1 : 2;
        w.desc.look.clarity = 6.0f;
    }

    void frames(int count) {
        for (int i = 0; i < count; ++i) {
            world.water.time += 1.0 / 60.0;
            world.water.revision += 1;
            renderer.render(world, input, 1.0f / 60.0f, 16.6f);
        }
    }

    ImageRgba8 shot(const std::filesystem::path& path) {
        renderer.request_screenshot(path);
        frames(1);
        REQUIRE(renderer.screenshot_saved());
        std::ifstream in(path, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        ImageRgba8 img;
        std::string error;
        REQUIRE(decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), img, error));
        return img;
    }

    // Where the view ray of pixel (x, y) crosses the plane y = 0 (false: above the horizon).
    bool ground(std::uint32_t px, std::uint32_t py, glm::vec2& xz) const {
        const glm::mat4 view = glm::lookAt(eye, at, glm::vec3(0, 1, 0));
        const glm::mat4 proj = glm::perspective(world.camera.fov_y_radians, static_cast<float>(kWidth) / kHeight, 0.05f, 1000.0f);
        const glm::mat4 inv = glm::inverse(proj * view);
        const float nx = (static_cast<float>(px) + 0.5f) / kWidth * 2.0f - 1.0f;
        const float ny = 1.0f - (static_cast<float>(py) + 0.5f) / kHeight * 2.0f;
        glm::vec4 far = inv * glm::vec4(nx, ny, 1.0f, 1.0f);
        const glm::vec3 dir = glm::normalize(glm::vec3(far) / far.w - eye);
        if (dir.y >= -1e-3f) return false;
        const float t = -eye.y / dir.y;
        xz = glm::vec2(eye.x + dir.x * t, eye.z + dir.z * t);
        return true;
    }
};

int difference(const ImageRgba8& a, const ImageRgba8& b, std::size_t pixel) {
    int d = 0;
    for (int c = 0; c < 3; ++c) d = std::max(d, std::abs(int{a.mips[0][pixel * 4 + c]} - int{b.mips[0][pixel * 4 + c]}));
    return d;
}

}  // namespace

TEST_CASE("Terrain water draws where the grid is wet and nowhere else", "[rendering][water][gpu]") {
    Harness h;
    if (!h.ok) SKIP("no GPU device");
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "engine_water_test";
    std::filesystem::create_directories(dir);
    RenderSettings& s = h.renderer.settings();
    s.anti_aliasing = AntiAliasing::Off;  // single frames: no history between the images
    s.ssao = false;
    s.bloom = false;
    s.auto_exposure = false;
    SceneRenderAssets assets;
    assets.models.push_back({0, "test:floor", 1, make_box(glm::vec3(0, kFloorY - 0.1f, 0), glm::vec3(200, 0.1f, 200),
                                                          glm::vec4(0.55f, 0.5f, 0.42f, 1))});
    REQUIRE(h.renderer.load_scene_assets(assets));

    h.world.water.enabled = false;
    h.frames(6);
    const ImageRgba8 without = h.shot(dir / "without_water.png");

    h.build(true);
    h.frames(6);
    const ImageRgba8 with = h.shot(dir / "with_water.png");
    const WaterRenderer::Stats& st = h.renderer.water_stats();
    CHECK(st.visible_nodes > 0);
    CHECK(st.texture_width == kCells);

    REQUIRE(with.mips[0].size() == without.mips[0].size());
    std::size_t lake = 0, lake_changed = 0, lake_black = 0, dry = 0, dry_changed = 0, outside = 0, outside_changed = 0;
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            glm::vec2 xz;
            const std::size_t p = std::size_t{y} * kWidth + x;
            const int kind = h.ground(x, y, xz) ? classify(xz.x, xz.y) : 0;
            const int d = difference(with, without, p);
            const std::uint8_t* c = &with.mips[0][p * 4];
            switch (kind) {
                case 1:
                    ++lake;
                    lake_changed += d > 6 ? 1 : 0;
                    lake_black += c[0] == 0 && c[1] == 0 && c[2] == 0 ? 1 : 0;
                    break;
                case 3:
                    ++dry;
                    dry_changed += d > 6 ? 1 : 0;
                    break;
                case 0:
                    ++outside;
                    outside_changed += d > 6 ? 1 : 0;
                    break;
                default: break;
            }
        }
    }
    INFO("lake " << lake_changed << "/" << lake << " changed, " << lake_black << " black; dry " << dry_changed << "/"
                 << dry << " changed; outside " << outside_changed << "/" << outside << " changed");
    REQUIRE(lake > 1000);
    REQUIRE(dry > 1000);
    CHECK(lake_changed > lake * 9 / 10);    // the water is drawn over the lake
    CHECK(lake_black == 0);                 // and lit (no NaN / black pixels)
    CHECK(dry_changed < dry / 50 + 10);     // nothing on dry ground
    CHECK(outside_changed < outside / 50 + 10);

    SECTION("a grid without water draws nothing") {
        h.build(false);
        h.frames(6);
        const ImageRgba8 empty = h.shot(dir / "empty_grid.png");
        std::size_t changed = 0;
        for (std::size_t p = 0; p < std::size_t{kWidth} * kHeight; ++p) changed += difference(empty, without, p) > 6 ? 1 : 0;
        CHECK(h.renderer.water_stats().visible_nodes == 0);
        CHECK(changed < 20);
    }
}

namespace {

// A flat basin 2 m deep over the whole grid with a uniform current along +x (m/s), seen from
// above. A strong wake source pushes through the water at (-4, 0) for 0.75 s (so it makes foam),
// then goes away; returns the image 1 s later. `wake` false: the same run without the source.
ImageRgba8 wake_run(float current, bool wake, const std::filesystem::path& path, glm::vec2& camera_xz) {
    Harness h;
    if (!h.ok) return {};
    h.eye = glm::vec3(0.0f, 22.0f, 14.0f);
    h.at = glm::vec3(0.0f, 0.0f, -2.0f);
    h.world.camera.world = glm::inverse(glm::lookAt(h.eye, h.at, glm::vec3(0, 1, 0)));
    camera_xz = glm::vec2(h.eye.x, h.eye.z);
    RenderSettings& s = h.renderer.settings();
    s.anti_aliasing = AntiAliasing::Off;
    s.ssao = false;
    s.bloom = false;
    s.auto_exposure = false;
    SceneRenderAssets assets;
    assets.models.push_back({0, "test:floor", 1, make_box(glm::vec3(0, kFloorY - 0.1f, 0), glm::vec3(200, 0.1f, 200),
                                                          glm::vec4(0.55f, 0.5f, 0.42f, 1))});
    REQUIRE(h.renderer.load_scene_assets(assets));
    const std::size_t n = std::size_t{kCells} * kCells;
    h.depth.assign(n, 2.0f);
    h.bed.assign(n, -2.0f);
    h.wetness.assign(n, 1.0f);
    h.velocity.assign(n, glm::vec2(current, 0.0f));
    RenderWater& w = h.world.water;
    w.enabled = true;
    w.origin = glm::vec2(kOrigin);
    w.cell_size = 1.0f;
    w.cells_x = w.cells_z = kCells;
    w.min_depth = 0.002f;
    w.depth = h.depth;
    w.bed = h.bed;
    w.velocity = h.velocity;
    w.wetness = h.wetness;
    w.generation = 1;
    w.desc.look.clarity = 6.0f;
    w.desc.look.flow_foam = 0.0f;  // only the wake's foam
    // Moving through the water at 3 m/s along -z (relative velocity: the current does not
    // change it), held in place.
    static const RenderOceanWake source{glm::vec3(-4.0f, 0.0f, 0.0f), 1.5f, glm::vec3(0.0f, 0.0f, -3.0f), 4.0f};
    if (wake) w.wakes = std::span(&source, 1);
    h.frames(45);
    w.wakes = {};
    h.frames(60);
    return h.shot(path);
}

}  // namespace

TEST_CASE("Terrain water: the current carries wake foam", "[rendering][water][gpu]") {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "engine_water_test";
    std::filesystem::create_directories(dir);
    // The world xz centroid of the pixels the foam brightens (against the same run without the
    // wake); false: none.
    auto centroid = [&](float current, glm::vec2& out, std::size_t& count) {
        glm::vec2 cam;
        const ImageRgba8 with = wake_run(current, true, dir / ("wake_" + std::to_string(int(current)) + ".png"), cam);
        if (with.mips.empty()) return false;
        const ImageRgba8 without = wake_run(current, false, dir / ("nowake_" + std::to_string(int(current)) + ".png"), cam);
        Harness probe;  // the same camera, for the pixel -> ground mapping
        probe.eye = glm::vec3(0.0f, 22.0f, 14.0f);
        probe.at = glm::vec3(0.0f, 0.0f, -2.0f);
        glm::dvec2 sum(0.0);
        count = 0;
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                const std::size_t p = std::size_t{y} * kWidth + x;
                int lift = 0;
                for (int c = 0; c < 3; ++c) lift += int{with.mips[0][p * 4 + c]} - int{without.mips[0][p * 4 + c]};
                glm::vec2 xz;
                if (lift < 3 * 20 || !probe.ground(x, y, xz)) continue;
                sum += glm::dvec2(xz);
                ++count;
            }
        }
        if (count == 0) return false;
        out = glm::vec2(sum / static_cast<double>(count));
        return true;
    };
    glm::vec2 still, river;
    std::size_t still_n = 0, river_n = 0;
    {
        Harness gpu;
        if (!gpu.ok) SKIP("no GPU device");
    }
    REQUIRE(centroid(0.0f, still, still_n));
    REQUIRE(centroid(2.0f, river, river_n));
    INFO("still water: foam at (" << still.x << ", " << still.y << ") over " << still_n << " px; current 2 m/s: ("
                                  << river.x << ", " << river.y << ") over " << river_n << " px");
    // Still water: the foam stays near where it was made (the lane aft of the source, +z).
    CHECK(std::abs(still.x - -4.0f) < 1.5f);
    CHECK(still.y > -1.0f);
    CHECK(still.y < 4.0f);
    // A 2 m/s current carries it about 2.7 m downstream in the ~1.4 s (on average) since it was
    // made, and not sideways.
    CHECK(river_n > 40);
    CHECK(river.x - still.x > 1.5f);
    CHECK(river.x - still.x < 4.0f);
    CHECK(std::abs(river.y - still.y) < 1.5f);
}
