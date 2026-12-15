// Virtual geometry on the GPU (README "Virtual geometry"): a dense sphere drawn by the real renderer
// headless, as clusters picked per frame on the GPU and from its LOD levels, must give the same
// image (no holes between clusters of different levels, the same shading), fewer triangles than
// its full detail when far, and occluded clusters must not be drawn. Skipped without a GPU device.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "assets/ClusterLod.h"
#include "assets/GeneratedModel.h"
#include "assets/GltfLoader.h"
#include "assets/Image.h"
#include "platform/Input.h"
#include "rendering/RenderQuality.h"
#include "rendering/Renderer.h"

using namespace engine;

namespace {

// A welded icosphere of radius 1 with gentle relief: 20 * 4^levels triangles.
void icosphere(std::uint32_t levels, std::vector<MeshVertex>& vertices, std::vector<std::uint32_t>& indices) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<glm::vec3> p = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                                {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (glm::vec3& v : p) v = glm::normalize(v);
    std::vector<std::uint32_t> tri = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2,
                                      10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5,
                                      2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
    for (std::uint32_t l = 0; l < levels; ++l) {
        std::unordered_map<std::uint64_t, std::uint32_t> mid;
        auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint64_t key = a < b ? (std::uint64_t{a} << 32 | b) : (std::uint64_t{b} << 32 | a);
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            p.push_back(glm::normalize(p[a] + p[b]));
            const auto m = static_cast<std::uint32_t>(p.size() - 1);
            mid.emplace(key, m);
            return m;
        };
        std::vector<std::uint32_t> out;
        out.reserve(tri.size() * 4);
        for (std::size_t i = 0; i < tri.size(); i += 3) {
            const std::uint32_t a = tri[i], b = tri[i + 1], c = tri[i + 2];
            const std::uint32_t ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
            for (std::uint32_t v : {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca}) out.push_back(v);
        }
        tri = std::move(out);
    }
    vertices.resize(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) {
        const glm::vec3 n = p[i];
        const float h = 1.0f + 0.03f * std::sin(9.0f * n.x) * std::sin(7.0f * n.y + 1.0f) * std::sin(8.0f * n.z);
        MeshVertex& v = vertices[i];
        v.position = n * h;
        v.normal = n;
        const glm::vec3 tangent = std::abs(n.y) < 0.99f ? glm::normalize(glm::cross(glm::vec3(0, 1, 0), n)) : glm::vec3(1, 0, 0);
        v.tangent = glm::vec4(tangent, 1.0f);
        v.uv = glm::vec2(n.x, n.z) * 0.5f + 0.5f;
    }
    indices = std::move(tri);
}

std::shared_ptr<ModelData> make_sphere(bool virtual_geometry) {
    auto m = std::make_shared<ModelData>();
    ModelMaterial mat;
    mat.base_color_factor = glm::vec4(0.8f, 0.3f, 0.2f, 1.0f);
    mat.metallic_factor = 0.0f;
    mat.roughness_factor = 0.6f;
    m->materials.push_back(mat);
    icosphere(6, m->vertices, m->indices);  // 81920 triangles
    ModelPrimitive p;
    p.index_count = static_cast<std::uint32_t>(m->indices.size());
    m->primitives.push_back(p);
    m->meshes.push_back(ModelMesh{"Sphere", 0, glm::mat4(1.0f)});
    std::string error;
    REQUIRE(finish_generated_model(*m, true, nullptr, error));
    if (virtual_geometry) {
        VirtualGeometryOptions o;
        o.mode = VirtualGeometryMode::Auto;
        m->virtual_geometry = build_virtual_geometry(*m, o, nullptr);
        REQUIRE(m->virtual_geometry != nullptr);
    }
    return m;
}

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

enum : RenderModelId { kFloor = 0, kSphere = 1, kWall = 2 };

struct Harness {
    Renderer renderer;
    Input input;
    RenderWorld world;
    bool ok = false;

    Harness() {
        RendererDesc desc;
        desc.shader_dir = ENGINE_SHADER_DIR;
        desc.offscreen_width = 480;
        desc.offscreen_height = 270;
        desc.offscreen_scale = 1.0f;
        desc.allow_screenshots = true;
        desc.show_debug_overlay = false;
        ok = renderer.init_headless(desc);
        world.has_camera = true;
        RenderLight sun;
        sun.type = RenderLightType::Directional;
        sun.direction = glm::normalize(glm::vec3(-0.4f, -1.0f, -0.5f));
        sun.intensity = 30000.0f;
        world.lights.push_back(sun);
    }
    ~Harness() { renderer.shutdown(); }

    void look(glm::vec3 eye, glm::vec3 at) { world.camera.world = glm::inverse(glm::lookAt(eye, at, glm::vec3(0, 1, 0))); }

    // Spheres in a row along x (1 m radius, 3 m apart), the floor, and optionally a wall.
    void place(std::uint32_t spheres, bool wall) {
        world.meshes.clear();
        RenderMeshInstance floor;
        floor.model = kFloor;
        floor.entity = 1;
        world.meshes.push_back(floor);
        for (std::uint32_t i = 0; i < spheres; ++i) {
            RenderMeshInstance s;
            s.model = kSphere;
            s.world = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f * static_cast<float>(i), 1.0f, 0.0f));
            s.previous_world = s.world;
            s.entity = 10 + i;
            world.meshes.push_back(s);
        }
        if (wall) {
            RenderMeshInstance w;
            w.model = kWall;
            w.entity = 2;
            world.meshes.push_back(w);
        }
    }

    void frames(int n) {
        for (int i = 0; i < n; ++i) renderer.render(world, input, 1.0f / 60.0f, 16.6f);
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
};

SceneRenderAssets scene_assets(const std::shared_ptr<ModelData>& sphere, bool wall) {
    SceneRenderAssets a;
    a.models.push_back({kFloor, "test:floor", 1, make_box(glm::vec3(0, -0.1f, 0), glm::vec3(30, 0.1f, 30), glm::vec4(0.4f, 0.4f, 0.38f, 1))});
    a.models.push_back({kSphere, "test:dense-sphere", 1, sphere});
    // In front of the spheres (between them and the camera of the occlusion check).
    if (wall) a.models.push_back({kWall, "test:wall", 1, make_box(glm::vec3(4.5f, 2.0f, 3.0f), glm::vec3(8.0f, 2.0f, 0.2f), glm::vec4(0.2f, 0.3f, 0.6f, 1))});
    return a;
}

}  // namespace

TEST_CASE("Virtual geometry draws dense meshes as GPU-selected clusters", "[rendering][vgeo][gpu]") {
    Harness h;
    if (!h.ok) SKIP("no GPU device");
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "engine_vgeo_test";
    std::filesystem::create_directories(dir);
    RenderSettings& s = h.renderer.settings();
    s.anti_aliasing = AntiAliasing::Off;  // no history: both images are single frames of the same view
    s.ssao = false;
    s.bloom = false;
    REQUIRE(h.renderer.load_scene_assets(scene_assets(make_sphere(true), true)));

    SECTION("same image as the LOD levels, no holes") {
        h.place(1, false);
        h.look(glm::vec3(0.5f, 1.6f, 3.2f), glm::vec3(0, 1.0f, 0));  // close: most of the view
        s.virtual_geometry = true;
        h.frames(8);
        const ImageRgba8 a = h.shot(dir / "virtual.png");
        const OverlayInfo info = h.renderer.overlay_info();
        CHECK(info.vgeo);
        CHECK(info.vgeo_objects == 1);
        CHECK(info.vgeo_clusters > 0);
        s.virtual_geometry = false;
        h.frames(8);
        const ImageRgba8 b = h.shot(dir / "classic.png");
        CHECK_FALSE(h.renderer.overlay_info().vgeo);
        REQUIRE(a.mips[0].size() == b.mips[0].size());
        double sum = 0.0;
        std::size_t large = 0;
        const std::size_t pixels = a.mips[0].size() / 4;
        for (std::size_t i = 0; i < pixels; ++i) {
            int d = 0;
            for (int c = 0; c < 3; ++c) d = std::max(d, std::abs(int{a.mips[0][i * 4 + c]} - int{b.mips[0][i * 4 + c]}));
            sum += d;
            if (d > 48) ++large;  // a hole shows the floor or the sky through the sphere
        }
        INFO("mean difference " << sum / static_cast<double>(pixels) << ", large " << large << " of " << pixels);
        CHECK(sum / static_cast<double>(pixels) < 2.0);
        CHECK(large < pixels / 500);
    }

    SECTION("visibility buffer: the same image with and without the software rasterizer") {
        // Four spheres. At 480x270 the 1 px cut keeps clusters of some 50 px on screen, so the
        // threshold goes up to 128 px so most clusters take the software path, the harshest case.
        h.place(4, false);
        h.look(glm::vec3(4.5f, 1.8f, 4.0f), glm::vec3(4.5f, 1.0f, 0.0f));
        s.virtual_geometry = true;
        s.vgeo_visibility_buffer = true;
        s.vgeo_software_raster = true;
        s.vgeo_software_pixels = 128.0f;
        h.frames(8);
        const ImageRgba8 software = h.shot(dir / "software.png");
        const OverlayInfo with = h.renderer.overlay_info();
        INFO("clusters " << with.vgeo_clusters << ", software " << with.vgeo_soft_clusters);
        CHECK(with.vgeo_visibility);
        CHECK(with.vgeo_soft_clusters > 0);
        s.vgeo_software_raster = false;
        h.frames(8);
        const ImageRgba8 hardware = h.shot(dir / "hardware.png");
        CHECK(h.renderer.overlay_info().vgeo_soft_clusters == 0);
        s.vgeo_visibility_buffer = false;  // the forward-drawn clusters (Phase A)
        h.frames(8);
        const ImageRgba8 forward = h.shot(dir / "forward.png");
        CHECK_FALSE(h.renderer.overlay_info().vgeo_visibility);
        s.vgeo_visibility_buffer = true;
        s.vgeo_software_raster = true;
        auto compare = [](const ImageRgba8& a, const ImageRgba8& b, const char* what) {
            REQUIRE(a.mips[0].size() == b.mips[0].size());
            double sum = 0.0;
            std::size_t large = 0;
            const std::size_t pixels = a.mips[0].size() / 4;
            for (std::size_t i = 0; i < pixels; ++i) {
                int d = 0;
                for (int c = 0; c < 3; ++c) d = std::max(d, std::abs(int{a.mips[0][i * 4 + c]} - int{b.mips[0][i * 4 + c]}));
                sum += d;
                if (d > 48) ++large;
            }
            INFO(what << ": mean difference " << sum / static_cast<double>(pixels) << ", large " << large << " of " << pixels);
            CHECK(sum / static_cast<double>(pixels) < 1.0);
            CHECK(large < pixels / 1000);
        };
        compare(software, hardware, "software vs hardware raster");
        compare(hardware, forward, "visibility buffer vs forward draws");
    }

    SECTION("changing the render quality at run time recreates the shadow map") {
        h.place(4, false);
        h.look(glm::vec3(4.5f, 1.8f, 4.0f), glm::vec3(4.5f, 1.0f, 0.0f));
        auto mean_difference = [](const ImageRgba8& a, const ImageRgba8& b) {
            REQUIRE(a.mips[0].size() == b.mips[0].size());
            double sum = 0.0;
            for (std::size_t i = 0; i < a.mips[0].size(); ++i) sum += std::abs(int{a.mips[0][i]} - int{b.mips[0][i]});
            return sum / static_cast<double>(a.mips[0].size());
        };
        apply_render_quality(s, RenderQuality::Medium);
        h.frames(30);
        const ImageRgba8 before = h.shot(dir / "quality_before.png");
        CHECK(h.renderer.overlay_info().shadow_resolution == 4096);
        apply_render_quality(s, RenderQuality::Low);
        h.frames(30);
        const ImageRgba8 low = h.shot(dir / "quality_low.png");
        CHECK(h.renderer.overlay_info().shadow_resolution == 1024);
        apply_render_quality(s, RenderQuality::Medium);
        h.frames(30);
        const ImageRgba8 after = h.shot(dir / "quality_after.png");
        CHECK(h.renderer.overlay_info().shadow_resolution == 4096);
        const double there = mean_difference(before, low), back = mean_difference(before, after);
        INFO("medium vs low " << there << ", medium before vs after " << back);
        CHECK(there < 6.0);  // the same scene, lit and shadowed
        CHECK(back < 0.5);   // and back to the same image
    }

    SECTION("far spheres draw coarser clusters") {
        s.virtual_geometry = true;
        h.place(1, false);
        h.look(glm::vec3(0.5f, 1.6f, 3.2f), glm::vec3(0, 1.0f, 0));
        h.frames(8);
        const std::uint32_t near_triangles = h.renderer.overlay_info().vgeo_triangles;
        h.look(glm::vec3(0.5f, 1.6f, 60.0f), glm::vec3(0, 1.0f, 0));
        h.frames(8);
        const std::uint32_t far_triangles = h.renderer.overlay_info().vgeo_triangles;
        INFO("near " << near_triangles << ", far " << far_triangles);
        CHECK(near_triangles > 4 * far_triangles);
        CHECK(near_triangles < 81920);  // the back half is never finer than needed either
        CHECK(far_triangles > 0);
    }

    SECTION("clusters hidden behind a wall are not drawn") {
        s.virtual_geometry = true;
        s.occlusion_culling = true;
        h.look(glm::vec3(4.5f, 1.2f, 9.0f), glm::vec3(4.5f, 1.2f, 0.0f));
        h.place(4, false);
        h.frames(10);
        const std::uint32_t open = h.renderer.overlay_info().vgeo_clusters;
        h.place(4, true);
        h.frames(10);
        const std::uint32_t hidden = h.renderer.overlay_info().vgeo_clusters;
        INFO("visible clusters without the wall " << open << ", behind it " << hidden);
        CHECK(open > 0);
        CHECK(hidden * 10 < open);
    }
}
