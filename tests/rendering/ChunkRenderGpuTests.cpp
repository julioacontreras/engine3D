// Fracture chunks on the GPU (Phase 11; README "Destruction"): a generated model with one mesh
// per chunk, drawn by the real renderer headless (no window): the chunks share the source model's
// textures (also after the source is released), cast shadows and go through the instanced,
// GPU-culled draw path. Skipped when no GPU device can be created.
//
// Benchmark: ENGINE_CHUNK_BENCH=<frames> renders 2560x1440 and logs CPU and GPU frame times
// for the floor alone, 256 instances of one chunk (fully instanced) and 256 different chunks
// (one batch per chunk part), every chunk moving every frame. ENGINE_CHUNK_BENCH_CPU=1 renders at
// 320x180 instead, where render() time is CPU-bound (recording cost, not waiting for the GPU).

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "assets/GeneratedModel.h"
#include "assets/GltfLoader.h"
#include "assets/Image.h"
#include "core/Log.h"
#include "platform/Input.h"
#include "rendering/Renderer.h"

using namespace engine;

namespace {

void add_box(std::vector<MeshVertex>& vertices, std::vector<std::uint32_t>& side, std::vector<std::uint32_t>& cut,
             glm::vec3 center, glm::vec3 half) {
    const glm::vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < 3; ++a) {
        for (float sign : {-1.0f, 1.0f}) {
            const glm::vec3 n = axes[a] * sign;
            const glm::vec3 u = axes[(a + 1) % 3], v = axes[(a + 2) % 3] * sign;
            const auto base = static_cast<std::uint32_t>(vertices.size());
            for (const glm::vec2 s : {glm::vec2(-1, -1), glm::vec2(1, -1), glm::vec2(1, 1), glm::vec2(-1, 1)}) {
                MeshVertex m{};
                m.position = center + n * half + (u * s.x + v * s.y) * half;
                m.normal = n;
                m.tangent = glm::vec4(u, 1.0f);
                m.uv = (s * 0.5f + 0.5f) * 2.0f;
                vertices.push_back(m);
            }
            std::vector<std::uint32_t>& out = a == 1 ? cut : side;  // top and bottom: interior
            for (std::uint32_t i : {0u, 2u, 1u, 0u, 3u, 2u}) out.push_back(base + i);
        }
    }
}

// The source: a wall (one box) with a green-and-white checker base colour texture.
std::shared_ptr<ModelData> make_source() {
    auto m = std::make_shared<ModelData>();
    TextureData t;
    t.format = rhi::Format::RGBA8Srgb;
    t.width = t.height = 16;
    t.mips.emplace_back(16 * 16 * 4);
    for (std::uint32_t y = 0; y < 16; ++y) {
        for (std::uint32_t x = 0; x < 16; ++x) {
            const bool green = ((x / 4) + (y / 4)) % 2 == 0;
            std::uint8_t* p = &t.mips[0][(y * 16 + x) * 4];
            p[0] = green ? 30 : 235;
            p[1] = green ? 170 : 235;
            p[2] = green ? 30 : 235;
            p[3] = 255;
        }
    }
    m->textures.push_back(t);
    ModelMaterial mat;
    mat.name = "Wall";
    mat.base_color = 0u;
    mat.metallic_factor = 0.0f;
    mat.roughness_factor = 0.8f;
    m->materials.push_back(mat);
    std::vector<std::uint32_t> side, cut;
    add_box(m->vertices, side, cut, glm::vec3(0, 1.5f, 0), glm::vec3(2.0f, 1.5f, 0.25f));
    side.insert(side.end(), cut.begin(), cut.end());
    m->indices = side;
    ModelPrimitive p;
    p.index_count = static_cast<std::uint32_t>(side.size());
    m->primitives.push_back(p);
    m->meshes.push_back(ModelMesh{"Wall", 0, glm::mat4(1.0f)});
    std::string error;
    REQUIRE(finish_generated_model(*m, false, nullptr, error));
    return m;
}

constexpr std::uint32_t kChunks = 256;

// 256 chunks of the wall (16 x 16 bricks), outside faces with the wall material, top and bottom
// with the interior material; shares the source's textures.
std::shared_ptr<ModelData> make_chunks(const ModelData& source, const std::filesystem::path& source_path) {
    std::vector<GeneratedMesh> chunks;
    for (std::uint32_t i = 0; i < kChunks; ++i) {
        const glm::vec3 c(-1.875f + 0.25f * static_cast<float>(i % 16), 0.09375f + 0.1875f * static_cast<float>(i / 16),
                          0.0f);
        GeneratedMesh g;
        g.pivot = c;
        std::vector<std::uint32_t> side, cut;
        add_box(g.vertices, side, cut, c, glm::vec3(0.12f, 0.09f, 0.24f));
        g.parts = {GeneratedMeshPart{0, side}, GeneratedMeshPart{kInteriorMaterial, cut}};
        chunks.push_back(std::move(g));
    }
    auto out = std::make_shared<ModelData>();
    std::string error;
    REQUIRE(build_fracture_model(source, ModelHandle{0}, "", std::move(chunks), *out, error));
    // What AssetManager::add_generated_model fills in.
    out->texture_model_path = source_path;
    out->texture_model_version = 1;
    REQUIRE(finish_generated_model(*out, true, nullptr, error));
    return out;
}

std::shared_ptr<ModelData> make_floor() {
    auto m = std::make_shared<ModelData>();
    ModelMaterial mat;
    mat.base_color_factor = glm::vec4(0.45f, 0.42f, 0.4f, 1.0f);
    mat.metallic_factor = 0.0f;
    mat.roughness_factor = 0.9f;
    m->materials.push_back(mat);
    std::vector<std::uint32_t> side, cut;
    add_box(m->vertices, side, cut, glm::vec3(0, -0.1f, 0), glm::vec3(20.0f, 0.1f, 20.0f));
    side.insert(side.end(), cut.begin(), cut.end());
    m->indices = side;
    ModelPrimitive p;
    p.index_count = static_cast<std::uint32_t>(side.size());
    m->primitives.push_back(p);
    m->meshes.push_back(ModelMesh{"Floor", 0, glm::mat4(1.0f)});
    std::string error;
    REQUIRE(finish_generated_model(*m, false, nullptr, error));
    return m;
}

enum : RenderModelId { kFloorId = 0, kSourceId = 1, kChunksId = 2 };
const std::filesystem::path kSourcePath = "test:fracture-source";

// Pieces thrown out of the wall: ballistic, bouncing on the floor, tumbling.
glm::mat4 chunk_world(std::uint32_t i, float t) {
    const glm::vec3 start(-1.875f + 0.25f * static_cast<float>(i % 16), 0.09375f + 0.1875f * static_cast<float>(i / 16),
                          0.0f);
    const float h = static_cast<float>((i * 2654435761u) % 1000u) / 1000.0f;
    const glm::vec3 v(start.x * 0.8f + (h - 0.5f), 1.0f + 2.0f * h, 2.0f + 2.5f * h);
    glm::vec3 p = start + v * t + glm::vec3(0, -4.9f, 0) * t * t;
    p.y = std::abs(p.y - 0.1f) * 0.6f + 0.1f;  // crude bounces
    p = glm::mix(start, p, std::min(t * 4.0f, 1.0f));
    glm::mat4 w = glm::translate(glm::mat4(1.0f), p);
    return glm::rotate(w, t * (2.0f + 6.0f * h), glm::normalize(glm::vec3(h, 1.0f - h, 0.5f)));
}

struct Harness {
    Renderer renderer;
    Input input;
    RenderWorld world;
    bool ok = false;

    explicit Harness(std::uint32_t width, std::uint32_t height) {
        RendererDesc desc;
        desc.shader_dir = ENGINE_SHADER_DIR;
        desc.offscreen_width = width;
        desc.offscreen_height = height;
        desc.offscreen_scale = 1.0f;
        desc.allow_screenshots = true;
        desc.show_debug_overlay = std::getenv("ENGINE_CHUNK_OVERLAY") != nullptr;  // the Destruction line
        ok = renderer.init_headless(desc);
        world.has_camera = true;
        world.camera.world = glm::inverse(glm::lookAt(glm::vec3(0.5f, 3.0f, 9.0f), glm::vec3(0, 1.0f, 0), glm::vec3(0, 1, 0)));
        RenderLight sun;
        sun.type = RenderLightType::Directional;
        sun.direction = glm::normalize(glm::vec3(-0.4f, -1.0f, -0.5f));
        sun.intensity = 30000.0f;
        world.lights.push_back(sun);
    }
    ~Harness() { renderer.shutdown(); }

    // mode 0: floor only; 1: 256 instances of chunk 0; 2: the 256 different chunks; 3: the intact wall.
    void build(int mode, float t) {
        std::vector<glm::mat4> previous(world.meshes.size());
        for (std::size_t i = 0; i < world.meshes.size(); ++i) previous[i] = world.meshes[i].world;
        world.meshes.clear();
        RenderMeshInstance floor;
        floor.model = kFloorId;
        floor.static_geometry = true;
        floor.entity = 1;
        world.meshes.push_back(floor);
        if (mode == 3) {
            RenderMeshInstance wall;
            wall.model = kSourceId;
            wall.static_geometry = true;
            wall.entity = 2;
            world.meshes.push_back(wall);
        }
        if (mode == 1 || mode == 2) {
            for (std::uint32_t i = 0; i < kChunks; ++i) {
                RenderMeshInstance c;
                c.model = kChunksId;
                c.mesh_index = mode == 2 ? static_cast<std::int32_t>(i) : 0;
                c.world = chunk_world(i, t);
                c.entity = 100 + i;
                world.meshes.push_back(c);
            }
        }
        for (std::size_t i = 0; i < world.meshes.size(); ++i) {
            world.meshes[i].previous_world = i < previous.size() ? previous[i] : world.meshes[i].world;
        }
    }
};

struct Timing {
    double cpu_avg = 0, cpu_p99 = 0, gpu_avg = 0, gpu_worst = 0;
};

Timing run_frames(Harness& h, int mode, int frames, int first_frame = 0) {
    std::vector<double> cpu;
    cpu.reserve(static_cast<std::size_t>(frames));
    (void)h.renderer.take_gpu_summary();
    for (int f = 0; f < frames; ++f) {
        h.build(mode, std::fmod(static_cast<float>(first_frame + f) / 60.0f, 3.0f));
        const auto a = std::chrono::steady_clock::now();
        h.renderer.render(h.world, h.input, 1.0f / 60.0f, 16.6f);
        (void)a;
        cpu.push_back(h.renderer.last_cpu_record_ms());
    }
    const GpuTimeSummary g = h.renderer.take_gpu_summary();
    std::sort(cpu.begin(), cpu.end());
    Timing t;
    for (double c : cpu) t.cpu_avg += c / static_cast<double>(cpu.size());
    t.cpu_p99 = cpu[std::min(cpu.size() - 1, cpu.size() * 99 / 100)];
    t.gpu_avg = g.average_ms;
    t.gpu_worst = g.worst_ms;
    return t;
}

// Pixels whose colour is clearly the checker's green (only the shared texture produces it).
std::size_t green_pixels(const std::filesystem::path& png) {
    std::ifstream in(png, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ImageRgba8 img;
    std::string error;
    if (!decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), img, error)) return 0;
    std::size_t n = 0;
    const std::vector<std::uint8_t>& p = img.mips[0];
    for (std::size_t i = 0; i + 3 < p.size(); i += 4) {
        if (p[i + 1] > 30 && p[i + 1] * 10 > p[i] * 13 && p[i + 1] * 10 > p[i + 2] * 13) ++n;
    }
    return n;
}

SceneRenderAssets assets(const std::shared_ptr<ModelData>& floor, const std::shared_ptr<ModelData>& source,
                         const std::shared_ptr<ModelData>& chunks, bool with_source) {
    SceneRenderAssets a;
    a.models.push_back({kFloorId, "test:floor", 1, floor});
    if (with_source) a.models.push_back({kSourceId, kSourcePath, 1, source});
    a.models.push_back({kChunksId, "generated:test-wall", 7, chunks});
    return a;
}

}  // namespace

TEST_CASE("Fracture chunks render with the source's shared textures", "[rendering][fracture][gpu]") {
    const char* bench = std::getenv("ENGINE_CHUNK_BENCH");
    const int bench_frames = bench != nullptr ? std::max(60, std::atoi(bench)) : 0;
    // ENGINE_CHUNK_BENCH_CPU=1: 320x180, so the GPU is not the limit and render() time is the
    // CPU's recording cost.
    const bool cpu_bench = std::getenv("ENGINE_CHUNK_BENCH_CPU") != nullptr;
    const std::uint32_t width = bench_frames > 0 ? (cpu_bench ? 320 : 2560) : 640;
    Harness h(width, width * 9 / 16);
    if (!h.ok) SKIP("no GPU device");
    const auto floor = make_floor();
    const auto source = make_source();
    const auto chunks = make_chunks(*source, kSourcePath);
    REQUIRE(chunks->meshes.size() == kChunks);
    REQUIRE(chunks->textures.empty());

    REQUIRE(h.renderer.load_scene_assets(assets(floor, source, chunks, true)));
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "engine_chunk_test";
    std::filesystem::create_directories(dir);

    // Ray tracing scene (probes, lightmap bake): built every frame from this frame's static
    // instances. The intact wall is in it; once it is hidden (fractured) only the floor is, and
    // the chunks (dynamic, one mesh each) never are.
    run_frames(h, 3, 3);
    const std::size_t traced_intact = h.renderer.traced_instance_count();
    run_frames(h, 2, 3);
    const std::size_t traced_broken = h.renderer.traced_instance_count();
    if (traced_intact > 0) {  // the GPU has ray tracing
        CHECK(traced_intact == 2);
        CHECK(traced_broken == 1);
    }

    // Chunks flying apart: the outside faces show the source's checker (shared texture).
    run_frames(h, 2, 40);
    h.renderer.request_screenshot(dir / "chunks.png");
    run_frames(h, 2, 1, 40);
    REQUIRE(h.renderer.screenshot_saved());
    const std::size_t green_shared = green_pixels(dir / "chunks.png");
    const bool overlay = std::getenv("ENGINE_CHUNK_OVERLAY") != nullptr;  // covers most of the small image
    CHECK((overlay || green_shared > 500));

    // The source model released (a scene without the intact wall): the chunks keep its textures.
    REQUIRE(h.renderer.load_scene_assets(assets(floor, nullptr, nullptr, false)));
    run_frames(h, 2, 40);
    h.renderer.request_screenshot(dir / "chunks_without_source.png");
    run_frames(h, 2, 1, 40);
    REQUIRE(h.renderer.screenshot_saved());
    CHECK((overlay || green_pixels(dir / "chunks_without_source.png") > 500));

    if (bench_frames > 0) {
        // Pass times and draw counts in the log (take_gpu_summary logs them at debug level).
        const bool logging = log::is_initialized();
        if (!logging) log::init(log::Level::Debug);
        log::set_level(log::Level::Debug);
        REQUIRE(h.renderer.load_scene_assets(assets(floor, source, chunks, true)));
        for (int mode : {0, 3, 1, 2, 0, 3, 1, 2}) {
            run_frames(h, mode, 60);  // settle
            const Timing t = run_frames(h, mode, bench_frames);
            const char* names[] = {"floor only", "256 x one chunk (instanced)", "256 different chunks",
                                   "intact wall"};
            std::printf("chunk bench %-30s CPU render() without waits avg %.3f ms p99 %.3f ms | GPU avg %.3f ms worst %.3f ms\n",
                        names[mode], t.cpu_avg, t.cpu_p99, t.gpu_avg, t.gpu_worst);
        }
        run_frames(h, 2, 40);
        h.renderer.request_screenshot(dir / "chunks_1440p.png");
        run_frames(h, 2, 1, 40);
        std::printf("chunk bench screenshots in %s\n", dir.string().c_str());
        if (!logging) log::shutdown();
    }
}

// Run-time fracture (README "Models added while a scene runs"): a generated model added after the
// scene's first frames through a models-only request uploads on the background queue while the
// scene keeps rendering, is resident (has_model) within a few frames, is drawn at once, and is
// released again mid-scene; nothing grows in the frame loop.
TEST_CASE("A generated model added and released while the scene runs", "[rendering][fracture][gpu]") {
    Harness h(640, 360);
    if (!h.ok) SKIP("no GPU device");
    const auto floor = make_floor();
    const auto source = make_source();
    const auto chunks = make_chunks(*source, kSourcePath);
    SceneRenderAssets initial = assets(floor, source, nullptr, true);
    initial.models.pop_back();  // no generated model yet
    REQUIRE(h.renderer.load_scene_assets(initial));
    REQUIRE_FALSE(h.renderer.has_model(kChunksId, 7));
    run_frames(h, 3, 10);  // the intact wall
    const std::uint32_t growths = h.renderer.frame_loop_growths();

    // The pieces' model arrives mid-scene: a models-only request; one update per frame, as the
    // application does, the wall still drawn meanwhile.
    SceneRenderAssets added = assets(floor, source, chunks, true);
    added.models_only = true;
    // Frames paced at 60 Hz, as in a window (unpaced, the test's small frames take ~2 ms each).
    const auto start = std::chrono::steady_clock::now();
    h.renderer.begin_scene_upload(added);
    int frames = 0;
    while (!h.renderer.update_scene_upload() && frames < 120) {
        run_frames(h, 3, 1, frames);
        ++frames;
        std::this_thread::sleep_until(start + std::chrono::microseconds(16'667) * frames);
    }
    const double upload_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("mid-scene generated model (256 chunks, %zu triangles): resident after %d frames, %.1f ms\n",
                chunks->indices.size() / 3, frames, upload_ms);
    REQUIRE(frames < 120);
    CHECK(frames <= 3);  // the runtime swaps the intact entity within 1-3 frames
    CHECK_FALSE(h.renderer.has_model(kChunksId, 7));
    h.renderer.commit_scene_upload();
    REQUIRE(h.renderer.has_model(kChunksId, 7));
    CHECK(h.renderer.has_model(kSourceId, 1));
    CHECK_FALSE(h.renderer.has_model(kChunksId, 6));  // another version is not resident

    // Drawn from the first frame: the pieces show the source's checker.
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "engine_chunk_test";
    std::filesystem::create_directories(dir);
    run_frames(h, 2, 40);
    h.renderer.request_screenshot(dir / "chunks_added_mid_scene.png");
    run_frames(h, 2, 1, 40);
    REQUIRE(h.renderer.screenshot_saved());
    CHECK(green_pixels(dir / "chunks_added_mid_scene.png") > 500);
    CHECK(h.renderer.frame_loop_growths() == growths);

    // The pieces back in the pool: the model is released mid-scene (frames in flight keep its
    // buffers alive) and the scene keeps rendering.
    SceneRenderAssets released = assets(floor, source, nullptr, true);
    released.models.pop_back();  // the generated model is no longer listed
    released.models_only = true;
    h.renderer.begin_scene_upload(released);
    frames = 0;
    while (!h.renderer.update_scene_upload() && frames < 120) {
        run_frames(h, 3, 1, frames);
        ++frames;
    }
    h.renderer.commit_scene_upload();
    CHECK_FALSE(h.renderer.has_model(kChunksId, 7));
    CHECK(h.renderer.has_model(kSourceId, 1));
    run_frames(h, 3, 10);
    // Added again (a second fracture of the same kind): back in the slot the first one left.
    added.models[2].version = 8;
    h.renderer.begin_scene_upload(added);
    frames = 0;
    while (!h.renderer.update_scene_upload() && frames < 120) {
        run_frames(h, 3, 1, frames);
        ++frames;
    }
    h.renderer.commit_scene_upload();
    CHECK(h.renderer.has_model(kChunksId, 8));
    run_frames(h, 2, 10);
    CHECK(h.renderer.frame_loop_growths() == growths);
}

TEST_CASE("mesh_renderer.mesh parts are in the ray tracing scene", "[rendering][probes][gpu]") {
    // A kit: one model file with two glTF meshes (a wall and a pillar, each its own node), placed
    // part by part like a level kit, next to the floor drawn whole.
    Harness h(320, 180);
    if (!h.ok) SKIP("no GPU device");
    const auto floor = make_floor();
    auto kit = std::make_shared<ModelData>();
    ModelMaterial mat;
    mat.metallic_factor = 0.0f;
    kit->materials.push_back(mat);
    for (std::uint32_t k = 0; k < 2; ++k) {
        std::vector<std::uint32_t> side, cut;
        const auto first = static_cast<std::uint32_t>(kit->indices.size());
        add_box(kit->vertices, side, cut, glm::vec3(3.0f * static_cast<float>(k), 1.0f, 0.0f),
                k == 0 ? glm::vec3(1.5f, 1.0f, 0.2f) : glm::vec3(0.3f, 1.0f, 0.3f));
        side.insert(side.end(), cut.begin(), cut.end());
        kit->indices.insert(kit->indices.end(), side.begin(), side.end());
        ModelPrimitive p;
        p.first_index = first;
        p.index_count = static_cast<std::uint32_t>(side.size());
        p.mesh = k;
        p.node = k;
        kit->primitives.push_back(p);
        kit->meshes.push_back(ModelMesh{k == 0 ? "Wall" : "Pillar", k,
                                        glm::translate(glm::mat4(1.0f), glm::vec3(3.0f * static_cast<float>(k), 0, 0))});
    }
    std::string error;
    REQUIRE(finish_generated_model(*kit, false, nullptr, error));
    SceneRenderAssets a;
    a.models.push_back({kFloorId, "test:floor", 1, floor});
    a.models.push_back({kSourceId, "test:kit", 1, kit});
    REQUIRE(h.renderer.load_scene_assets(a));
    const auto place = [&](bool with_parts, bool dynamic_part) {
        h.world.meshes.clear();
        RenderMeshInstance f;
        f.model = kFloorId;
        f.static_geometry = true;
        f.entity = 1;
        h.world.meshes.push_back(f);
        if (!with_parts) return;
        for (std::uint32_t i = 0; i < 4; ++i) {
            RenderMeshInstance m;
            m.model = kSourceId;
            m.mesh_index = i < 3 ? static_cast<std::int32_t>(i % 2) : -1;
            if (i == 3) m.mesh_name = "Pillar";
            m.world = glm::translate(glm::mat4(1.0f), glm::vec3(-4.0f + 2.5f * static_cast<float>(i), 0, -2));
            m.previous_world = m.world;
            m.static_geometry = !(dynamic_part && i == 2);
            m.entity = 10 + i;
            h.world.meshes.push_back(m);
        }
    };
    place(false, false);
    for (int f = 0; f < 3; ++f) h.renderer.render(h.world, h.input, 1.0f / 60.0f, 16.6f);
    const std::size_t floor_only = h.renderer.traced_instance_count();
    if (floor_only == 0) SKIP("no ray tracing on this GPU");
    CHECK(floor_only == 1);
    place(true, false);
    for (int f = 0; f < 3; ++f) h.renderer.render(h.world, h.input, 1.0f / 60.0f, 16.6f);
    CHECK(h.renderer.traced_instance_count() == 5);  // the floor and the four parts (by index and by name)
    place(true, true);
    for (int f = 0; f < 3; ++f) h.renderer.render(h.world, h.input, 1.0f / 60.0f, 16.6f);
    CHECK(h.renderer.traced_instance_count() == 4);  // a moving part is not traced
}
