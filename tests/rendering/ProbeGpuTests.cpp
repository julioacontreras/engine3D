// Light probes (Phase 10a) on the GPU: the real ray tracing, blend and material shaders on tiny
// scenes (no window). Checks the units against what the lit passes expect (a probe under an
// open sky of radiance L stores L toward the sky) and that probes see bounced light. Skipped
// when no GPU device can be created or it has no ray tracing.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "assets/GltfLoader.h"
#include "rendering/Environment.h"
#include "rendering/LightmapBake.h"
#include "rendering/ProbeGrid.h"
#include "rendering/ProbeLighting.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

using namespace engine;

namespace {

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u, exponent = (h >> 10) & 0x1Fu, mantissa = h & 0x3FFu;
    float v = 0.0f;
    if (exponent == 0) {
        v = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31) {
        v = mantissa == 0 ? INFINITY : NAN;
    } else {
        v = std::ldexp(static_cast<float>(mantissa + 1024), static_cast<int>(exponent) - 25);
    }
    return sign != 0 ? -v : v;
}

// A quad (two triangles) facing `normal`, centred at `c`, spanned by `u` and `v` (half extents).
void add_quad(std::vector<MeshVertex>& vertices, std::vector<std::uint32_t>& indices, glm::vec3 c, glm::vec3 u,
              glm::vec3 v) {
    const glm::vec3 n = glm::normalize(glm::cross(u, v));
    const auto base = static_cast<std::uint32_t>(vertices.size());
    for (const glm::vec2 s : {glm::vec2(-1, -1), glm::vec2(1, -1), glm::vec2(1, 1), glm::vec2(-1, 1)}) {
        MeshVertex m{};
        m.position = c + u * s.x + v * s.y;
        m.normal = n;
        m.tangent = glm::vec4(glm::normalize(u), 1.0f);
        m.uv = s * 0.5f + 0.5f;
        vertices.push_back(m);
    }
    for (std::uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) indices.push_back(base + i);
}

struct TestScene {
    std::vector<MeshVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<RayTracedScene::Geometry> geometries;
    std::vector<RayTracedScene::Material> materials;
};

struct ProbeResult {
    probes::GridLayout grid;
    probes::AtlasLayout atlas;
    std::vector<std::uint16_t> texels;  // RGBA16F, `pitch` bytes per row
    std::size_t pitch = 0;

    glm::vec4 texel(std::uint32_t x, std::uint32_t y) const {
        const std::uint16_t* p = texels.data() + (std::size_t{y} * pitch) / 2 + std::size_t{x} * 4;
        return {half_to_float(p[0]), half_to_float(p[1]), half_to_float(p[2]), half_to_float(p[3])};
    }
    // The irradiance texel of `probe` whose direction is closest to `d`.
    glm::vec3 irradiance(std::uint32_t probe, glm::vec3 d) const {
        float best = -2.0f;
        glm::uvec2 at{0u};
        for (std::uint32_t j = 0; j < probes::kIrradianceTexels; ++j) {
            for (std::uint32_t i = 0; i < probes::kIrradianceTexels; ++i) {
                const float c = glm::dot(probes::oct_texel_direction(i, j, probes::kIrradianceTexels), glm::normalize(d));
                if (c > best) {
                    best = c;
                    at = {i, j};
                }
            }
        }
        const glm::uvec2 t = probes::irradiance_tile(atlas, probe) + 1u + at;
        return glm::vec3(texel(t.x, t.y));
    }
    glm::vec4 data(std::uint32_t probe) const {
        const glm::uvec2 t = probes::data_texel(atlas, probe);
        return texel(t.x, t.y);
    }
};

// Runs `frames` probe updates of the scene under a uniform sky of radiance `sky`, no sun.
// `after` (optional) runs once the frames are done, with the probes, the uniform ring and the sky cube
// (lightmap bake tests).
using AfterProbes = std::function<void(ProbeLighting&, UniformRing&, rhi::TextureHandle)>;
bool run_probes(rhi::Device& device, const TestScene& scene, const RenderLightProbes& setup, float sky, int frames,
                ProbeResult& out, const AfterProbes& after = {}, const std::function<glm::vec3(int)>& camera = {}) {
    PipelineRegistry pipelines;
    IblShared ibl;
    REQUIRE(ibl.create(device));
    ProbeLighting probes;
    REQUIRE(probes.init(device, pipelines, ibl, rhi::Format::RGBA16Float, rhi::Format::D32Float));

    rhi::BufferDesc bd;
    bd.size = scene.vertices.size() * sizeof(MeshVertex);
    bd.usage = rhi::BufferUsage::Vertex | rhi::BufferUsage::CopySrc | rhi::BufferUsage::AccelerationStructureInput;
    const rhi::BufferHandle vb = device.create_buffer(bd, scene.vertices.data());
    bd.size = scene.indices.size() * 4;
    bd.usage = rhi::BufferUsage::Index | rhi::BufferUsage::CopySrc | rhi::BufferUsage::AccelerationStructureInput;
    const rhi::BufferHandle ib = device.create_buffer(bd, scene.indices.data());
    REQUIRE(vb.valid());
    REQUIRE(ib.valid());
    const rhi::AccelerationStructureHandle blas = RayTracedScene::create_model_blas(
        device, vb, static_cast<std::uint32_t>(scene.vertices.size()), ib, scene.geometries, "Test model");
    REQUIRE(blas.valid());
    {
        rhi::CommandList& cmd = device.begin_immediate();
        cmd.build_bottom_level(blas);
        REQUIRE(device.submit_immediate());
    }

    // A uniform sky: every face of a 4x4 cube (3 mips) at `sky`.
    rhi::TextureDesc td;
    td.width = td.height = 4;
    td.mip_levels = 3;
    td.array_layers = 6;
    td.type = rhi::TextureType::TextureCube;
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Sampled;
    const rhi::TextureHandle cube = device.create_texture(td);
    REQUIRE(cube.valid());
    {
        // half of `sky` (exact for the values used here: 1 and 0.5 and 0)
        const std::uint16_t h = sky == 1.0f ? 0x3C00 : sky == 0.5f ? 0x3800 : 0;
        std::vector<std::uint16_t> texels(4 * 4 * 4, h);
        for (std::size_t i = 3; i < texels.size(); i += 4) texels[i] = 0x3C00;
        rhi::BufferDesc sd;
        sd.size = 256 * 6 * 3;
        sd.usage = rhi::BufferUsage::CopySrc;
        sd.memory = rhi::MemoryType::Upload;
        const rhi::BufferHandle staging = device.create_buffer(sd);
        auto* mapped = static_cast<std::uint8_t*>(device.mapped_data(staging));
        rhi::CommandList& cmd = device.begin_immediate();
        cmd.barrier(cube, rhi::ResourceState::Undefined, rhi::ResourceState::CopyDst);
        std::size_t offset = 0;
        for (std::uint32_t layer = 0; layer < 6; ++layer) {
            for (std::uint32_t mip = 0; mip < 3; ++mip) {
                const std::uint32_t size = 4u >> mip;
                std::memcpy(mapped + offset, texels.data(), std::size_t{size} * size * 8);
                cmd.copy_buffer_to_texture(staging, offset, std::size_t{size} * 8, cube, mip, layer, 0, size);
                offset += 256;
            }
        }
        cmd.barrier(cube, rhi::ResourceState::CopyDst, rhi::ResourceState::ShaderRead);
        REQUIRE(device.submit_immediate());
        device.destroy(staging);
    }

    RayTracedScene::ModelView view;
    view.vertex_buffer = vb;
    view.index_buffer = ib;
    view.vertex_count = static_cast<std::uint32_t>(scene.vertices.size());
    view.index_count = static_cast<std::uint32_t>(scene.indices.size());
    view.blas = blas;
    view.geometries = scene.geometries;
    view.materials = scene.materials;
    probes.commit(setup, std::span(&view, 1));

    UniformRing uniforms;
    REQUIRE(uniforms.init(device, 256 * 1024));
    const std::array<RayTracedScene::Instance, 1> instances = {RayTracedScene::Instance{0, glm::mat4(1.0f)}};
    for (int f = 0; f < frames; ++f) {
        uniforms.begin_frame(0);
        gpu::FrameData frame{};
        frame.sun_direction = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
        ProbeLighting::FrameInputs in;
        in.frame_index = 0;
        in.frame_number = static_cast<std::uint64_t>(f);
        in.uniforms = &uniforms;
        in.frame = uniforms.push(frame);
        in.sky_cube = cube;
        in.sky_mips = 3;
        in.sky_scale = 1.0f;
        in.sun_direction = glm::vec3(0.0f, -1.0f, 0.0f);
        in.instances = instances;
        if (camera) {
            in.has_camera = true;
            in.camera = camera(f);
        }
        probes.prepare(in);
        rhi::CommandList& cmd = device.begin_immediate();
        probes.record(cmd, rhi::kNoTiming, rhi::kNoTiming, rhi::kNoTiming);
        REQUIRE(device.submit_immediate());
    }

    if (after) after(probes, uniforms, cube);

    // Read the atlas back.
    rhi::BufferHandle readback;
    if (setup.volume) {
    out.grid = probes::make_grid(setup.center - setup.desc.size * 0.5f, setup.center + setup.desc.size * 0.5f,
                                 setup.desc.spacing, setup.desc.max_probes);
    out.atlas = probes::make_atlas(out.grid.count());
    out.pitch = (std::size_t{out.atlas.width} * 8 + 255) / 256 * 256;
    rhi::BufferDesc rd;
    rd.size = out.pitch * out.atlas.height;
    rd.usage = rhi::BufferUsage::CopyDst;
    rd.memory = rhi::MemoryType::Readback;
    readback = device.create_buffer(rd);
    {
        rhi::CommandList& cmd = device.begin_immediate();
        cmd.barrier(probes.atlas(), rhi::ResourceState::ShaderRead, rhi::ResourceState::CopySrc);
        cmd.copy_texture_to_buffer(probes.atlas(), readback, 0, out.pitch);
        REQUIRE(device.submit_immediate());
    }
    out.texels.resize(rd.size / 2);
    std::memcpy(out.texels.data(), device.mapped_data(readback), rd.size);

    }
    device.wait_idle();
    if (readback.valid()) device.destroy(readback);
    uniforms.shutdown(device);
    probes.shutdown();
    ibl.destroy(device);
    pipelines.destroy_all(device);
    device.destroy(cube);
    device.destroy(blas);
    device.destroy(vb);
    device.destroy(ib);
    return true;
}

std::unique_ptr<rhi::Device> make_device() {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    return rhi::create_device(dd);
}

RayTracedScene::Material grey_material(rhi::Device& device, rhi::TextureHandle white, rhi::TextureHandle white_linear,
                                       glm::vec3 emissive = glm::vec3(0.0f)) {
    (void)device;
    RayTracedScene::Material m;
    m.base_color = white;
    m.emissive = white;
    m.metallic_roughness = white_linear;
    m.base_color_factor = glm::vec4(0.5f, 0.5f, 0.5f, 1.0f);
    m.emissive_factor = emissive;
    m.metallic = 0.0f;
    return m;
}

}  // namespace

TEST_CASE("light probes: a probe above an open floor sees the sky's radiance above and the floor's below",
          "[probes][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    if (!device->supports_ray_tracing()) SKIP("no ray tracing on this GPU");
    const std::array<std::uint8_t, 4> white_px = {255, 255, 255, 255};
    rhi::TextureDesc td;
    td.format = rhi::Format::RGBA8Srgb;
    const rhi::TextureMipData mip{white_px.data(), 0};
    const rhi::TextureHandle white = device->create_texture(td, std::span(&mip, 1));
    td.format = rhi::Format::RGBA8Unorm;
    const rhi::TextureHandle white_linear = device->create_texture(td, std::span(&mip, 1));

    TestScene scene;
    add_quad(scene.vertices, scene.indices, glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, 50.0f), glm::vec3(50.0f, 0.0f, 0.0f));
    scene.geometries.push_back({0, 6, 0, false, false});
    scene.materials.push_back(grey_material(*device, white, white_linear));

    RenderLightProbes setup;
    setup.volume = true;
    setup.center = glm::vec3(0.0f, 2.5f, 0.0f);
    setup.desc.size = glm::vec3(4.0f);
    setup.desc.spacing = glm::vec3(2.0f);
    setup.desc.relocate = false;
    setup.desc.classify = false;
    setup.desc.hysteresis = 0.9f;
    ProbeResult r;
    REQUIRE(run_probes(*device, scene, setup, 1.0f, 40, r));
    REQUIRE(r.grid.count() == 27);
    // Bottom middle probe, 0.5 m above the floor.
    const std::uint32_t probe = probes::probe_index(r.grid, {1u, 0u, 1u});
    CHECK(r.data(probe).w == 1.0f);  // updated, active
    const glm::vec3 up = r.irradiance(probe, glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::vec3 down = r.irradiance(probe, glm::vec3(0.0f, -1.0f, 0.0f));
    // Under a sky of radiance 1 the cosine-weighted mean radiance toward the sky is 1 (E / pi, the
    // same units as the sky's irradiance cube). Toward the floor: albedo 0.5 x the floor's own
    // irradiance (the sky: 1), so 0.5; the texel's lobe also sees a little of the sky past the
    // horizon and the next bounce, never less.
    CHECK(std::abs(up.g - 1.0f) < 0.1f);
    CHECK(down.g > 0.45f);
    CHECK(down.g < 0.7f);
    CHECK(std::abs(up.r - up.b) < 0.02f);  // grey stays grey
    device->destroy(white);
    device->destroy(white_linear);
}

TEST_CASE("light probes: a probe in a closed box lit by a glowing ceiling sees bounced light", "[probes][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    if (!device->supports_ray_tracing()) SKIP("no ray tracing on this GPU");
    const std::array<std::uint8_t, 4> white_px = {255, 255, 255, 255};
    rhi::TextureDesc td;
    td.format = rhi::Format::RGBA8Srgb;
    const rhi::TextureMipData mip{white_px.data(), 0};
    const rhi::TextureHandle white = device->create_texture(td, std::span(&mip, 1));
    td.format = rhi::Format::RGBA8Unorm;
    const rhi::TextureHandle white_linear = device->create_texture(td, std::span(&mip, 1));

    // A 6 m box, faces pointing inward; the ceiling glows (radiance 1), the rest is grey.
    TestScene scene;
    const float h = 3.0f;
    add_quad(scene.vertices, scene.indices, glm::vec3(0, -h, 0), glm::vec3(0, 0, h), glm::vec3(h, 0, 0));   // floor, up
    add_quad(scene.vertices, scene.indices, glm::vec3(-h, 0, 0), glm::vec3(0, h, 0), glm::vec3(0, 0, h));   // +x
    add_quad(scene.vertices, scene.indices, glm::vec3(h, 0, 0), glm::vec3(0, 0, h), glm::vec3(0, h, 0));    // -x
    add_quad(scene.vertices, scene.indices, glm::vec3(0, 0, -h), glm::vec3(h, 0, 0), glm::vec3(0, h, 0));   // +z
    add_quad(scene.vertices, scene.indices, glm::vec3(0, 0, h), glm::vec3(0, h, 0), glm::vec3(h, 0, 0));    // -z
    scene.geometries.push_back({0, 30, 0, false, false});
    add_quad(scene.vertices, scene.indices, glm::vec3(0, h, 0), glm::vec3(h, 0, 0), glm::vec3(0, 0, h));    // ceiling, down
    scene.geometries.push_back({30, 6, 1, false, false});
    scene.materials.push_back(grey_material(*device, white, white_linear));
    scene.materials.push_back(grey_material(*device, white, white_linear, glm::vec3(1.0f)));

    RenderLightProbes setup;
    setup.volume = true;
    setup.center = glm::vec3(0.0f);
    setup.desc.size = glm::vec3(5.6f);  // 0.2 m inside the walls: the probes light them
    setup.desc.spacing = glm::vec3(1.4f);
    setup.desc.relocate = false;
    setup.desc.classify = false;
    setup.desc.hysteresis = 0.8f;
    ProbeResult r;
    REQUIRE(run_probes(*device, scene, setup, 0.0f, 60, r));
    REQUIRE(r.grid.counts == glm::uvec3(5u));
    const std::uint32_t probe = probes::probe_index(r.grid, {2u, 2u, 2u});  // the box's centre
    const glm::vec3 up = r.irradiance(probe, glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::vec3 down = r.irradiance(probe, glm::vec3(0.0f, -1.0f, 0.0f));
    const glm::vec3 side = r.irradiance(probe, glm::vec3(1.0f, 0.0f, 0.0f));
    INFO("up " << up.g << ", side " << side.g << ", down " << down.g);
    // No sky and no sun: everything but the ceiling is lit by bounced light. From the centre the
    // ceiling covers about 55% of the upward cosine lobe (the rest: walls); the floor sees the
    // ceiling with a form factor of about 0.24 plus the walls, so with every bounce (albedo 0.5)
    // its radiance converges near 0.2.
    CHECK(up.g > 0.5f);
    CHECK(down.g > 0.08f);
    CHECK(down.g < up.g);
    CHECK(side.g > down.g);
    CHECK(std::isfinite(down.r + down.g + down.b));
    device->destroy(white);
    device->destroy(white_linear);
}

TEST_CASE("light probes: a volume that follows the camera keeps each probe's light with its place", "[probes][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    if (!device->supports_ray_tracing()) SKIP("no ray tracing on this GPU");
    const std::array<std::uint8_t, 4> white_px = {255, 255, 255, 255};
    rhi::TextureDesc td;
    td.format = rhi::Format::RGBA8Srgb;
    const rhi::TextureMipData mip{white_px.data(), 0};
    const rhi::TextureHandle white = device->create_texture(td, std::span(&mip, 1));
    td.format = rhi::Format::RGBA8Unorm;
    const rhi::TextureHandle white_linear = device->create_texture(td, std::span(&mip, 1));

    // A floor at y = 0, dark for x < 0 and glowing (radiance 1) for x > 0; no sky, no sun.
    TestScene scene;
    add_quad(scene.vertices, scene.indices, glm::vec3(-20, 0, 0), glm::vec3(0, 0, 10), glm::vec3(20, 0, 0));
    scene.geometries.push_back({0, 6, 0, false, false});
    add_quad(scene.vertices, scene.indices, glm::vec3(20, 0, 0), glm::vec3(0, 0, 10), glm::vec3(20, 0, 0));
    scene.geometries.push_back({6, 6, 1, false, false});
    scene.materials.push_back(grey_material(*device, white, white_linear));
    scene.materials.push_back(grey_material(*device, white, white_linear, glm::vec3(1.0f)));

    // 9 x 3 x 5 probes 1 m apart that follow the camera from x = -20 to x = 2 at 0.5 m a frame
    // (every probe enters through the moving edge), with a slow round robin (16 probes a frame) so
    // the layers that enter must be updated ahead of it.
    RenderLightProbes setup;
    setup.volume = true;
    setup.center = glm::vec3(0.0f, 1.5f, 0.0f);
    setup.desc.size = glm::vec3(8.0f, 2.0f, 4.0f);
    setup.desc.spacing = glm::vec3(1.0f);
    setup.desc.follow = "camera";
    setup.desc.probes_per_frame = 16;
    setup.desc.relocate = false;
    setup.desc.classify = false;
    const auto camera = [](int f) {
        const float x = std::min(-20.0f + 0.5f * static_cast<float>(std::max(f - 20, 0)), 2.0f);
        return glm::vec3(x, 1.5f, 0.0f);
    };
    probes::GridLayout grid;
    glm::uvec3 scroll{0u};
    std::uint32_t entering = 0;
    ProbeResult r;
    // 20 frames at the start, 44 moving, then 12 at the end (barely more than one round-robin sweep).
    REQUIRE(run_probes(
        *device, scene, setup, 0.0f, 76, r,
        [&](ProbeLighting& p, UniformRing&, rhi::TextureHandle) {
            grid = p.volume_grid(0);
            scroll = p.volume_scroll(0);
            entering = p.statistics().entering;
        },
        camera));
    (void)entering;
    REQUIRE(grid.counts == glm::uvec3(9u, 3u, 5u));
    // Centred on the camera: x from -2 to 6, y from 1 to 3 (the lattice of the 1 m spacing).
    CHECK(grid.origin.x == -2.0f);
    CHECK(grid.origin.y == 1.0f);
    CHECK(scroll == probes::scroll_of(glm::ivec3(glm::round(grid.origin / grid.spacing)), grid.counts));
    for (std::uint32_t z = 0; z < grid.counts.z; ++z) {
        for (std::uint32_t y = 0; y < grid.counts.y; ++y) {
            for (std::uint32_t x = 0; x < grid.counts.x; ++x) {
                const glm::uvec3 s = probes::storage_coord(scroll, grid.counts, {x, y, z});
                const std::uint32_t slot = s.x + grid.counts.x * (s.y + grid.counts.y * s.z);
                const glm::vec3 p = grid.origin + glm::vec3(x, y, z) * grid.spacing;
                INFO("probe at " << p.x << ", " << p.y << ", " << p.z);
                CHECK(r.data(slot).w == 1.0f);  // updated (active)
                const float down = r.irradiance(slot, glm::vec3(0.0f, -1.0f, 0.0f)).g;
                // Over the glowing half the floor fills most of the lower hemisphere; 2 m or more over
                // the dark half it covers a small part of it (the cosine-weighted share of the half
                // plane: 0.05 to 0.22 at these heights).
                if (p.x >= 2.0f) CHECK(down > 0.6f);
                if (p.x <= -2.0f) CHECK(down < 0.35f);
            }
        }
    }
    device->destroy(white);
    device->destroy(white_linear);
}

namespace {

// Bakes single lightmap texels (position, normal) in the probes' scene; returns E / pi per texel.
std::vector<lightmap::Accumulated> bake_texels(rhi::Device& device, ProbeLighting& probes, UniformRing& uniforms,
                                               rhi::TextureHandle cube, std::span<const lightmap::Texel> texels,
                                               std::uint32_t samples, std::uint32_t bounces) {
    rhi::BufferDesc bd;
    bd.size = texels.size_bytes();
    bd.usage = rhi::BufferUsage::Storage;
    const rhi::BufferHandle tb = device.create_buffer(bd, texels.data());
    bd.size = texels.size() * sizeof(lightmap::Accumulated);
    bd.memory = rhi::MemoryType::Readback;
    const rhi::BufferHandle sb = device.create_buffer(bd);
    REQUIRE(tb.valid());
    REQUIRE(sb.valid());
    std::memset(device.mapped_data(sb), 0, bd.size);
    for (std::uint32_t first = 0; first < samples; first += 64) {
        uniforms.begin_frame(0);
        gpu::FrameData frame{};
        frame.sun_direction = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
        const UniformRing::Allocation fa = uniforms.push(frame);
        ProbeLighting::BakeBatch b;
        b.texels = tb;
        b.sums = sb;
        b.texel_count = static_cast<std::uint32_t>(texels.size());
        b.first_sample = first;
        b.samples = 64;
        b.bounces = bounces;
        b.probe_tail = false;
        b.sky_cube = cube;
        rhi::CommandList& cmd = device.begin_immediate();
        REQUIRE(probes.record_bake(cmd, uniforms, fa, b));
        REQUIRE(device.submit_immediate());
    }
    std::vector<lightmap::Accumulated> out(texels.size());
    std::memcpy(out.data(), device.mapped_data(sb), bd.size);
    device.destroy(tb);
    device.destroy(sb);
    return out;
}

lightmap::Texel texel_at(glm::vec3 p, glm::vec3 n) {
    lightmap::Texel t;
    t.position = glm::vec4(p, 1.0f);
    t.normal = glm::vec4(n, 0.05f);
    t.geometric = glm::vec4(n, 0.0f);
    return t;
}

}  // namespace

TEST_CASE("lightmap bake: known answers on an open floor and in a box under a glowing ceiling", "[lightmap][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    if (!device->supports_ray_tracing()) SKIP("no ray tracing on this GPU");
    const std::array<std::uint8_t, 4> white_px = {255, 255, 255, 255};
    rhi::TextureDesc td;
    td.format = rhi::Format::RGBA8Srgb;
    const rhi::TextureMipData mip{white_px.data(), 0};
    const rhi::TextureHandle white = device->create_texture(td, std::span(&mip, 1));
    td.format = rhi::Format::RGBA8Unorm;
    const rhi::TextureHandle white_linear = device->create_texture(td, std::span(&mip, 1));
    RenderLightProbes setup;  // reflection probe only: the ray tracing scene without a volume
    setup.reflection_probes.push_back({});

    SECTION("open floor under a sky of radiance 1") {
        TestScene scene;
        add_quad(scene.vertices, scene.indices, glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, 50.0f), glm::vec3(50.0f, 0.0f, 0.0f));
        scene.geometries.push_back({0, 6, 0, false, false});
        scene.materials.push_back(grey_material(*device, white, white_linear));
        ProbeResult r;
        REQUIRE(run_probes(*device, scene, setup, 1.0f, 2, r, [&](ProbeLighting& p, UniformRing& u, rhi::TextureHandle cube) {
            const std::array<lightmap::Texel, 2> texels = {texel_at(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)),
                                                           // under the floor, facing it: inside geometry
                                                           texel_at(glm::vec3(0.0f, -0.5f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f))};
            const auto sums = bake_texels(*device, p, u, cube, texels, 512, 3);
            const glm::vec3 e = glm::vec3(sums[0].radiance) / sums[0].radiance.w;
            INFO("floor " << e.g);
            CHECK(sums[0].radiance.w == 512.0f);
            CHECK(std::abs(e.g - 1.0f) < 0.02f);  // E / pi of a uniform sky over a hemisphere
            CHECK(sums[0].moments.y == 0.0f);
            CHECK(sums[1].moments.y > 0.5f * sums[1].radiance.w);  // every path hits the floor's back
            // Directionality: the sky is above, the dominant direction points up.
            const glm::vec3 d = glm::vec3(sums[0].direction) / sums[0].direction.w;
            CHECK(d.y > 0.5f);
        }));
    }
    SECTION("closed box, glowing ceiling of radiance 1, no sky") {
        TestScene scene;
        const float h = 3.0f;
        add_quad(scene.vertices, scene.indices, glm::vec3(0, -h, 0), glm::vec3(0, 0, h), glm::vec3(h, 0, 0));
        add_quad(scene.vertices, scene.indices, glm::vec3(-h, 0, 0), glm::vec3(0, h, 0), glm::vec3(0, 0, h));
        add_quad(scene.vertices, scene.indices, glm::vec3(h, 0, 0), glm::vec3(0, 0, h), glm::vec3(0, h, 0));
        add_quad(scene.vertices, scene.indices, glm::vec3(0, 0, -h), glm::vec3(h, 0, 0), glm::vec3(0, h, 0));
        add_quad(scene.vertices, scene.indices, glm::vec3(0, 0, h), glm::vec3(0, h, 0), glm::vec3(h, 0, 0));
        scene.geometries.push_back({0, 30, 0, false, false});
        add_quad(scene.vertices, scene.indices, glm::vec3(0, h, 0), glm::vec3(h, 0, 0), glm::vec3(0, 0, h));
        scene.geometries.push_back({30, 6, 1, false, false});
        scene.materials.push_back(grey_material(*device, white, white_linear));
        scene.materials.push_back(grey_material(*device, white, white_linear, glm::vec3(1.0f)));
        ProbeResult r;
        REQUIRE(run_probes(*device, scene, setup, 0.0f, 2, r, [&](ProbeLighting& p, UniformRing& u, rhi::TextureHandle cube) {
            const std::array<lightmap::Texel, 1> texels = {texel_at(glm::vec3(0.0f, -h, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f))};
            // One bounce: E / pi at the floor's centre = the ceiling's form factor (a 6 m square 6 m
            // above the point: 4 x (1 / 2pi) x 2 x 0.4472 atan(0.4472) = 0.2394).
            const auto one = bake_texels(*device, p, u, cube, texels, 8192, 1);
            const float e1 = one[0].radiance.g / one[0].radiance.w;
            // More bounces add the walls' light (albedo 0.5).
            const auto three = bake_texels(*device, p, u, cube, texels, 8192, 3);
            const float e3 = three[0].radiance.g / three[0].radiance.w;
            INFO("one bounce " << e1 << ", three " << e3);
            CHECK(std::abs(e1 - 0.2394f) < 0.015f);
            CHECK(e3 > e1 + 0.03f);
            CHECK(e3 < 0.6f);
        }));
    }
    device->destroy(white);
    device->destroy(white_linear);
}
