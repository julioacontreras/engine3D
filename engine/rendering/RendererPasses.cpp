// The frame as a render graph (README "The frame" and "Render graph"): declaration of the
// passes and their resources, and the pass bodies. Barriers are not recorded here: the
// compiled graph issues them before each pass.

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/Renderer.h"

namespace engine {
namespace {

std::uint32_t groups_for(std::uint32_t size, std::uint32_t group) { return (size + group - 1) / group; }

rhi::TextureDesc texture_2d(std::uint32_t w, std::uint32_t h, rhi::Format format, rhi::TextureUsage usage,
                            std::uint32_t mips = 1) {
    rhi::TextureDesc d;
    d.width = w;
    d.height = h;
    d.mip_levels = mips;
    d.format = format;
    d.usage = usage;
    return d;
}

}  // namespace

Renderer::GraphKey Renderer::graph_key() const {
    GraphKey k;
    k.aa = aa_mode_;
    k.ssao = settings_.ssao;
    k.bloom = settings_.bloom && bloom_level_count_ > 0;
    k.alias = settings_.alias_transients;
    k.lines_depth = settings_.physics_lines_depth_tested;
    k.shadow_resolution = shadow_resolution_;
    k.atmosphere = atmosphere_mode_;
    // A scene with weather keeps the fog volume: the weather may bring fog in at any time.
    k.fog = settings_.fog && (settings_.fog_density > 0.0f || weather_scene_);
    k.clouds = (clouds_scene_ || force_clouds_) && settings_.clouds;  // over the atmosphere or an image sky
    k.cloud_quality = k.clouds ? static_cast<std::uint8_t>(cloud_quality_) : 0u;
    // SSR reflects last frame's resolved image: needs TAA or the upscaler.
    k.terrain = terrain_.active() ||
                std::any_of(more_terrains_.begin(), more_terrains_.end(), [](const TerrainRenderer& t) { return t.active(); });
    k.ocean = ocean_.active();
    k.water = water_.active();
    k.fluid = fluid_.active();
    // Overlay / ENGINE_FLUID_HALF_RES: 0 the scene's choice, 1 full, 2 half resolution.
    k.fluid_half = k.fluid && (settings_.fluid_resolution == 2 ||
                               (settings_.fluid_resolution == 0 && fluid_.half_resolution_requested()));
    k.vegetation = vegetation_.active() && (settings_.vegetation || settings_.grass);
    k.ssr = settings_.ssr && aa_mode_ != AaMode::Off && (!models_.empty() || k.terrain || k.ocean || k.water || k.fluid);
    k.gpu_cull = settings_.gpu_culling && !models_.empty();
    k.occlusion = k.gpu_cull && settings_.occlusion_culling;
    k.vgeo = k.gpu_cull && settings_.virtual_geometry && vgeo_.scene_ready();
    k.vgeo_visibility = k.vgeo && settings_.vgeo_visibility_buffer &&
                        vgeo_.batch_count() <= VirtualGeometry::kMaxResolveBatches;
    k.vgeo_software = k.vgeo_visibility && settings_.vgeo_software_raster;
    k.contact = settings_.contact_shadows && settings_.shadows && (!models_.empty() || k.terrain || k.vegetation);
    k.probes = probes_.usable() && probes_.scene_has_probes();
    k.probe_spheres = k.probes && settings_.show_probes;
    k.probe_gather = k.probes && probes_.volume_requested();
    k.auto_exposure = auto_exposure_on();
    k.particles = particles_.has_effects();
    k.particle_distortion = k.particles && particles_.uses_distortion();
    k.particle_occlusion = k.particles && particles_.uses_occlusion_map();
    return k;
}

bool Renderer::build_frame_graph() {
    ENGINE_PROFILE_FUNCTION();
    using S = rhi::ResourceState;
    using U = rhi::TextureUsage;
    using Id = RenderGraph::ResourceId;
    RenderGraph& g = graph_;
    g.reset(device_.get());
    const GraphKey key = graph_key();

    // ---- Resources -------------------------------------------------------------------------------
    // Sampled: SSAO, TAA and the upscaler read scene depth.
    const Id depth = g.create_texture("Scene depth", texture_2d(render_width_, render_height_, depth_format_,
                                                                U::DepthStencil | U::Sampled));
    const Id hdr = g.create_texture("HDR scene color", texture_2d(render_width_, render_height_, hdr_format_,
                                                                  U::RenderTarget | U::Sampled));
    const Id motion = g.create_texture("Motion vectors", texture_2d(render_width_, render_height_, motion_format_,
                                                                    U::RenderTarget | U::Sampled));
    // The shadow map keeps its contents between frames: far cascades are re-rendered on
    // alternate frames (cascade cache), so it starts and ends each frame in ShaderRead.
    const Id shadow = g.import_texture("Cascaded shadow map", S::ShaderRead, S::ShaderRead);
    // Point and spot light shadows (README "Local light shadows"): layers keep their content
    // between frames (cached views), like the cascades.
    const Id local_shadow = g.import_texture("Local light shadow layers", S::ShaderRead, S::ShaderRead);
    // Hi-Z for occlusion culling (phase 2), from the phase 1 depth.
    Id cull_hiz = RenderGraph::kInvalid;
    std::array<Id, kMaxCullHizLevels> cull_hiz_levels{};
    cull_hiz_level_count_ = 0;
    if (key.occlusion) {
        cull_hiz_level_count_ = hiz_level_count(render_width_, render_height_, kMaxCullHizLevels);
        cull_hiz = g.create_texture("Hi-Z (culling)",
                                    texture_2d(hiz_level_size(render_width_, 0), hiz_level_size(render_height_, 0),
                                               rhi::Format::R32Float, U::Storage | U::Sampled, cull_hiz_level_count_));
        static constexpr std::array<std::string_view, kMaxCullHizLevels> kNames = {
            "Hi-Z (culling) 0", "Hi-Z (culling) 1", "Hi-Z (culling) 2", "Hi-Z (culling) 3",
            "Hi-Z (culling) 4", "Hi-Z (culling) 5", "Hi-Z (culling) 6", "Hi-Z (culling) 7",
            "Hi-Z (culling) 8", "Hi-Z (culling) 9", "Hi-Z (culling) 10", "Hi-Z (culling) 11"};
        for (std::uint32_t m = 0; m < cull_hiz_level_count_; ++m) {
            rhi::TextureViewDesc v;
            v.base_mip = m;
            cull_hiz_levels[m] = g.create_view(kNames[m], cull_hiz, v);
        }
    }
    Id visibility = RenderGraph::kInvalid;
    if (key.vgeo_visibility) {
        // Virtual geometry (README "Virtual geometry", "Visibility buffer"): draw entry and triangle per pixel.
        visibility = g.create_texture("Visibility buffer", texture_2d(render_width_, render_height_, rhi::Format::R32Uint,
                                                                      U::RenderTarget | U::Sampled));
    }
    Id contact = RenderGraph::kInvalid;
    if (key.contact) {
        contact = g.create_texture("Contact shadows", texture_2d(render_width_, render_height_, rhi::Format::R16Float,
                                                                 U::Storage | U::Sampled));
    }
    Id ssao_depth = RenderGraph::kInvalid, ssao_raw = RenderGraph::kInvalid, ssao_blurred = RenderGraph::kInvalid;
    if (key.ssao || key.probe_gather) {
        // The half-resolution linear depth: SSAO's input, and the light probe gather's.
        ssao_depth = g.create_texture("SSAO linear depth", texture_2d(ssao_width_, ssao_height_, rhi::Format::R32Float,
                                                                      U::Storage | U::Sampled));
    }
    if (key.ssao) {
        const rhi::TextureUsage su = U::Storage | U::Sampled;
        ssao_raw = g.create_texture("SSAO raw", texture_2d(ssao_width_, ssao_height_, rhi::Format::R16Float, su));
        ssao_blurred = g.create_texture("SSAO", texture_2d(ssao_width_, ssao_height_, rhi::Format::R16Float, su));
    }
    Id resolved = hdr;
    Id exposure = RenderGraph::kInvalid, upscaled = RenderGraph::kInvalid;
    rg_taa_out_ = rg_taa_prev_ = RenderGraph::kInvalid;
    if (key.aa == AaMode::Taa) {
        // Ping-pong histories, bound per frame: this frame's output (its old contents are not
        // needed) and last frame's (left in ShaderRead).
        rg_taa_out_ = g.import_texture("TAA history (out)", S::Undefined, S::ShaderRead);
        rg_taa_prev_ = g.import_texture("TAA history (previous)", S::ShaderRead, S::ShaderRead);
        resolved = rg_taa_out_;
    } else if (key.aa == AaMode::Upscaler) {
        exposure = g.import_texture("Exposure", S::Undefined, S::ShaderRead);
        // Left in ShaderRead: SSR reads last frame's before the upscaler overwrites it.
        upscaled = g.import_texture("Upscaled HDR color", S::ShaderRead, S::ShaderRead);
        resolved = upscaled;
    }
    std::array<Id, kMaxBloomLevels> bloom{};
    if (key.bloom) {
        const Id chain = g.create_texture("Bloom chain", texture_2d(bloom_width_[0], bloom_height_[0], bloom_format_,
                                                                    U::RenderTarget | U::Sampled, bloom_level_count_));
        static constexpr std::array<std::string_view, kMaxBloomLevels> kNames = {
            "Bloom level 0", "Bloom level 1", "Bloom level 2", "Bloom level 3", "Bloom level 4", "Bloom level 5"};
        for (std::uint32_t i = 0; i < bloom_level_count_; ++i) {
            rhi::TextureViewDesc v;
            v.base_mip = i;
            bloom[i] = g.create_view(kNames[i], chain, v);
        }
    }
    rg_backbuffer_ = g.import_texture("Swapchain image", S::Undefined, S::Undefined);  // the renderer presents it
    Id ssr_normals = RenderGraph::kInvalid, ssr_reflection = RenderGraph::kInvalid, ssr_trace = RenderGraph::kInvalid;
    Id ssr_hiz = RenderGraph::kInvalid;
    std::array<Id, ScreenSpaceReflections::kMaxHizMips> hiz_mips{};
    rg_ssr_out_ = rg_ssr_prev_ = RenderGraph::kInvalid;
    if (key.ssr) {
        ssr_normals = g.create_texture("SSR normals", texture_2d(render_width_, render_height_,
                                                                 ScreenSpaceReflections::kNormalFormat,
                                                                 U::RenderTarget | U::Sampled));
        ssr_reflection = g.create_texture("SSR reflection inputs", texture_2d(render_width_, render_height_,
                                                                              ScreenSpaceReflections::kReflectionFormat,
                                                                              U::RenderTarget | U::Sampled));
        ssr_hiz = g.create_texture("SSR Hi-Z", texture_2d(ssr_.width(), ssr_.height(), rhi::Format::R32Float,
                                                          U::Storage | U::Sampled, ssr_.hiz_mips()));
        static constexpr std::array<std::string_view, ScreenSpaceReflections::kMaxHizMips> kHizNames = {
            "Hi-Z mip 0", "Hi-Z mip 1", "Hi-Z mip 2", "Hi-Z mip 3", "Hi-Z mip 4"};
        for (std::uint32_t m = 0; m < ssr_.hiz_mips(); ++m) {
            rhi::TextureViewDesc v;
            v.base_mip = m;
            hiz_mips[m] = g.create_view(kHizNames[m], ssr_hiz, v);
        }
        ssr_trace = g.create_texture("SSR trace", texture_2d(ssr_.width(), ssr_.height(), rhi::Format::RGBA16Float,
                                                             U::Storage | U::Sampled));
        rg_ssr_out_ = g.import_texture("SSR history (out)", S::Undefined, S::ShaderRead);
        rg_ssr_prev_ = g.import_texture("SSR history (previous)", S::ShaderRead, S::ShaderRead);
    }
    Id fog_integrated = RenderGraph::kInvalid;
    rg_fog_out_ = rg_fog_prev_ = RenderGraph::kInvalid;
    if (key.fog) {
        rg_fog_out_ = g.import_texture("Fog scattering (out)", S::Undefined, S::ShaderRead);
        rg_fog_prev_ = g.import_texture("Fog scattering (previous)", S::ShaderRead, S::ShaderRead);
        fog_integrated = g.create_texture("Fog integrated", fog_volume_.volume_desc());
    }
    // Particles: the top-down occlusion map persists (re-rendered at a low frequency); the
    // scene color copy is the heat haze's source.
    rg_particle_occlusion_ = RenderGraph::kInvalid;
    Id particle_copy = RenderGraph::kInvalid;
    if (key.particle_occlusion) {
        rg_particle_occlusion_ = g.import_texture("Particle occlusion map", S::ShaderRead, S::ShaderRead);
    }
    Id particle_reactive = RenderGraph::kInvalid;
    if (key.particles) {
        particle_reactive = g.create_texture("Particle reactive mask (TAA)",
                                             texture_2d(render_width_, render_height_, ParticleSystem::kReactiveFormat,
                                                        U::RenderTarget | U::Sampled));
    }
    if (key.particle_distortion) {
        particle_copy = g.create_texture("Scene color copy (distortion)",
                                         texture_2d(render_width_, render_height_, hdr_format_, U::RenderTarget | U::Sampled));
    }
    // Ocean and terrain water: half-resolution copy of the opaque scene's color and view depth
    // (refraction), one for both.
    Id ocean_color = RenderGraph::kInvalid, ocean_depth = RenderGraph::kInvalid;
    const bool refraction = key.ocean || key.water;
    if (refraction) {
        const std::uint32_t w = std::max(render_width_ / 2, 1u), h = std::max(render_height_ / 2, 1u);
        ocean_color = g.create_texture("Ocean refraction color", texture_2d(w, h, OceanRenderer::kRefractionColorFormat,
                                                                            U::RenderTarget | U::Sampled));
        ocean_depth = g.create_texture("Ocean refraction depth", texture_2d(w, h, OceanRenderer::kRefractionDepthFormat,
                                                                            U::RenderTarget | U::Sampled));
    }
    // Fluid (README "Fluid"): particle depth and motion with the splats' own depth buffer, the
    // thickness at half resolution, the smoothed depth, copies of the scene color and depth.
    Id fl_depth = RenderGraph::kInvalid, fl_motion = RenderGraph::kInvalid, fl_z = RenderGraph::kInvalid;
    Id fl_thick = RenderGraph::kInvalid, fl_tmp = RenderGraph::kInvalid, fl_smooth = RenderGraph::kInvalid;
    Id fl_copy = RenderGraph::kInvalid, fl_copy_depth = RenderGraph::kInvalid;
    if (key.fluid) {
        const std::uint32_t w = render_width_, h = render_height_;
        // The surface targets (splat depth and motion, smoothing): half size with key.fluid_half.
        const std::uint32_t sw = key.fluid_half ? std::max(w / 2, 1u) : w, sh = key.fluid_half ? std::max(h / 2, 1u) : h;
        fl_depth = g.create_texture("Fluid depth", texture_2d(sw, sh, FluidRenderer::kDepthFormat, U::RenderTarget | U::Sampled));
        fl_motion = g.create_texture("Fluid motion", texture_2d(sw, sh, FluidRenderer::kMotionFormat,
                                                                U::RenderTarget | U::Sampled));
        fl_z = g.create_texture("Fluid splat depth", texture_2d(sw, sh, FluidRenderer::kZBufferFormat, U::DepthStencil));
        fl_thick = g.create_texture("Fluid thickness", texture_2d(std::max(w / 2, 1u), std::max(h / 2, 1u),
                                                                  FluidRenderer::kThicknessFormat,
                                                                  U::RenderTarget | U::Sampled));
        fl_tmp = g.create_texture("Fluid smoothing", texture_2d(sw, sh, FluidRenderer::kDepthFormat, U::Storage | U::Sampled));
        fl_smooth = g.create_texture("Fluid smoothed depth", texture_2d(sw, sh, FluidRenderer::kDepthFormat,
                                                                        U::Storage | U::Sampled));
        fl_copy = g.create_texture("Fluid scene color copy", texture_2d(w, h, FluidRenderer::kCopyColorFormat,
                                                                        U::RenderTarget | U::Sampled));
        fl_copy_depth = g.create_texture("Fluid scene depth copy", texture_2d(w, h, FluidRenderer::kCopyDepthFormat,
                                                                              U::RenderTarget | U::Sampled));
    }
    // Clouds (README "Volumetric clouds"): the shadow map and this frame's march are transients;
    // the accumulated history persists (ping-pong, bound per frame).
    Id cloud_shadow = RenderGraph::kInvalid, cloud_march = RenderGraph::kInvalid, cloud_distance = RenderGraph::kInvalid;
    rg_cloud_out_ = rg_cloud_prev_ = RenderGraph::kInvalid;
    if (key.clouds) {
        cloud_shadow = g.create_texture("Cloud shadow map", clouds_.shadow_desc());
        cloud_march = g.create_texture("Clouds (march)", clouds_.march_desc());
        cloud_distance = g.create_texture("Cloud distance", clouds_.distance_desc());
        rg_cloud_out_ = g.import_texture("Cloud history (out)", S::Undefined, S::ShaderRead);
        rg_cloud_prev_ = g.import_texture("Cloud history (previous)", S::ShaderRead, S::ShaderRead);
    }
    Id probe_gather = RenderGraph::kInvalid;
    if (key.probe_gather) {
        probe_gather = g.create_texture("Probe irradiance (quarter resolution)",
                                        texture_2d((ssao_width_ + 1) / 2, (ssao_height_ + 1) / 2,
                                                   rhi::Format::RGBA16Float, U::Storage | U::Sampled));
    }
    Id sky_view = RenderGraph::kInvalid;
    if (key.atmosphere) {
        rhi::TextureDesc d = texture_2d(Atmosphere::kSkyViewWidth, Atmosphere::kSkyViewHeight, rhi::Format::RGBA16Float,
                                        U::Storage | U::Sampled);
        sky_view = g.create_texture("Sky-view LUT", d);
    }

    // ---- Passes --------------------------------------------------------------------------------
    using P = RenderGraph::PassId;
    if (key.gpu_cull) {
        // Writes this frame's indirect arguments and visible lists (buffers: side effect).
        g.add_pass("GPU culling (phase 1)", [this](rhi::CommandList& cmd) { record_cull_phase1(cmd); }, true);
    }
    if (key.vgeo) {
        // Virtual geometry (README "Virtual geometry"): the cut through every visible object's
        // cluster DAG and the cluster lists of every view (its own buffers and history Hi-Z: side effect).
        g.add_pass("Virtual geometry culling (phase 1)", [this](rhi::CommandList& cmd) {
            vgeo_.record_phase1(cmd, instances_alloc_, local_cull_alloc_, white_linear_, kTimingVgeoCull1);
        }, true);
    }
    // GPU skinning (README "Skinning"): poses every skinned instance before any pass draws it.
    // With GPU culling its dispatches run in culling phase 1's encoder (record_cull_phase1);
    // otherwise a pass of its own (writes a buffer: side effect; nothing when nothing is skinned).
    if (!key.gpu_cull) g.add_pass("Skinning", [this](rhi::CommandList& cmd) { record_skinning(cmd); }, true);
    if (key.terrain) {
        // Frustum and cascade culling of this frame's LOD nodes (writes the terrain's indirect
        // arguments and visible lists: side effect).
        g.add_pass("Terrain culling", [this](rhi::CommandList& cmd) { terrain_.record_cull(cmd, kTimingTerrainCull);
            for (TerrainRenderer& t : more_terrains_) t.record_cull(cmd, rhi::kNoTiming); },
                   true);
    }
    if (key.vegetation) {
        // Vegetation instances (LOD, impostor cross-fade, cascades) and grass tiles of this frame
        // (writes the vegetation's indirect arguments and visible lists: side effect).
        g.add_pass("Vegetation culling", [this](rhi::CommandList& cmd) {
            vegetation_.record_cull(cmd, kTimingVegetationCull, terrain_);
        }, true);
        // Grass interaction: the push texture (scroll, relax, stamp; transitions its own textures).
        g.add_pass("Grass trail", [this](rhi::CommandList& cmd) { grass_trail_.record(cmd); }, true);
    }
    if (key.ocean) {
        // Waves of this frame: FFT (or Gerstner), foam, mips (writes the ocean's own textures,
        // which it transitions itself: side effect).
        g.add_pass("Ocean simulation", [this](rhi::CommandList& cmd) { ocean_.record_simulation(cmd, kTimingOceanSim, kTimingOceanLocal); },
                   true);
    }
    if (key.water) {
        // Terrain water (README "Terrain water"): the grid upload, surface and foam, its waves,
        // wakes and caustics (its own textures and buffers, which it transitions itself; the
        // terrain's forward pass reads its wetness buffer: side effect).
        g.add_pass("Terrain water simulation", [this](rhi::CommandList& cmd) { water_.record_simulation(cmd, kTimingWaterSim); },
                   true);
    }
    if (key.fluid) {
        // Spawns, the substeps' solver passes, statistics (writes the fluid's own buffers: side effect).
        g.add_pass("Fluid simulation", [this](rhi::CommandList& cmd) { fluid_.record_simulation(cmd, kTimingFluidSim, kTimingFluidSimStart); },
                   true);
    }
    if (key.probes) {
        // Light probes (README "Light probes"): this frame's top-level structure, the probe rays
        // and their blend, a step of a reflection capture. Writes the probes' own atlas and cube
        // array, which it transitions itself (side effect); the lit passes read them.
        g.add_pass("Light probes", [this](rhi::CommandList& cmd) {
            probes_.record(cmd, kTimingProbeTrace, kTimingProbes, kTimingProbeCapture);
        }, true);
    }
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        const P p = g.add_pass("Shadow cascade", [this, c](rhi::CommandList& cmd) { record_shadow_cascade(cmd, c); });
        g.write(p, shadow, S::DepthWrite);
    }
    {
        // This frame's point and spot light shadow views (nothing when every view is cached).
        const P p = g.add_pass("Local light shadows", [this](rhi::CommandList& cmd) { record_local_shadows(cmd); });
        g.write(p, local_shadow, S::DepthWrite);
    }
    if (key.clouds) {
        // The sun through the clouds, for every lit pass after it (sun light, fog, particles).
        const P p = g.add_pass("Cloud shadow map", [this](rhi::CommandList& cmd) {
            clouds_.record_shadow(cmd, cloud_shadow_, kTimingCloudShadow);
        });
        g.write(p, cloud_shadow, S::ShaderWrite);
    }
    if (key.particle_occlusion) {
        const P p = g.add_pass("Particle occlusion map", [this](rhi::CommandList& cmd) { record_particle_occlusion(cmd); });
        g.write(p, rg_particle_occlusion_, S::DepthWrite);
    }
    {
        const P p = g.add_pass("Depth prepass", [this](rhi::CommandList& cmd) { record_depth_prepass(cmd); });
        g.write(p, depth, S::DepthWrite);
    }
    if (key.vgeo_visibility) {
        // The large clusters visible in phase 1 into depth and the visibility buffer (cleared here).
        const P p = g.add_pass("Virtual geometry raster", [this](rhi::CommandList& cmd) {
            record_visibility_raster(cmd, VirtualGeometry::kSetMain1, true, kTimingVgeoRaster1);
        });
        g.write(p, depth, S::DepthWrite);
        g.write(p, visibility, S::RenderTarget);
    }
    // After the last hardware raster: the small clusters in compute, merged into depth and the
    // visibility buffer (its own buffers: side effect), then the resolve's tiles.
    auto add_software_raster = [&] {
        if (!key.vgeo_visibility) return;
        if (key.vgeo_software) {
            g.add_pass("Virtual geometry software raster", [this](rhi::CommandList& cmd) {
                vgeo_.record_software(cmd, instances_alloc_);
            }, true);
            const P p = g.add_pass("Virtual geometry merge", [this](rhi::CommandList& cmd) {
                vgeo_.record_merge(cmd, depth_, vg_visibility_, kTimingVgeoSoftware);
            });
            g.write(p, depth, S::DepthWrite);
            g.write(p, visibility, S::RenderTarget);
        }
        const P p = g.add_pass("Virtual geometry resolve tiles", [this](rhi::CommandList& cmd) {
            vgeo_.record_tiles(cmd, vg_visibility_, kTimingVgeoTiles);
        }, true);
        g.read(p, visibility, S::ShaderRead);
    };
    if (key.occlusion) {
        for (std::uint32_t m = 0; m < cull_hiz_level_count_; ++m) {
            const P p = g.add_pass("Hi-Z (culling)", [this, m](rhi::CommandList& cmd) { record_cull_hiz(cmd, m); });
            if (m == 0) {
                g.read(p, depth, S::DepthRead);
            } else {
                g.read(p, cull_hiz_levels[m - 1], S::ShaderRead);
            }
            g.write(p, cull_hiz_levels[m], S::ShaderWrite);
        }
        P p = g.add_pass("GPU culling (phase 2)", [this](rhi::CommandList& cmd) { record_cull_phase2(cmd); }, true);
        for (std::uint32_t m = 0; m < cull_hiz_level_count_; ++m) g.read(p, cull_hiz_levels[m], S::ShaderRead);
        if (key.vegetation) {
            // The vegetation's main view against the same Hi-Z (README "Vegetation", "Hi-Z occlusion").
            p = g.add_pass("Vegetation culling (phase 2)", [this](rhi::CommandList& cmd) {
                vegetation_.record_cull_late(cmd, cull_hiz_, rhi::kNoTiming);
            }, true);
            for (std::uint32_t m = 0; m < cull_hiz_level_count_; ++m) g.read(p, cull_hiz_levels[m], S::ShaderRead);
        }
        if (key.vgeo) {
            p = g.add_pass("Virtual geometry culling (phase 2)", [this](rhi::CommandList& cmd) {
                vgeo_.record_phase2(cmd, instances_alloc_, cull_hiz_, white_linear_, kTimingVgeoCull2);
            }, true);
            for (std::uint32_t m = 0; m < cull_hiz_level_count_; ++m) g.read(p, cull_hiz_levels[m], S::ShaderRead);
        }
        p = g.add_pass("Depth prepass (phase 2)", [this](rhi::CommandList& cmd) { record_depth_prepass2(cmd); });
        g.write(p, depth, S::DepthWrite);
        if (key.vgeo_visibility) {
            p = g.add_pass("Virtual geometry raster (phase 2)", [this](rhi::CommandList& cmd) {
                record_visibility_raster(cmd, VirtualGeometry::kSetMain2, false, kTimingVgeoRaster2);
            });
            g.write(p, depth, S::DepthWrite);
            g.write(p, visibility, S::RenderTarget);
        }
        add_software_raster();
        if (key.vgeo) {
            // The final depth's Hi-Z, for the next frame's phase 1 (persistent: side effect).
            p = g.add_pass("Hi-Z (history)", [this](rhi::CommandList& cmd) {
                vgeo_.record_history(cmd, depth_, cull_hiz_pipeline_);
            }, true);
            g.read(p, depth, S::DepthRead);
        }
    }
    if (!key.occlusion) add_software_raster();
    if (key.contact) {
        const P p = g.add_pass("Contact shadows", [this](rhi::CommandList& cmd) { record_contact_shadows(cmd); });
        g.read(p, depth, S::DepthRead);
        g.write(p, contact, S::ShaderWrite);
    }
    if (key.particles) {
        // Spawn, simulate (collision against this frame's depth, lighting through this
        // frame's cascades), sort; writes the particle buffers and indirect draws (side effect).
        const P p = g.add_pass("Particle simulation", [this](rhi::CommandList& cmd) { record_particle_simulation(cmd); },
                               true);
        g.read(p, depth, S::DepthRead);
        g.read(p, shadow, S::ShaderRead);
        if (key.particle_occlusion) g.read(p, rg_particle_occlusion_, S::ShaderRead);
        if (key.clouds) g.read(p, cloud_shadow, S::ShaderRead);
    }
    if (key.atmosphere) {
        const P p = g.add_pass("Atmosphere sky-view LUT", [this](rhi::CommandList& cmd) {
            atmosphere_.record_sky_view(cmd, atmosphere_alloc_, sky_view_lut_, linear_clamp_);
        });
        g.write(p, sky_view, S::ShaderWrite);
    }
    if (key.fog) {
        P p = g.add_pass("Fog inject", [this](rhi::CommandList& cmd) {
            fog_volume_.record_inject(cmd, frame_alloc_, shadow_map_, lighting_environment().irradiance_cube(),
                                      cloud_shadow_texture(), linear_clamp_, shadow_sampler_);
        });
        g.read(p, shadow, S::ShaderRead);
        if (key.clouds) g.read(p, cloud_shadow, S::ShaderRead);
        g.read(p, rg_fog_prev_, S::ShaderRead);
        g.write(p, rg_fog_out_, S::ShaderWrite);
        p = g.add_pass("Fog integrate", [this](rhi::CommandList& cmd) {
            fog_volume_.record_integrate(cmd, fog_integrated_, kTimingVolumetrics);
        });
        g.read(p, rg_fog_out_, S::ShaderRead);
        g.write(p, fog_integrated, S::ShaderWrite);
    }
    if (key.clouds) {
        // Reduced-resolution march (stops at the farthest surface of each block of pixels; the
        // sky-view LUT gives the haze), then the temporal accumulation into the history.
        const bool lut = key.atmosphere;  // an image sky has no sky-view LUT (the march does not read it)
        P p = g.add_pass("Clouds (march)", [this, lut](rhi::CommandList& cmd) {
            clouds_.record_march(cmd, cloud_march_, cloud_distance_, depth_, atmosphere_alloc_,
                                 lut ? sky_view_lut_ : clouds_.dummy_clouds(), linear_clamp_, kTimingClouds);
        });
        g.read(p, depth, S::DepthRead);
        if (lut) g.read(p, sky_view, S::ShaderRead);
        g.write(p, cloud_march, S::ShaderWrite);
        g.write(p, cloud_distance, S::ShaderWrite);
        p = g.add_pass("Clouds (temporal)", [this](rhi::CommandList& cmd) {
            clouds_.record_temporal(cmd, cloud_march_, cloud_distance_, linear_clamp_, kTimingCloudTemporal);
        });
        g.read(p, cloud_march, S::ShaderRead);
        g.read(p, cloud_distance, S::ShaderRead);
        g.read(p, rg_cloud_prev_, S::ShaderRead);
        g.write(p, rg_cloud_out_, S::ShaderWrite);
    }
    if (key.ssao || key.probe_gather) {
        P p = g.add_pass("SSAO linear depth", [this](rhi::CommandList& cmd) { record_ssao_depth(cmd); });
        g.read(p, depth, S::ShaderRead);
        g.write(p, ssao_depth, S::ShaderWrite);
        if (key.probe_gather) {
            // Light probes (README "Light probes"): the volume's irradiance at half resolution.
            const P q = g.add_pass("Light probe gather", [this](rhi::CommandList& cmd) {
                probes_.record_gather(cmd, ssao_params_, ssao_depth_, probe_gather_, ssao_width_, ssao_height_,
                                      kTimingProbeGather);
            });
            g.read(q, ssao_depth, S::ShaderRead);
            g.write(q, probe_gather, S::ShaderWrite);
        }
    }
    if (key.ssao) {
        P p = g.add_pass("GTAO", [this](rhi::CommandList& cmd) { record_ssao_gtao(cmd); });
        g.read(p, ssao_depth, S::ShaderRead);
        g.write(p, ssao_raw, S::ShaderWrite);
        p = g.add_pass("SSAO blur", [this](rhi::CommandList& cmd) { record_ssao_blur(cmd); });
        g.read(p, ssao_raw, S::ShaderRead);
        g.read(p, ssao_depth, S::ShaderRead);
        g.write(p, ssao_blurred, S::ShaderWrite);
    }
    {
        const P p = g.add_pass("Forward (HDR)", [this](rhi::CommandList& cmd) { record_forward(cmd); });
        if (key.vgeo_visibility) g.read(p, visibility, S::ShaderRead);  // the resolve
        g.read(p, local_shadow, S::ShaderRead);
        g.write(p, hdr, S::RenderTarget);
        g.write(p, motion, S::RenderTarget);
        g.read(p, depth, S::DepthRead);  // read-only attachment (depth test Equal)
        g.read(p, shadow, S::ShaderRead);
        if (key.atmosphere) g.read(p, sky_view, S::ShaderRead);
        if (key.fog) g.read(p, fog_integrated, S::ShaderRead);
        if (key.ssao) {
            g.read(p, ssao_blurred, S::ShaderRead);
            g.read(p, ssao_depth, S::ShaderRead);
        }
        if (key.contact) g.read(p, contact, S::ShaderRead);
        if (key.probe_gather) {
            g.read(p, probe_gather, S::ShaderRead);
            g.read(p, ssao_depth, S::ShaderRead);  // the gather's depth-aware upsample
        }
        if (key.clouds) {
            g.read(p, rg_cloud_out_, S::ShaderRead);  // composited over the sky
            g.read(p, cloud_shadow, S::ShaderRead);
        }
        if (key.ssr) {
            g.write(p, ssr_normals, S::RenderTarget);
            g.write(p, ssr_reflection, S::RenderTarget);
        }
    }
    if (refraction) {
        // After the opaque scene (its color and depth are what the water refracts), before SSR
        // (the water writes depth and SSR inputs, so reflections and their Hi-Z include it).
        // The ocean and the terrain water refract the same copy (the one drawn makes it).
        P p = g.add_pass("Ocean refraction source", [this](rhi::CommandList& cmd) {
            if (ocean_.needs_refraction()) {
                ocean_.record_refraction(cmd, frame_alloc_, hdr_color_, depth_, ocean_refraction_color_,
                                         ocean_refraction_depth_, linear_clamp_);
            } else {
                water_.record_refraction(cmd, frame_alloc_, hdr_color_, depth_, ocean_refraction_color_,
                                         ocean_refraction_depth_, linear_clamp_);
            }
        });
        g.read(p, hdr, S::ShaderRead);
        g.read(p, depth, S::ShaderRead);
        g.write(p, ocean_color, S::RenderTarget);
        g.write(p, ocean_depth, S::RenderTarget);
        auto surface = [&](P q) {
            g.write(q, hdr, S::RenderTarget);  // blends onto (loads) the scene
            g.write(q, motion, S::RenderTarget);
            g.write(q, depth, S::DepthWrite);
            g.read(q, ocean_color, S::ShaderRead);
            g.read(q, ocean_depth, S::ShaderRead);
            g.read(q, shadow, S::ShaderRead);
            if (key.fog) g.read(q, fog_integrated, S::ShaderRead);
            if (key.clouds) g.read(q, cloud_shadow, S::ShaderRead);
            if (key.ssr) {
                g.write(q, ssr_normals, S::RenderTarget);
                g.write(q, ssr_reflection, S::RenderTarget);
            }
        };
        if (key.ocean) surface(g.add_pass("Ocean", [this](rhi::CommandList& cmd) { record_ocean(cmd); }));
        // The terrain water after the ocean (a lake above the sea is seen over it; the sea behind
        // a lake is in neither's refraction copy: they rarely overlap on screen).
        if (key.water) surface(g.add_pass("Terrain water", [this](rhi::CommandList& cmd) { record_water(cmd); }));
    }
    if (key.fluid) {
        // After the opaque scene and the ocean, before SSR: the surface writes depth, motion and the
        // SSR inputs, so reflections, TAA and particles see it.
        P p = g.add_pass("Fluid depth", [this](rhi::CommandList& cmd) {
            fluid_.record_depth(cmd, frame_alloc_, depth_, fluid_depth_, fluid_motion_, fluid_zbuffer_);
        });
        g.read(p, depth, S::DepthRead);
        g.write(p, fl_depth, S::RenderTarget);
        g.write(p, fl_motion, S::RenderTarget);
        g.write(p, fl_z, S::DepthWrite);
        p = g.add_pass("Fluid thickness", [this](rhi::CommandList& cmd) {
            fluid_.record_thickness(cmd, frame_alloc_, depth_, fluid_thickness_);
        });
        g.read(p, depth, S::DepthRead);
        g.write(p, fl_thick, S::RenderTarget);
        p = g.add_pass("Fluid smoothing (x)", [this](rhi::CommandList& cmd) {
            fluid_.record_smooth(cmd, 0, fluid_depth_, fluid_smooth_tmp_, rhi::kNoTiming);
        });
        g.read(p, fl_depth, S::ShaderRead);
        g.write(p, fl_tmp, S::ShaderWrite);
        p = g.add_pass("Fluid smoothing (y)", [this](rhi::CommandList& cmd) {
            fluid_.record_smooth(cmd, 1, fluid_smooth_tmp_, fluid_smoothed_, rhi::kNoTiming);
        });
        g.read(p, fl_tmp, S::ShaderRead);
        g.write(p, fl_smooth, S::ShaderWrite);
        p = g.add_pass("Fluid scene copy", [this](rhi::CommandList& cmd) {
            fluid_.record_copy(cmd, hdr_color_, depth_, fluid_copy_color_, fluid_copy_depth_);
        });
        g.read(p, hdr, S::ShaderRead);
        g.read(p, depth, S::DepthRead);
        g.write(p, fl_copy, S::RenderTarget);
        g.write(p, fl_copy_depth, S::RenderTarget);
        p = g.add_pass("Fluid", [this](rhi::CommandList& cmd) { record_fluid(cmd); });
        g.write(p, hdr, S::RenderTarget);
        g.write(p, motion, S::RenderTarget);
        g.write(p, depth, S::DepthWrite);
        g.read(p, fl_smooth, S::ShaderRead);
        g.read(p, fl_thick, S::ShaderRead);
        g.read(p, fl_motion, S::ShaderRead);
        g.read(p, fl_copy, S::ShaderRead);
        g.read(p, fl_copy_depth, S::ShaderRead);
        g.read(p, shadow, S::ShaderRead);
        if (key.fog) g.read(p, fog_integrated, S::ShaderRead);
        if (key.clouds) g.read(p, cloud_shadow, S::ShaderRead);
        if (key.ssr) {
            g.write(p, ssr_normals, S::RenderTarget);
            g.write(p, ssr_reflection, S::RenderTarget);
        }
    }
    if (key.ssr) {
        for (std::uint32_t m = 0; m < ssr_.hiz_mips(); ++m) {
            const P p = g.add_pass("SSR Hi-Z", [this, m](rhi::CommandList& cmd) {
                ssr_.record_hiz(cmd, m, m == 0 ? depth_ : ssr_hiz_mips_[m - 1], ssr_hiz_mips_[m]);
            });
            if (m == 0) {
                g.read(p, depth, S::DepthRead);
            } else {
                g.read(p, hiz_mips[m - 1], S::ShaderRead);
            }
            g.write(p, hiz_mips[m], S::ShaderWrite);
        }
        const Id previous_color = key.aa == AaMode::Taa ? rg_taa_prev_ : upscaled;
        P p = g.add_pass("SSR trace", [this](rhi::CommandList& cmd) {
            ssr_.record_trace(cmd, frame_alloc_, depth_, ssr_normals_, ssr_reflection_, ssr_hiz_, motion_,
                              ssr_previous_color_, ssr_trace_, linear_clamp_, rhi::kNoTiming);
        });
        g.read(p, depth, S::DepthRead);
        g.read(p, ssr_normals, S::ShaderRead);
        g.read(p, ssr_reflection, S::ShaderRead);
        for (std::uint32_t m = 0; m < ssr_.hiz_mips(); ++m) g.read(p, hiz_mips[m], S::ShaderRead);  // binds all mips
        g.read(p, motion, S::ShaderRead);
        g.read(p, previous_color, S::ShaderRead);
        g.write(p, ssr_trace, S::ShaderWrite);
        p = g.add_pass("SSR temporal", [this](rhi::CommandList& cmd) {
            ssr_.record_temporal(cmd, ssr_trace_, motion_, linear_clamp_);
        });
        g.read(p, ssr_trace, S::ShaderRead);
        g.read(p, rg_ssr_prev_, S::ShaderRead);
        g.read(p, motion, S::ShaderRead);
        g.write(p, rg_ssr_out_, S::ShaderWrite);
        p = g.add_pass("SSR composite", [this](rhi::CommandList& cmd) {
            ssr_.record_composite(cmd, frame_alloc_, hdr_color_, ssr_normals_, ssr_reflection_, depth_,
                                  lighting_environment().prefiltered_cube(), fog_volume_texture(), linear_clamp_,
                                  kTimingSsr, probe_lighting(), probes_.reflection_cubes());
        });
        g.read(p, rg_ssr_out_, S::ShaderRead);
        g.read(p, ssr_normals, S::ShaderRead);
        g.read(p, ssr_reflection, S::ShaderRead);
        g.read(p, depth, S::DepthRead);
        if (key.fog) g.read(p, fog_integrated, S::ShaderRead);
        g.write(p, hdr, S::RenderTarget);  // blends onto (loads) the forward result
    }
    if (key.clouds) {
        // The clouds in front of the scene geometry (and over an image sky): after everything that
        // writes the opaque color and depth, before the particles (README "Volumetric clouds").
        const P p = g.add_pass("Clouds (composite)", [this](rhi::CommandList& cmd) {
            clouds_.record_composite(cmd, hdr_color_, cloud_distance_, depth_, linear_clamp_, rhi::kNoTiming);
        });
        g.read(p, rg_cloud_out_, S::ShaderRead);
        g.read(p, cloud_distance, S::ShaderRead);
        g.read(p, depth, S::ShaderRead);
        g.write(p, hdr, S::RenderTarget);
    }
    if (key.probe_spheres) {
        // Debug: the probes as spheres, depth-tested against the opaque scene.
        const P p = g.add_pass("Light probe spheres", [this](rhi::CommandList& cmd) {
            rhi::RenderPassDesc pass;
            pass.label = "Light probe spheres";
            pass.color_count = 1;
            pass.colors[0] = {hdr_color_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
            pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
            cmd.begin_render_pass(pass);
            probes_.record_debug(cmd, frame_alloc_);
            cmd.end_render_pass();
        });
        g.write(p, hdr, S::RenderTarget);
        g.read(p, depth, S::DepthRead);
    }
    if (key.particles) {
        // After the opaque scene and its reflections, before TAA / upscaling (particles are
        // anti-aliased and upscaled with the scene; they write no motion vectors).
        if (key.particle_distortion) {
            const P p = g.add_pass("Scene color copy (distortion)",
                                   [this](rhi::CommandList& cmd) { particles_.record_copy(cmd, hdr_color_, particle_copy_); });
            g.read(p, hdr, S::ShaderRead);
            g.write(p, particle_copy, S::RenderTarget);
        }
        const P p = g.add_pass("Particles", [this](rhi::CommandList& cmd) {
            particles_.record_draw(cmd, frame_alloc_, hdr_color_, particle_reactive_, depth_, fog_volume_texture(),
                                   particle_copy_,
                                   linear_clamp_, kTimingParticleDraw, kTimingParticleProbe, kTimingParticleRest);
        });
        g.write(p, hdr, S::RenderTarget);  // blends onto (loads) the scene
        g.write(p, particle_reactive, S::RenderTarget);
        g.read(p, depth, S::DepthRead);    // sampled: soft particles and the depth test
        if (key.fog) g.read(p, fog_integrated, S::ShaderRead);
        if (key.particle_distortion) g.read(p, particle_copy, S::ShaderRead);
    }
    if (key.aa == AaMode::Taa) {
        const P p = g.add_pass("TAA", [this](rhi::CommandList& cmd) { record_taa(cmd); });
        g.read(p, hdr, S::ShaderRead);
        g.read(p, rg_taa_prev_, S::ShaderRead);
        g.read(p, motion, S::ShaderRead);
        g.read(p, depth, S::DepthRead);
        if (key.particles) g.read(p, particle_reactive, S::ShaderRead);
        g.write(p, rg_taa_out_, S::RenderTarget);
    } else if (key.aa == AaMode::Upscaler) {
        P p = g.add_pass("Exposure", [this](rhi::CommandList& cmd) { record_exposure(cmd); });
        g.write(p, exposure, S::RenderTarget);
        p = g.add_pass("Temporal upscaler", [this](rhi::CommandList& cmd) { record_upscale(cmd); });
        g.read(p, hdr, S::ShaderRead);
        g.read(p, depth, S::ShaderRead);
        g.read(p, motion, S::ShaderRead);
        g.read(p, exposure, S::ShaderRead);
        g.write(p, upscaled, S::ShaderWrite);
    }
    if (key.bloom) {
        for (std::uint32_t i = 0; i < bloom_level_count_; ++i) {
            const P p = g.add_pass("Bloom downsample", [this, i](rhi::CommandList& cmd) { record_bloom_down(cmd, i); });
            g.read(p, i == 0 ? resolved : bloom[i - 1], S::ShaderRead);
            g.write(p, bloom[i], S::RenderTarget);
        }
        for (std::uint32_t i = bloom_level_count_ - 1; i-- > 0;) {
            const P p = g.add_pass("Bloom upsample", [this, i](rhi::CommandList& cmd) { record_bloom_up(cmd, i); });
            g.read(p, bloom[i + 1], S::ShaderRead);
            g.write(p, bloom[i], S::RenderTarget);  // blends onto (loads) the level
        }
    }
    {
        output_pass_ = g.add_pass("Tone mapping + overlay", [this](rhi::CommandList& cmd) { record_output_pass(cmd); },
                                  true);
        g.read(output_pass_, resolved, S::ShaderRead);
        if (key.bloom) g.read(output_pass_, bloom[0], S::ShaderRead);
        if (key.lines_depth) g.read(output_pass_, depth, S::DepthRead);  // depth-tested physics view lines
        g.write(output_pass_, rg_backbuffer_, S::RenderTarget);
    }
    if (key.auto_exposure) {
        // Automatic exposure (README "Automatic exposure"): meters the resolved image after the
        // tone mapper, so the next frame's TAA and tone mapper use it (one frame of latency, which
        // an adaptation over a second does not show). Here its compute pass follows the frame's
        // last render pass; between the bloom and the tone mapper it cost ~0.1 ms more (the
        // render / compute switch), and metering last frame's resolve at the start of the frame
        // made each frame wait for the previous one's TAA (+2.5 ms in Sponza). The state buffer it
        // writes is outside the graph: a side effect.
        const P p = g.add_pass("Auto exposure", [this](rhi::CommandList& cmd) {
            auto_exposure_.record(cmd, resolved_, linear_clamp_, kTimingExposure);
        }, true);
        g.read(p, resolved, S::ShaderRead);
    }

    RenderGraph::CompileOptions options;
    options.alias_memory = key.alias;
    if (!g.compile(options)) {
        ENGINE_LOG_ERROR("Render graph: compilation failed");
        return false;
    }
    // Handles the pass bodies use. Persistent imports are bound once; the TAA histories and
    // the swapchain image per frame (bind_frame_graph).
    depth_ = g.texture(depth);
    vg_visibility_ = key.vgeo_visibility ? g.texture(visibility) : rhi::TextureHandle{};
    hdr_color_ = g.texture(hdr);
    motion_ = g.texture(motion);
    sky_view_lut_ = key.atmosphere ? g.texture(sky_view) : rhi::TextureHandle{};
    fog_integrated_ = key.fog ? g.texture(fog_integrated) : rhi::TextureHandle{};
    ssr_normals_ = key.ssr ? g.texture(ssr_normals) : rhi::TextureHandle{};
    ssr_reflection_ = key.ssr ? g.texture(ssr_reflection) : rhi::TextureHandle{};
    ssr_hiz_ = key.ssr ? g.texture(ssr_hiz) : rhi::TextureHandle{};
    ssr_trace_ = key.ssr ? g.texture(ssr_trace) : rhi::TextureHandle{};
    ssr_hiz_mips_ = {};
    for (std::uint32_t m = 0; key.ssr && m < ssr_.hiz_mips(); ++m) ssr_hiz_mips_[m] = g.texture(hiz_mips[m]);
    ssr_history_valid_ = false;
    fog_history_valid_ = false;
    cull_hiz_ = key.occlusion ? g.texture(cull_hiz) : rhi::TextureHandle{};
    cull_hiz_levels_ = {};
    for (std::uint32_t m = 0; key.occlusion && m < cull_hiz_level_count_; ++m) {
        cull_hiz_levels_[m] = g.texture(cull_hiz_levels[m]);
    }
    contact_shadows_ = key.contact ? g.texture(contact) : rhi::TextureHandle{};
    cloud_shadow_ = key.clouds ? g.texture(cloud_shadow) : rhi::TextureHandle{};
    cloud_march_ = key.clouds ? g.texture(cloud_march) : rhi::TextureHandle{};
    cloud_distance_ = key.clouds ? g.texture(cloud_distance) : rhi::TextureHandle{};
    particle_copy_ = key.particle_distortion ? g.texture(particle_copy) : rhi::TextureHandle{};
    particle_reactive_ = key.particles ? g.texture(particle_reactive) : rhi::TextureHandle{};
    ocean_refraction_color_ = refraction ? g.texture(ocean_color) : rhi::TextureHandle{};
    ocean_refraction_depth_ = refraction ? g.texture(ocean_depth) : rhi::TextureHandle{};
    fluid_depth_ = key.fluid ? g.texture(fl_depth) : rhi::TextureHandle{};
    fluid_motion_ = key.fluid ? g.texture(fl_motion) : rhi::TextureHandle{};
    fluid_zbuffer_ = key.fluid ? g.texture(fl_z) : rhi::TextureHandle{};
    fluid_thickness_ = key.fluid ? g.texture(fl_thick) : rhi::TextureHandle{};
    fluid_smooth_tmp_ = key.fluid ? g.texture(fl_tmp) : rhi::TextureHandle{};
    fluid_smoothed_ = key.fluid ? g.texture(fl_smooth) : rhi::TextureHandle{};
    fluid_copy_color_ = key.fluid ? g.texture(fl_copy) : rhi::TextureHandle{};
    fluid_copy_depth_ = key.fluid ? g.texture(fl_copy_depth) : rhi::TextureHandle{};
    if (key.particle_occlusion) g.bind(rg_particle_occlusion_, particles_.occlusion_map());
    ssao_depth_ = key.ssao || key.probe_gather ? g.texture(ssao_depth) : rhi::TextureHandle{};
    probe_gather_ = key.probe_gather ? g.texture(probe_gather) : rhi::TextureHandle{};
    ssao_raw_ = key.ssao ? g.texture(ssao_raw) : rhi::TextureHandle{};
    ssao_blurred_ = key.ssao ? g.texture(ssao_blurred) : rhi::TextureHandle{};
    bloom_levels_ = {};
    for (std::uint32_t i = 0; key.bloom && i < bloom_level_count_; ++i) bloom_levels_[i] = g.texture(bloom[i]);
    g.bind(shadow, shadow_map_);
    g.bind(local_shadow, local_shadow_map_);
    if (exposure != RenderGraph::kInvalid) g.bind(exposure, exposure_texture_);
    if (upscaled != RenderGraph::kInvalid) g.bind(upscaled, upscaled_);
    graph_built_ = key;
    ENGINE_LOG_INFO("Render graph: {} passes, transient memory {:.1f} MB ({:.1f} MB without aliasing)",
                    g.pass_count(), static_cast<double>(g.transient_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(g.unaliased_bytes()) / (1024.0 * 1024.0));
    ENGINE_LOG_DEBUG("Render graph:\n{}", g.describe());
    return true;
}

rhi::TextureHandle Renderer::fog_volume_texture() const {
    return graph_built_.fog && fog_integrated_.valid() ? fog_integrated_ : fog_volume_.dummy();
}

void Renderer::bind_frame_graph(rhi::TextureHandle backbuffer) {
    graph_.bind(rg_backbuffer_, backbuffer);
    if (graph_built_.clouds) {
        graph_.bind(rg_cloud_out_, clouds_.current());
        graph_.bind(rg_cloud_prev_, clouds_.previous());
    }
    if (graph_built_.fog) {
        graph_.bind(rg_fog_out_, fog_volume_.current());
        graph_.bind(rg_fog_prev_, fog_volume_.previous());
    }
    if (graph_built_.ssr) {
        graph_.bind(rg_ssr_out_, ssr_.current());
        graph_.bind(rg_ssr_prev_, ssr_.previous());
        ssr_previous_color_ = graph_built_.aa == AaMode::Taa ? taa_history_[1 - taa_index_] : upscaled_;
    }
    switch (graph_built_.aa) {
        case AaMode::Taa:
            graph_.bind(rg_taa_out_, taa_history_[taa_index_]);
            graph_.bind(rg_taa_prev_, taa_history_[1 - taa_index_]);
            resolved_ = taa_history_[taa_index_];
            break;
        case AaMode::Upscaler: resolved_ = upscaled_; break;
        case AaMode::Off: resolved_ = hdr_color_; break;
    }
}

void Renderer::record_scene(rhi::CommandList& cmd) {
    bind_frame_graph({});
    prepare_fog();
    prepare_ssr();
    prepare_auto_exposure();
    graph_.execute(cmd, 0, output_pass_);
    if (graph_built_.ssr) {
        ssr_.swap();
        ssr_history_valid_ = true;
    }
    if (graph_built_.fog) {
        fog_volume_.swap();
        fog_history_valid_ = true;
    }
    if (graph_built_.clouds) clouds_.swap();
    prev_view_ = view_.view;
    overlay_info_.triangles = triangles_drawn_ + (overlay_info_.vgeo ? overlay_info_.vgeo_triangles : 0u);
}

void Renderer::record_output(rhi::CommandList& cmd, rhi::TextureHandle backbuffer) {
    graph_.bind(rg_backbuffer_, backbuffer);
    graph_.execute(cmd, output_pass_, graph_.pass_count());
}

// ---- Pass bodies --------------------------------------------------------------------------------

void Renderer::record_shadow_cascade(rhi::CommandList& cmd, std::uint32_t c) {
    // Cached cascade (not re-rendered this frame): its map and matrix stay as they are.
    if ((cascade_mask_ >> c & 1u) == 0) return;
    ENGINE_PROFILE_SCOPE("Record shadow cascade");
    rhi::RenderPassDesc pass;
    pass.label = "Shadow cascade";
    pass.timing_slot = kTimingShadowFirst + c;
    pass.depth = {shadow_layers_[c], rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    if (frame_.shadow_params.w != 0.0f && shadow_allocs_[c]) {
        record_batches(cmd, kSetShadow0 + c, BatchPass::Shadow, c);
        record_virtual(cmd, VirtualGeometry::kSetCascade0 + c, BatchPass::Shadow, c);
        terrain_.record_shadow(cmd, c, shadow_allocs_[c], settings_.depth_bias, settings_.slope_bias);
        for (TerrainRenderer& t : more_terrains_) {
            t.record_shadow(cmd, c, shadow_allocs_[c], settings_.depth_bias, settings_.slope_bias);
        }
        if (graph_built_.vegetation) {
            vegetation_.record_shadow(cmd, c, shadow_allocs_[c], settings_.depth_bias, settings_.slope_bias, frame_alloc_,
                                      terrain_);
        }
        if (fluid_.active()) fluid_.record_shadow(cmd, c, settings_.depth_bias, settings_.slope_bias);
    }
    cmd.end_render_pass();
}

void Renderer::record_depth_prepass(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record depth prepass");
    rhi::RenderPassDesc pass;
    pass.label = "Depth prepass";
    pass.timing_slot = kTimingDepth;
    pass.depth = {depth_, rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    record_batches(cmd, kSetPrepass1, BatchPass::Depth, 0);
    if (!graph_built_.vgeo_visibility) record_virtual(cmd, VirtualGeometry::kSetMain1, BatchPass::Depth, 0);
    terrain_.record_depth(cmd, frame_alloc_);
    for (TerrainRenderer& t : more_terrains_) t.record_depth(cmd, frame_alloc_);
    if (graph_built_.vegetation) vegetation_.record_depth(cmd, frame_alloc_, terrain_);
    cmd.end_render_pass();
}

void Renderer::record_ssao_depth(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record SSAO");
    gpu::SsaoParams p;
    p.proj = glm::vec4(1.0f / unjittered_proj_[0][0], 1.0f / unjittered_proj_[1][1], view_.near_plane,
                       settings_.ssao_radius);
    p.depth = glm::vec4(view_.far_plane > 0.0f ? view_.near_plane / view_.far_plane : 0.0f, 0.0f, 0.0f, 0.0f);
    const float w = static_cast<float>(ssao_width_), h = static_cast<float>(ssao_height_);
    p.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    // Falloff over the outer 60% of the radius; at most 64 AO texels of screen radius (close
    // to the camera the world radius spans hundreds of pixels, and widely scattered reads
    // thrash the texture cache); 2 slices x 6 steps per side (x 16 noise phases in the blur).
    p.params = glm::vec4(0.6f, 64.0f, 2.0f, 6.0f);
    p.frame = glm::uvec4(static_cast<std::uint32_t>(frame_counter_), 0u, 0u, 0u);
    ssao_params_ = uniforms_.push(p);
    if (!ssao_params_) return;
    cmd.begin_compute_pass("SSAO linear depth");
    cmd.set_compute_pipeline(ssao_depth_pipeline_);
    cmd.set_uniform_buffer(0, ssao_params_.buffer, ssao_params_.offset);
    cmd.set_texture(0, depth_);
    cmd.set_storage_texture(1, ssao_depth_);
    cmd.dispatch(groups_for(ssao_width_, 8), groups_for(ssao_height_, 8));
    cmd.end_compute_pass();
}

void Renderer::record_ssao_gtao(rhi::CommandList& cmd) {
    if (!ssao_params_) return;
    cmd.begin_compute_pass("GTAO");
    cmd.set_compute_pipeline(ssao_gtao_pipeline_);
    cmd.set_uniform_buffer(0, ssao_params_.buffer, ssao_params_.offset);
    cmd.set_texture(0, ssao_depth_);
    cmd.set_storage_texture(1, ssao_raw_);
    cmd.dispatch(groups_for(ssao_width_, 8), groups_for(ssao_height_, 8));
    cmd.end_compute_pass();
}

void Renderer::record_ssao_blur(rhi::CommandList& cmd) {
    if (!ssao_params_) return;
    cmd.begin_compute_pass("SSAO blur", kTimingSsao);
    cmd.set_compute_pipeline(ssao_blur_pipeline_);
    cmd.set_uniform_buffer(0, ssao_params_.buffer, ssao_params_.offset);
    cmd.set_texture(0, ssao_raw_);
    cmd.set_texture(1, ssao_depth_);
    cmd.set_storage_texture(2, ssao_blurred_);
    cmd.dispatch(groups_for(ssao_width_, 8), groups_for(ssao_height_, 8));
    cmd.end_compute_pass();
}

void Renderer::record_forward(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record forward");
    rhi::RenderPassDesc pass;
    pass.label = "Forward (HDR)";
    pass.timing_slot = kTimingForward;
    pass.color_count = 2;
    // Every pixel is covered by geometry or the sky. With the NaN check on, the target is
    // cleared to infinity instead, so uncovered pixels show up magenta too.
    const float inf = std::numeric_limits<float>::infinity();
    pass.colors[0] = {hdr_color_, settings_.nan_check ? rhi::LoadOp::Clear : rhi::LoadOp::DontCare,
                      rhi::StoreOp::Store, {inf, inf, inf, 1.0f}};
    pass.colors[1] = {motion_, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    const bool ssr_targets = graph_built_.ssr;
    if (ssr_targets) {
        pass.color_count = 4;
        pass.colors[2] = {ssr_normals_, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
        pass.colors[3] = {ssr_reflection_, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    }
    pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);

    cmd.push_debug_group("Scene");
    record_batches(cmd, main_set_, BatchPass::Forward, 0);
    if (graph_built_.vgeo_visibility) {
        record_resolve(cmd);
    } else {
        record_virtual(cmd, VirtualGeometry::kSetMain1, BatchPass::Forward, 0);
        if (graph_built_.occlusion) record_virtual(cmd, VirtualGeometry::kSetMain2, BatchPass::Forward, 0);
    }
    cmd.pop_debug_group();
    if (graph_built_.terrain) {
        const Environment& env = lighting_environment();
        const bool ssao = graph_built_.ssao && ssao_params_;
        TerrainRenderer::LightingBindings lb;
        lb.irradiance = env.irradiance_cube();
        lb.prefiltered = env.prefiltered_cube();
        lb.brdf_lut = env.brdf_lut();
        lb.shadow_map = shadow_map_;
        lb.ssao = ssao ? ssao_blurred_ : white_linear_;
        lb.ssao_depth = ssao_depth_.valid() ? ssao_depth_ : white_linear_;
        lb.fog = fog_volume_texture();
        lb.contact = graph_built_.contact && contact_shadows_.valid() ? contact_shadows_ : white_linear_;
        lb.cloud_shadow = cloud_shadow_texture();
        lb.linear_clamp = linear_clamp_;
        lb.shadow = shadow_sampler_;
        lb.data = data_sampler_;
        lb.probes = probe_lighting();
        lb.probe_cubes = probes_.reflection_cubes();
        lb.probe_atlas = probe_irradiance_texture();
        lb.local_shadows = local_shadow_alloc_;
        lb.local_shadow_map = local_shadow_map_;
        lb.lightmap_irradiance = lightmap_pages_.valid() ? lightmap_pages_.irradiance : dummy_lightmap_;
        lb.lightmap_direction = lightmap_pages_.valid() ? lightmap_pages_.direction : dummy_lightmap_;
        terrain_.record_forward(cmd, frame_alloc_, lb, ssr_targets);
        for (TerrainRenderer& t : more_terrains_) t.record_forward(cmd, frame_alloc_, lb, ssr_targets);
    }
    if (graph_built_.vegetation) {
        const Environment& env = lighting_environment();
        const bool ssao = graph_built_.ssao && ssao_params_;
        VegetationRenderer::LightingBindings lb;
        lb.irradiance = env.irradiance_cube();
        lb.prefiltered = env.prefiltered_cube();
        lb.brdf_lut = env.brdf_lut();
        lb.shadow_map = shadow_map_;
        lb.ssao = ssao ? ssao_blurred_ : white_linear_;
        lb.ssao_depth = ssao_depth_.valid() ? ssao_depth_ : white_linear_;
        lb.fog = fog_volume_texture();
        lb.contact = graph_built_.contact && contact_shadows_.valid() ? contact_shadows_ : white_linear_;
        lb.cloud_shadow = cloud_shadow_texture();
        lb.linear_clamp = linear_clamp_;
        lb.shadow = shadow_sampler_;
        lb.data = data_sampler_;
        lb.probes = probe_lighting();
        lb.probe_cubes = probes_.reflection_cubes();
        lb.probe_atlas = probe_irradiance_texture();
        lb.local_shadows = local_shadow_alloc_;
        lb.local_shadow_map = local_shadow_map_;
        lb.lightmap_irradiance = lightmap_pages_.valid() ? lightmap_pages_.irradiance : dummy_lightmap_;
        lb.lightmap_direction = lightmap_pages_.valid() ? lightmap_pages_.direction : dummy_lightmap_;
        vegetation_.record_forward(cmd, frame_alloc_, lb, ssr_targets, terrain_);
    }

    // Background after opaque geometry: only pixels still at the far plane.
    cmd.push_debug_group("Sky");
    if (graph_built_.atmosphere && atmosphere_alloc_) {
        cmd.set_pipeline(ssr_targets ? atmosphere_.sky_ssr_pipeline() : atmosphere_.sky_pipeline());
        cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
        cmd.set_uniform_buffer(1, atmosphere_alloc_.buffer, atmosphere_alloc_.offset);
        cmd.set_texture(0, sky_view_lut_);
        cmd.set_texture(1, atmosphere_.transmittance_lut());
        cmd.set_texture(2, environment_.environment_cube());
        cmd.set_texture(3, fog_volume_texture());
        cmd.set_texture(4, graph_built_.clouds && clouds_.active() ? clouds_.current() : clouds_.dummy_clouds());
    } else {
        cmd.set_pipeline(ssr_targets ? sky_ssr_pipeline_ : sky_pipeline_);
        cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
        cmd.set_texture(0, environment_.environment_cube());
        cmd.set_texture(1, fog_volume_texture());
    }
    cmd.set_sampler(0, linear_clamp_);
    cmd.draw(3);
    cmd.pop_debug_group();

    if (test_triangle_ && models_.empty() && !graph_built_.terrain && !graph_built_.ocean && !graph_built_.water && triangle_buffer_.valid() && !ssr_targets) {
        cmd.set_pipeline(triangle_pipeline_);
        cmd.set_vertex_buffer(0, triangle_buffer_);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

void Renderer::record_fluid(rhi::CommandList& cmd) {
    if (!fluid_.visible()) return;
    ENGINE_PROFILE_SCOPE("Record fluid");
    const Environment& env = lighting_environment();
    FluidRenderer::LightingBindings lb;
    lb.irradiance = env.irradiance_cube();
    lb.prefiltered = env.prefiltered_cube();
    lb.shadow_map = shadow_map_;
    lb.fog = fog_volume_texture();
    lb.cloud_shadow = cloud_shadow_texture();
    lb.linear_clamp = linear_clamp_;
    lb.shadow = shadow_sampler_;
    lb.probes = probe_lighting();
    lb.probe_atlas = probes_.atlas();
    const bool ssr = graph_built_.ssr;
    fluid_.record_composite(cmd, frame_alloc_, lb, hdr_color_, motion_, depth_, ssr ? ssr_normals_ : rhi::TextureHandle{},
                            ssr ? ssr_reflection_ : rhi::TextureHandle{}, fluid_smoothed_, fluid_thickness_,
                            fluid_motion_, fluid_copy_color_, fluid_copy_depth_, kTimingFluid);
}

void Renderer::record_ocean(rhi::CommandList& cmd) {
    if (!ocean_.active() || (ocean_.visible_nodes() == 0 && !ocean_.camera_underwater())) return;
    ENGINE_PROFILE_SCOPE("Record ocean");
    rhi::RenderPassDesc pass;
    pass.label = "Ocean";
    pass.timing_slot = kTimingOcean;
    pass.color_count = 2;
    pass.colors[0] = {hdr_color_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    pass.colors[1] = {motion_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    const bool ssr_targets = graph_built_.ssr;
    if (ssr_targets) {
        pass.color_count = 4;
        pass.colors[2] = {ssr_normals_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
        pass.colors[3] = {ssr_reflection_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    }
    pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    const Environment& env = lighting_environment();
    const bool ssao = graph_built_.ssao && ssao_params_;
    OceanRenderer::LightingBindings lb;
    lb.irradiance = env.irradiance_cube();
    lb.prefiltered = env.prefiltered_cube();
    lb.brdf_lut = env.brdf_lut();
    lb.shadow_map = shadow_map_;
    lb.ssao = ssao ? ssao_blurred_ : white_linear_;
    lb.ssao_depth = ssao_depth_.valid() ? ssao_depth_ : white_linear_;
    lb.fog = fog_volume_texture();
    lb.contact = graph_built_.contact && contact_shadows_.valid() ? contact_shadows_ : white_linear_;
    lb.cloud_shadow = cloud_shadow_texture();
    lb.linear_clamp = linear_clamp_;
    lb.shadow = shadow_sampler_;
    lb.data = data_sampler_;
    lb.probes = probe_lighting();
    lb.probe_atlas = probes_.atlas();
    ocean_.record_draw(cmd, frame_alloc_, lb, ocean_refraction_color_, ocean_refraction_depth_, ssr_targets);
    cmd.end_render_pass();
}

void Renderer::record_water(rhi::CommandList& cmd) {
    if (!water_.needs_refraction()) return;  // nothing visible and the camera above the water
    ENGINE_PROFILE_SCOPE("Record terrain water");
    rhi::RenderPassDesc pass;
    pass.label = "Terrain water";
    pass.timing_slot = kTimingWater;
    pass.color_count = 2;
    pass.colors[0] = {hdr_color_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    pass.colors[1] = {motion_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    const bool ssr_targets = graph_built_.ssr;
    if (ssr_targets) {
        pass.color_count = 4;
        pass.colors[2] = {ssr_normals_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
        pass.colors[3] = {ssr_reflection_, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    }
    pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    const Environment& env = lighting_environment();
    const bool ssao = graph_built_.ssao && ssao_params_;
    WaterRenderer::LightingBindings lb;
    lb.irradiance = env.irradiance_cube();
    lb.prefiltered = env.prefiltered_cube();
    lb.brdf_lut = env.brdf_lut();
    lb.shadow_map = shadow_map_;
    lb.ssao = ssao ? ssao_blurred_ : white_linear_;
    lb.ssao_depth = ssao_depth_.valid() ? ssao_depth_ : white_linear_;
    lb.fog = fog_volume_texture();
    lb.contact = graph_built_.contact && contact_shadows_.valid() ? contact_shadows_ : white_linear_;
    lb.cloud_shadow = cloud_shadow_texture();
    lb.linear_clamp = linear_clamp_;
    lb.shadow = shadow_sampler_;
    lb.data = data_sampler_;
    lb.probes = probe_lighting();
    lb.probe_atlas = probes_.atlas();
    water_.record_draw(cmd, frame_alloc_, lb, ocean_refraction_color_, ocean_refraction_depth_, ssr_targets);
    cmd.end_render_pass();
}

void Renderer::fullscreen_pass(rhi::CommandList& cmd, rhi::TextureHandle target, rhi::LoadOp load,
                               std::string_view label, std::uint32_t timing_slot) {
    rhi::RenderPassDesc pass;
    pass.label = label;
    pass.timing_slot = timing_slot;
    pass.color_count = 1;
    pass.colors[0] = {target, load, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
}

void Renderer::record_taa(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record TAA");
    const float exposure = std::exp2(exposure_ev());
    const rhi::TextureHandle out = taa_history_[taa_index_];
    // Before the first frame the other history holds nothing; the shader ignores it then
    // (jitter.z = 0).
    const rhi::TextureHandle previous = taa_history_[1 - taa_index_];
    gpu::TaaParams tp;
    tp.jitter = glm::vec4(jitter_pixels_, history_valid_ ? 1.0f : 0.0f, settings_.taa_min_weight);
    const float w = static_cast<float>(render_width_), h = static_cast<float>(render_height_);
    tp.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    const float ow = static_cast<float>(output_width_), oh = static_cast<float>(output_height_);
    tp.output = glm::vec4(ow, oh, 1.0f / ow, 1.0f / oh);
    tp.params = glm::vec4(settings_.taa_max_weight, settings_.taa_clip_gamma, settings_.taa_anti_flicker, exposure);
    tp.exposure = glm::vec4(graph_built_.auto_exposure ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
    const UniformRing::Allocation params = uniforms_.push(tp);
    fullscreen_pass(cmd, out, rhi::LoadOp::DontCare, "TAA", kTimingResolve);
    if (params) {
        cmd.set_pipeline(render_width_ == output_width_ ? taa_pipeline_ : taa_upsample_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_texture(0, hdr_color_);
        cmd.set_texture(1, previous);
        cmd.set_texture(2, motion_);
        cmd.set_texture(3, depth_);
        cmd.set_texture(4, graph_built_.particles && particle_reactive_.valid() ? particle_reactive_
                                                                                 : particles_.black_texture());
        cmd.set_sampler(0, linear_clamp_);
        cmd.set_storage_buffer(8, auto_exposure_.state(), 0);
        cmd.draw(3);
    }
    cmd.end_render_pass();
    taa_index_ ^= 1u;
    history_valid_ = true;
}

void Renderer::record_exposure(rhi::CommandList& cmd) {
    // The upscaler's exposure input is the tone mapper's exposure (1x1 texture, written on
    // the GPU so it never needs a CPU upload in the frame loop).
    gpu::TonemapParams ep{};
    ep.values = glm::vec4(std::exp2(exposure_ev()), 0.0f, 0.0f, 0.0f);
    ep.bloom.w = graph_built_.auto_exposure ? 1.0f : 0.0f;  // last frame's adaptation (metered after the upscaler)
    const UniformRing::Allocation params = uniforms_.push(ep);
    fullscreen_pass(cmd, exposure_texture_, rhi::LoadOp::DontCare, "Exposure", rhi::kNoTiming);
    if (params) {
        cmd.set_pipeline(exposure_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_storage_buffer(8, auto_exposure_.state(), 0);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

void Renderer::record_upscale(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record upscale");
    rhi::UpscaleParams up;
    up.color = hdr_color_;
    up.depth = depth_;
    up.motion = motion_;
    up.exposure = exposure_texture_;
    up.output = upscaled_;
    up.jitter_x = jitter_pixels_.x;
    up.jitter_y = jitter_pixels_.y;
    up.motion_scale_x = static_cast<float>(render_width_);  // motion is in UV units
    up.motion_scale_y = static_cast<float>(render_height_);
    up.reset = !history_valid_;
    cmd.upscale(upscaler_, up);
    history_valid_ = true;
}

void Renderer::record_bloom_down(rhi::CommandList& cmd, std::uint32_t i) {
    const std::uint32_t levels = bloom_level_count_;
    const bool first = i == 0;
    const rhi::TextureHandle src = first ? resolved_ : bloom_levels_[i - 1];
    const float sw = static_cast<float>(first ? resolved_width_ : bloom_width_[i - 1]);
    const float sh = static_cast<float>(first ? resolved_height_ : bloom_height_[i - 1]);
    const UniformRing::Allocation params =
        uniforms_.push(gpu::BloomParams{glm::vec4(1.0f / sw, 1.0f / sh, 1.0f, first ? 1.0f : 0.0f)});
    // The upscaler's work cannot be timed itself (see rhi::UpscaleParams): the first pass
    // that reads its output carries the resolve slot, so "upscale" = MetalFX + this pass.
    std::uint32_t slot = levels == 1 ? kTimingBloom : rhi::kNoTiming;
    if (first && aa_mode_ == AaMode::Upscaler) slot = kTimingResolve;
    fullscreen_pass(cmd, bloom_levels_[i], rhi::LoadOp::DontCare, "Bloom downsample", slot);
    if (params) {
        cmd.set_pipeline(bloom_down_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_texture(0, src);
        cmd.set_sampler(0, linear_clamp_);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

void Renderer::record_bloom_up(rhi::CommandList& cmd, std::uint32_t i) {
    const float sw = static_cast<float>(bloom_width_[i + 1]), sh = static_cast<float>(bloom_height_[i + 1]);
    const UniformRing::Allocation params = uniforms_.push(gpu::BloomParams{glm::vec4(1.0f / sw, 1.0f / sh, 1.0f, 0.0f)});
    fullscreen_pass(cmd, bloom_levels_[i], rhi::LoadOp::Load, "Bloom upsample", i == 0 ? kTimingBloom : rhi::kNoTiming);
    if (params) {
        cmd.set_pipeline(bloom_up_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_texture(0, bloom_levels_[i + 1]);
        cmd.set_sampler(0, linear_clamp_);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

void Renderer::record_output_pass(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record output");
    const rhi::TextureHandle backbuffer = graph_.texture(rg_backbuffer_);
    rhi::RenderPassDesc pass;
    pass.label = "Tone mapping + overlay";
    pass.timing_slot = kTimingOutput;
    pass.color_count = 1;
    pass.colors[0] = {backbuffer, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    const PixelRect vp = applied_viewport_;
    if (vp.active) {
        // Editor: the game fills a rectangle; the rest of the window is the UI's background.
        auto linear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
        pass.colors[0].load = rhi::LoadOp::Clear;
        pass.colors[0].clear = {linear(background_.r), linear(background_.g), linear(background_.b), 1.0f};
    }
    cmd.begin_render_pass(pass);
    if (vp.active) {
        cmd.set_viewport({static_cast<float>(vp.x), static_cast<float>(vp.y), static_cast<float>(vp.w),
                          static_cast<float>(vp.h), 0.0f, 1.0f});
        cmd.set_scissor({static_cast<std::int32_t>(vp.x), static_cast<std::int32_t>(vp.y), vp.w, vp.h});
    }
    const bool bloom = graph_built_.bloom;
    gpu::TonemapParams tp;
    tp.values = glm::vec4(std::exp2(exposure_ev()), settings_.punchy_look ? 1.0f : 0.0f,
                          settings_.nan_check ? 1.0f : 0.0f, aa_mode_ != AaMode::Off ? settings_.sharpen : 0.0f);
    tp.bloom = glm::vec4(settings_.bloom_intensity, bloom ? 1.0f / static_cast<float>(bloom_level_count_) : 0.0f,
                         bloom ? 1.0f : 0.0f, graph_built_.auto_exposure ? 1.0f : 0.0f);
    tp.texel = glm::vec4(1.0f / static_cast<float>(resolved_width_), 1.0f / static_cast<float>(resolved_height_),
                         1.0f / static_cast<float>(output_width_), 1.0f / static_cast<float>(output_height_));
    const UniformRing::Allocation params = uniforms_.push(tp);
    if (params && resolved_.valid() && !game_hidden_) {
        cmd.set_pipeline(tonemap_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_texture(0, resolved_);
        cmd.set_texture(1, bloom ? bloom_levels_[0] : white_linear_);
        cmd.set_sampler(0, linear_clamp_);
        cmd.set_storage_buffer(8, auto_exposure_.state(), 0);
        cmd.draw(3);
    }
    // Physics view lines over the tone-mapped image, under the overlay. The resolved image is
    // unjittered, so the lines use the unjittered view-projection.
    if (!game_hidden_) debug_lines_.record(cmd, uniforms_, frame_.unjittered_view_proj, output_width_, output_height_, depth_,
                        render_width_, render_height_, graph_built_.lines_depth,
                        settings_.physics_line_width * content_scale_);
    if (vp.active) {
        // The UI is laid out over the whole window.
        cmd.set_viewport({0.0f, 0.0f, static_cast<float>(device_->swapchain_width()),
                          static_cast<float>(device_->swapchain_height()), 0.0f, 1.0f});
        cmd.set_scissor({0, 0, device_->swapchain_width(), device_->swapchain_height()});
    }
    overlay_.record(cmd);
    cmd.end_render_pass();
}

}  // namespace engine

namespace engine {

void Renderer::prepare_fog() {
    if (!graph_built_.fog) return;
    gpu::FogData d{};
    const glm::mat4 view_proj = unjittered_proj_ * view_.view;
    d.inv_view_proj = glm::inverse(view_proj);
    d.prev_view_proj = frame_.prev_unjittered_view_proj;
    d.view = view_.view;
    d.prev_view = fog_history_valid_ ? prev_view_ : view_.view;
    const glm::uvec3 g = fog_volume_.grid();
    d.grid = glm::vec4(static_cast<float>(g.x), static_cast<float>(g.y), static_cast<float>(g.z),
                       static_cast<float>(frame_counter_ & 0xFFFF));
    const float near = frame_.fog_params.y, far = frame_.fog_params.z;
    // History weight: 10% of the new sample per frame (~10 frames of accumulation).
    d.depth = glm::vec4(near, far, std::log(far / near), fog_history_valid_ ? 0.1f : 0.0f);
    // The weather's fog (README "Weather") adds to the scene's, with the scene's height profile, or
    // a 170 m scale height above y = 0 when the scene has no fog of its own.
    const bool own_fog = fog_.density > 0.0f;
    d.medium = glm::vec4(settings_.fog_density + std::max(weather_.fog_density, 0.0f), settings_.fog_anisotropy,
                         own_fog ? fog_.height_falloff : 0.006f, own_fog ? fog_.height : 0.0f);
    d.albedo = glm::vec4(fog_.albedo, fog_.ambient);
    // Sample position within the froxel: a different depth every frame (Halton base 3 over
    // 16 frames), the cell centre across, so accumulation integrates each slice.
    float h = 0.0f, f = 1.0f / 3.0f;
    for (std::uint32_t i = static_cast<std::uint32_t>(frame_counter_ % 16) + 1; i > 0; i /= 3, f /= 3.0f) {
        h += f * static_cast<float>(i % 3);
    }
    d.jitter = glm::vec4(0.5f, 0.5f, h, atmosphere_mode_ ? 1.0f : 0.0f);
    if (atmosphere_mode_) {
        const atmosphere::Parameters& p = atmosphere_.parameters();
        d.atmosphere = glm::vec4(p.rayleigh_scattering * 1e-3f, p.mie_scattering * 1e-3f);  // 1/km -> 1/m
    }
    fog_volume_.prepare(uniforms_, d);
}

}  // namespace engine

namespace engine {

void Renderer::prepare_ssr() {
    if (!graph_built_.ssr) return;
    gpu::SsrParams p{};
    const float w = static_cast<float>(ssr_.width()), h = static_cast<float>(ssr_.height());
    p.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    // Max distance: the scene's size (a ray longer than that leaves it anyway).
    p.params = glm::vec4(settings_.ssr_max_roughness, settings_.ssr_thickness,
                         std::max(settings_.shadow_distance, 5.0f), settings_.ssr_intensity);
    // History weight: 15% of the new frame (the clamp handles motion).
    p.frame = glm::vec4(static_cast<float>(frame_counter_ % 1024), ssr_history_valid_ ? 1.0f : 0.0f,
                        view_.near_plane, 0.15f);
    p.hiz = glm::vec4(static_cast<float>(ssr_.hiz_mips()), 64.0f, static_cast<float>(render_width_),
                      static_cast<float>(render_height_));
    ssr_.prepare(uniforms_, p);
}

}  // namespace engine

namespace engine {

bool Renderer::auto_exposure_on() const {
    switch (exposure_control_.auto_override) {
        case exposure::AutoOverride::On: return true;
        case exposure::AutoOverride::Off: return false;
        case exposure::AutoOverride::Scene: break;
    }
    return settings_.auto_exposure;  // the scene's setting, or the overlay's
}

void Renderer::prepare_auto_exposure() {
    AutoExposure::FrameInputs in;
    const bool on = graph_built_.auto_exposure;
    in.desc.enabled = on;
    in.desc.min_ev = settings_.auto_exposure_min_ev;
    in.desc.max_ev = settings_.auto_exposure_max_ev;
    in.desc.speed_up = settings_.auto_exposure_speed_up;
    in.desc.speed_down = settings_.auto_exposure_speed_down;
    in.desc.target = settings_.auto_exposure_target;
    in.fixed_ev = exposure_ev();
    in.dt = frame_dt_;
    // Jump to the target at the scene's start and when switched on; adapt from then on.
    in.reset = exposure_reset_ || !auto_exposure_was_on_;
    in.frame_index = warming_up_ ? 0u : device_->frame_index();
    in.input_width = resolved_width_;
    in.input_height = resolved_height_;
    auto_exposure_.prepare(uniforms_, in);
    if (on && in.desc.enabled) {
        exposure_reset_ = false;
        auto_exposure_was_on_ = true;
    } else if (!on) {
        auto_exposure_was_on_ = false;
    }
    const exposure::ExposureFeedback& fb = auto_exposure_.feedback();
    settings_.auto_exposure_measured = fb.valid;
    settings_.auto_exposure_adaptation = fb.adaptation_ev;
    settings_.auto_exposure_metered = fb.metered;
    if (exposure_control_.feedback != nullptr) *exposure_control_.feedback = fb;
}

}  // namespace engine
