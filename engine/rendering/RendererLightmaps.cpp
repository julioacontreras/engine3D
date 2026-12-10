// Baked lightmaps at run time (Phase 10b; README "Baked lightmaps"): the bake's pages upload with the
// scene (two texture arrays), and every frame each lightmapped instance gets its page and UV
// transform in its InstanceData; the forward pass samples them (pbr.slang).

#include <bit>
#include <cstring>

#include "assets/LightmapFile.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/LightmapBake.h"
#include "rendering/LightmapDenoiser.h"
#include "rendering/Renderer.h"
#include "simulation/TerrainHeightfield.h"

namespace engine {

bool Renderer::create_lightmap_defaults() {
    // Bakes store BC6H pages; the loader decodes them where the GPU cannot sample BC6H.
    lightmap::set_bc6h_supported(device_->supports_format(rhi::Format::BC6HUfloat));
    rhi::TextureDesc td;
    td.type = rhi::TextureType::Texture2DArray;
    td.format = rhi::Format::RGBA8Unorm;
    td.usage = rhi::TextureUsage::Sampled;
    td.debug_name = "Lightmap (none)";
    const std::uint32_t zero = 0;
    const rhi::TextureMipData mip{&zero, 0};
    dummy_lightmap_ = device_->create_texture(td, std::span(&mip, 1));
    const std::array<float, 4> uv{};
    rhi::BufferDesc bd;
    bd.size = sizeof(uv);
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Lightmap UVs (none)";
    dummy_uv2_ = device_->create_buffer(bd, uv.data());
    return dummy_lightmap_.valid() && dummy_uv2_.valid();
}

bool Renderer::denoise_lightmap_page(std::span<const lightmap::Texel> gbuffer, std::uint32_t size,
                                     std::span<lightmap::FilterTexel> texels, double* gpu_ms) {
    if (!lightmap_denoiser_) {
        lightmap_denoiser_ = std::make_shared<LightmapDenoiser>();
        if (!lightmap_denoiser_->init(*device_, pipelines_)) {
            ENGINE_LOG_WARN("Lightmap bake: the GPU denoiser is unavailable; denoising on the CPU");
        }
    }
    return lightmap_denoiser_->ready() && lightmap_denoiser_->filter(gbuffer, size, texels, gpu_ms);
}

void Renderer::shutdown_lightmap_denoiser() {
    if (lightmap_denoiser_) lightmap_denoiser_->shutdown();
    lightmap_denoiser_.reset();
}

void Renderer::destroy_lightmap_pages(LightmapPages& pages) {
    if (pages.irradiance.valid()) device_->destroy(pages.irradiance);
    if (pages.direction.valid()) device_->destroy(pages.direction);
    pages = LightmapPages{};
}

void Renderer::begin_lightmap_upload(const RenderLightmaps& lm) {
    const bool wanted = lm.enabled && lm.bundle != nullptr && lm.bundle->size > 0 && lm.bundle->layers > 0;
    // Already committed or already uploading: nothing new.
    if (wanted && lightmap_pages_.valid() && lightmap_pages_.version == lm.version) {
        destroy_lightmap_pages(staged_lightmap_pages_);
        return;
    }
    if (wanted && staged_lightmap_pages_.valid() && staged_lightmap_pages_.version == lm.version) return;
    destroy_lightmap_pages(staged_lightmap_pages_);
    if (!wanted) return;
    const lightmap::LightmapBundle& b = *lm.bundle;
    rhi::TextureDesc td;
    td.type = rhi::TextureType::Texture2DArray;
    td.width = td.height = b.size;
    td.array_layers = b.layers;
    td.usage = rhi::TextureUsage::Sampled;
    // BC6H pages when the bake has them (the loader decoded them to RGB9E5 if this GPU lacks BC6H).
    const rhi::Format irr_format = b.bc6h ? rhi::Format::BC6HUfloat : rhi::Format::RGB9E5Float;
    td.format = irr_format;
    td.debug_name = "Lightmap irradiance";
    LightmapPages& p = staged_lightmap_pages_;
    p.irradiance = device_->create_texture(td);
    td.format = rhi::Format::RGBA8Unorm;
    td.debug_name = "Lightmap direction";
    p.direction = device_->create_texture(td);
    if (!p.valid()) {
        ENGINE_LOG_ERROR("Lightmaps: {} page(s) of {} x {} could not be created; the scene is lit without its bake",
                         b.layers, b.size, b.size);
        destroy_lightmap_pages(p);
        return;
    }
    p.size = b.size;
    p.layers = b.layers;
    p.version = lm.version;
    p.bundle = lm.bundle;
    const std::uint32_t owner = next_owner_++;
    const std::size_t layer_texels = std::size_t{b.size} * b.size;
    const std::size_t irr_layer_bytes = rhi::texture_level_bytes(irr_format, b.size, b.size);
    for (std::uint32_t l = 0; l < b.layers; ++l) {
        const void* irr = b.bc6h ? static_cast<const void*>(b.irradiance_bc6h.data() + irr_layer_bytes * l)
                                 : static_cast<const void*>(b.irradiance.data() + layer_texels * l);
        const void* dir = b.direction.data() + layer_texels * l;
        uploads_.enqueue_texture(owner, p.irradiance, irr_format, b.size, b.size, std::span(&irr, 1), l);
        uploads_.enqueue_texture(owner, p.direction, rhi::Format::RGBA8Unorm, b.size, b.size, std::span(&dir, 1), l);
    }
    ENGINE_LOG_INFO("Lightmaps: uploading {} page(s) of {} x {} ({:.1f} MB: irradiance {} {:.1f} MB), {} instances, {} mode",
                    b.layers, b.size, b.size,
                    static_cast<double>((irr_layer_bytes + layer_texels * 4) * b.layers) / (1024.0 * 1024.0),
                    rhi::format_name(irr_format), static_cast<double>(irr_layer_bytes * b.layers) / (1024.0 * 1024.0),
                    b.instances.size(), lightmap::mode_name(b.mode));
}

void Renderer::commit_lightmaps(const RenderLightmaps& lm) {
    lightmap_settings_ = lm.settings;
    const bool wanted = lm.enabled && lm.bundle != nullptr;
    if (staged_lightmap_pages_.valid()) {
        destroy_lightmap_pages(lightmap_pages_);  // frames in flight keep the old ones alive (RHI)
        lightmap_pages_ = std::move(staged_lightmap_pages_);
        staged_lightmap_pages_ = LightmapPages{};
    } else if (!wanted || lightmap_pages_.version != lm.version) {
        destroy_lightmap_pages(lightmap_pages_);
    }
    warned_lightmap_hash_ = false;
    const lightmap::LightmapBundle* b = lightmap_pages_.bundle.get();
    // The main terrain (README "Baked lightmaps", terrain): the record whose placement and heights
    // are the committed terrain's (it was moved or edited since the bake otherwise).
    terrain_lightmap_ = -1;
    if (b != nullptr && lightmap_pages_.valid() && terrain_.heights() != nullptr) {
        const terrain::TerrainHeightfield& h = *terrain_.heights();
        const std::uint64_t signature = lightmap::terrain_signature(h);
        for (std::size_t i = 0; i < b->terrains.size(); ++i) {
            const lightmap::TerrainRecord& t = b->terrains[i];
            const bool placed = glm::all(glm::lessThan(glm::abs(t.origin - terrain_.origin()), glm::vec3(1e-3f))) &&
                                std::abs(t.size - h.size) < 1e-3f && t.samples == h.samples;
            if (placed && t.signature == signature) {
                terrain_lightmap_ = static_cast<std::int32_t>(i);
                ENGINE_LOG_INFO("Lightmaps: the terrain '{}' is lightmapped (page {})", t.entity, t.layer + 1);
                break;
            }
            ENGINE_LOG_WARN("Lightmaps: the bake's terrain '{}' does not match the scene's terrain ({}); the terrain "
                            "is lit by the probes and the sky. Bake the lighting again.",
                            t.entity, placed ? "its heights changed" : "it moved or was resized");
        }
    }
    settings_.lightmap_pages = lightmap_pages_.valid() ? lightmap_pages_.layers : 0;
    settings_.lightmap_size = lightmap_pages_.size;
    settings_.lightmap_records = b != nullptr ? static_cast<std::uint32_t>(b->instances.size()) : 0;
    settings_.lightmap_full = b != nullptr && b->mode == lightmap::Mode::Full;
    settings_.lightmap_probes_baked = b != nullptr && b->probes.valid && lm.settings.bake_probes;
    settings_.lightmap_directional = lm.settings.directional;
    settings_.lightmap_intensity = lm.settings.intensity;
}

void Renderer::pack_lightmap(const FrameInstance& fi, gpu::InstanceData& out) {
    out.lightmap = glm::vec4(0.0f);
    out.lightmap_info = glm::uvec4(0u);
    if (fi.lightmap < 0 || !lightmap_pages_.valid() || !settings_.lightmaps || !lightmap_control_.enabled || warming_up_) return;
    const lightmap::LightmapBundle& b = *lightmap_pages_.bundle;
    if (static_cast<std::size_t>(fi.lightmap) >= b.instances.size() || fi.skinned) return;
    const GpuModel& model = models_[fi.model];
    const lightmap::InstanceRecord& r = b.instances[static_cast<std::size_t>(fi.lightmap)];
    if (!model.uv2_buffer.valid() || model.geometry_hash != r.geometry_hash) {
        if (!warned_lightmap_hash_) {
            warned_lightmap_hash_ = true;
            ENGINE_LOG_WARN("Lightmaps: entity '{}' ({}) has no lightmap UVs matching the bake (the model changed or "
                            "its baked/uv2 file is missing); it is lit by the probes. Bake the lighting again.",
                            r.entity, r.model);
        }
        return;
    }
    out.lightmap = r.scale_offset;
    const std::uint32_t flags = (b.mode == lightmap::Mode::Full ? 1u : 0u) | (settings_.lightmap_directional ? 2u : 0u);
    const float intensity = settings_.lightmap_intensity * lightmap_control_.intensity;
    out.lightmap_info = glm::uvec4(r.layer + 1u, flags, std::bit_cast<std::uint32_t>(intensity), lightmap_pages_.size);
    ++lightmapped_instances_;
}

}  // namespace engine
