#include "runtime/LightBake.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>

#include "assets/AssetManager.h"
#include "assets/GltfLoader.h"
#include "assets/Image.h"
#include "assets/LightmapFile.h"
#include "assets/LightmapUv.h"
#include "core/Log.h"
#include "core/Time.h"
#include "rendering/LightmapBake.h"
#include "rendering/Renderer.h"
#include "runtime/GameSession.h"

namespace engine {
namespace {

struct BakeModel {
    std::shared_ptr<ModelData> data;  // remapped (lightmap UVs applied)
    std::uint64_t geometry_hash = 0;  // before the remap (what the runtime checks)
    lightmap::Uv2Remap remap;
    bool ok = false;
};

float max_scale(const glm::mat4& m) {
    return std::max({glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2]))});
}

}  // namespace

bool bake_lighting(GameSession& session, Renderer& renderer, const std::filesystem::path& game_folder,
                   std::string_view quality_name) {
    const std::int64_t start = Clock::now_ns();
    const lightmap::Quality quality = quality_name == "low"    ? lightmap::Quality::Low
                                      : quality_name == "high" ? lightmap::Quality::High
                                                               : lightmap::Quality::Medium;
    lightmap::LightmapSettings settings;
    if (const lightmap::LightmapSettings* s = session.lightmap_settings()) {
        settings = *s;
    } else {
        ENGINE_LOG_WARN("Lightmap bake: scene {} has no `lightmaps` component; baking with the defaults (add one, "
                        "e.g. {{ \"id\": \"lightmaps\", \"lightmaps\": {{}} }}, so the scene uses the bake)",
                        session.scene_path());
    }
    lightmap::BakeSettings bake = lightmap::bake_settings(quality);
    if (settings.texels_per_unit > 0.0f) bake.texels_per_unit = settings.texels_per_unit;
    if (settings.samples > 0) bake.samples = settings.samples;
    if (settings.bounces > 0) bake.bounces = settings.bounces;
    const std::string folder = session.lightmap_folder();
    ENGINE_LOG_INFO("Lightmap bake of {} into {}: {} quality, {:.1f} texels per metre, {} paths per texel, {} "
                    "bounces, {} mode, pages up to {}",
                    session.scene_path(), folder, quality_name, bake.texels_per_unit, bake.samples, bake.bounces,
                    lightmap::mode_name(settings.mode), bake.max_size);

    // 1. Lightmap UVs per model.
    const std::vector<GameSession::LightmapInstance> instances = session.lightmap_instances();
    if (instances.empty()) {
        ENGINE_LOG_ERROR("Lightmap bake: the scene has no static whole-model instance to lightmap");
        return false;
    }
    std::map<std::string, BakeModel> models;
    for (const GameSession::LightmapInstance& inst : instances) {
        if (models.contains(inst.model)) continue;
        BakeModel& m = models[inst.model];
        const std::int64_t t0 = Clock::now_ns();
        GltfLoadOptions options;
        options.load_textures = false;
        options.generate_lods = false;
        auto data = std::make_shared<ModelData>();
        std::string error;
        std::filesystem::path path;
        if (!resolve_game_path(game_folder, inst.model, path, error) || !load_gltf_model(path, options, *data, error)) {
            ENGINE_LOG_ERROR("Lightmap bake: {}: {}", inst.model, error);
            continue;
        }
        m.geometry_hash = data->geometry_hash;
        bool have = false;
        if (data->uv2_source == ModelData::Uv2Source::FileTexcoord1) {
            const double area = lightmap::static_surface_area(*data);
            const auto res = static_cast<std::uint32_t>(std::clamp(
                std::sqrt(area * bake.texels_per_unit * bake.texels_per_unit / 0.6), 32.0, static_cast<double>(bake.max_size)));
            have = lightmap::uv2_from_model(*data, res, m.remap, error);
            if (have) ENGINE_LOG_INFO("Lightmap bake: {} uses its own lightmap UVs (TEXCOORD_1), {} texels", inst.model, res);
            else ENGINE_LOG_INFO("Lightmap bake: {}: TEXCOORD_1 not usable ({}); generating UVs", inst.model, error);
        }
        if (!have) {
            lightmap::Uv2Options uo;
            uo.texels_per_unit = bake.texels_per_unit;
            uo.max_resolution = bake.max_size;
            have = lightmap::generate_uv2(*data, uo, m.remap, error);
            if (!have) {
                ENGINE_LOG_ERROR("Lightmap bake: {}: {}", inst.model, error);
                continue;
            }
            ENGINE_LOG_INFO("Lightmap bake: {} charted by xatlas in {:.1f} s: {} x {} texels at {:.2f} per unit",
                            inst.model, ns_to_seconds(Clock::now_ns() - t0), m.remap.resolution, m.remap.resolution,
                            m.remap.texels_per_unit);
        }
        if (!lightmap::write_uv2_file(lightmap::uv2_file_path(game_folder, inst.model), m.remap, error) ||
            !lightmap::apply_uv2(*data, m.remap, error)) {
            ENGINE_LOG_ERROR("Lightmap bake: {}: {}", inst.model, error);
            continue;
        }
        m.data = std::move(data);
        m.ok = true;
    }

    // 2. Rects and pages.
    struct Placed {
        const GameSession::LightmapInstance* inst = nullptr;
        const BakeModel* model = nullptr;
        float scale = 1.0f;
    };
    std::vector<Placed> placed;
    std::vector<lightmap::PackRect> rects;
    for (const GameSession::LightmapInstance& inst : instances) {
        const auto it = models.find(inst.model);
        if (it == models.end() || !it->second.ok) continue;
        const float s = max_scale(inst.world);
        const auto side = static_cast<std::uint32_t>(
            std::clamp(std::ceil(static_cast<float>(it->second.remap.resolution) * s), 8.0f, static_cast<float>(bake.max_size)));
        placed.push_back({&inst, &it->second, s});
        rects.push_back({side, side});
    }
    if (placed.empty()) {
        ENGINE_LOG_ERROR("Lightmap bake: no model could be lightmapped");
        return false;
    }
    std::uint32_t page_size = 0, layers = 0;
    lightmap::pack_rects(rects, bake.max_size, page_size, layers);
    ENGINE_LOG_INFO("Lightmap bake: {} instances of {} models in {} page(s) of {} x {}", placed.size(), models.size(),
                    layers, page_size, page_size);

    lightmap::LightmapBundle bundle;
    bundle.mode = settings.mode;
    bundle.size = page_size;
    bundle.layers = layers;
    const std::size_t page_texels = std::size_t{page_size} * page_size;
    bundle.irradiance.assign(page_texels * layers, 0u);
    bundle.direction.assign(page_texels * layers, 0u);
    const float fs = static_cast<float>(page_size);
    for (std::size_t i = 0; i < placed.size(); ++i) {
        const lightmap::PackRect& r = rects[i];
        lightmap::InstanceRecord rec;
        rec.entity = placed[i].inst->entity;
        rec.model = placed[i].inst->model;
        rec.geometry_hash = placed[i].model->geometry_hash;
        rec.world = placed[i].inst->world;
        rec.layer = r.layer;
        rec.scale_offset = glm::vec4(static_cast<float>(r.width) / fs, static_cast<float>(r.height) / fs,
                                     static_cast<float>(r.x) / fs, static_cast<float>(r.y) / fs);
        bundle.instances.push_back(std::move(rec));
    }

    // 3. Pages.
    std::string error_unused;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        std::vector<lightmap::Texel> gbuffer(page_texels);
        for (std::size_t i = 0; i < placed.size(); ++i) {
            if (bundle.instances[i].layer != layer) continue;
            const BakeModel& m = *placed[i].model;
            const float wanted = static_cast<float>(m.remap.resolution) * placed[i].scale;
            const float texels_per_metre = m.remap.texels_per_unit * placed[i].scale *
                                           (wanted > 0.0f ? static_cast<float>(rects[i].width) / wanted : 1.0f);
            lightmap::rasterize_instance(*m.data, placed[i].inst->world, bundle.instances[i].scale_offset, page_size,
                                         1.0f / std::max(texels_per_metre, 1e-3f), static_cast<std::uint32_t>(i),
                                         gbuffer);
        }
        std::vector<std::uint32_t> index;
        std::vector<lightmap::Texel> compact;
        for (std::size_t t = 0; t < page_texels; ++t) {
            if (gbuffer[t].position.w == 0.0f) continue;
            index.push_back(static_cast<std::uint32_t>(t));
            compact.push_back(gbuffer[t]);
        }
        ENGINE_LOG_INFO("Lightmap bake: page {} of {}: {} texels on surfaces ({:.0f}%)", layer + 1, layers,
                        compact.size(), 100.0 * static_cast<double>(compact.size()) / static_cast<double>(page_texels));
        std::vector<lightmap::Accumulated> sums;
        if (!renderer.bake_lightmap_texels(compact, bake, settings.mode == lightmap::Mode::Full, sums)) return false;
        std::vector<lightmap::Accumulated> page_sums(page_texels);
        for (std::size_t k = 0; k < index.size(); ++k) page_sums[index[k]] = sums[k];
        std::vector<lightmap::Resolved> resolved(page_texels);
        const std::int64_t t0 = Clock::now_ns();
        lightmap::resolve_page(gbuffer, page_sums, page_size, resolved);
        lightmap::encode_page(resolved, std::span(bundle.irradiance).subspan(page_texels * layer, page_texels),
                              std::span(bundle.direction).subspan(page_texels * layer, page_texels));
        ENGINE_LOG_INFO("Lightmap bake: page {} denoised and dilated in {:.1f} s", layer + 1,
                        ns_to_seconds(Clock::now_ns() - t0));
        if (const char* preview = std::getenv("ENGINE_LIGHTMAP_PREVIEW"); preview != nullptr && preview[0] == '1') {
            // Development aid: the page as a PNG next to the bake (irradiance / (1 + irradiance), sRGB-ish).
            std::vector<std::uint8_t> rgba(page_texels * 4);
            for (std::size_t t = 0; t < page_texels; ++t) {
                const glm::vec3 c = resolved[t].irradiance * 4.0f;
                for (int k = 0; k < 3; ++k) {
                    rgba[t * 4 + static_cast<std::size_t>(k)] =
                        static_cast<std::uint8_t>(std::lround(255.0f * std::pow(c[k] / (1.0f + c[k]), 1.0f / 2.2f)));
                }
                rgba[t * 4 + 3] = resolved[t].valid ? 255 : 0;
            }
            std::filesystem::create_directories(game_folder / folder);
            write_png_rgba8(game_folder / folder / std::format("preview_{}.png", layer), page_size, page_size, rgba.data(),
                            std::size_t{page_size} * 4, error_unused);
        }
    }

    // 4. Probes.
    if (settings.bake_probes) {
        if (renderer.read_probe_volume(bundle.probes)) {
            ENGINE_LOG_INFO("Lightmap bake: probe volume stored ({} x {} x {} probes after {} sweeps)",
                            bundle.probes.counts.x, bundle.probes.counts.y, bundle.probes.counts.z,
                            renderer.probe_volume_sweeps());
        } else {
            ENGINE_LOG_INFO("Lightmap bake: the scene has no light probe volume; none stored");
        }
    }

    // 5. Files.
    lightmap::BakeInfo info;
    info.settings = bake;
    info.quality = std::string(quality_name);
    std::string error;
    if (!lightmap::write_bundle(game_folder / folder, bundle, info, error)) {
        ENGINE_LOG_ERROR("Lightmap bake: {}", error);
        return false;
    }
    ENGINE_LOG_INFO("Lightmap bake done in {:.1f} s: {} ({} page(s), {} instances){}", ns_to_seconds(Clock::now_ns() - start),
                    (game_folder / folder).string(), layers, bundle.instances.size(),
                    session.lightmap_settings() == nullptr ? "; add a `lightmaps` component to the scene to use it" : "");
    return true;
}

}  // namespace engine
