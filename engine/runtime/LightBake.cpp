#include "runtime/LightBake.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>

#include "assets/AssetManager.h"
#include "assets/Bc6h.h"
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
    if (settings.terrain_texels_per_unit > 0.0f) bake.terrain_texels_per_unit = settings.terrain_texels_per_unit;
    const std::string folder = session.lightmap_folder();
    ENGINE_LOG_INFO("Lightmap bake of {} into {}: {} quality, {:.1f} texels per metre, {} paths per texel, {} "
                    "bounces, {} mode, pages up to {}",
                    session.scene_path(), folder, quality_name, bake.texels_per_unit, bake.samples, bake.bounces,
                    lightmap::mode_name(settings.mode), bake.max_size);

    // 1. Lightmap UVs per model.
    const std::vector<GameSession::LightmapInstance> instances = session.lightmap_instances();
    const GameSession::LightmapTerrain terrain = session.lightmap_terrain();
    if (instances.empty() && !terrain.heights) {
        ENGINE_LOG_ERROR("Lightmap bake: the scene has no static instance and no terrain to lightmap");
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

    // 2. Rects and pages. A whole model's rect is its lightmap UV atlas at the instance's scale; a
    // mesh_renderer.mesh part's only that mesh's rectangle of the atlas (generate_uv2 packs each
    // mesh of a model in a block of its own); the main terrain one rect over the heightfield.
    struct Placed {
        const GameSession::LightmapInstance* inst = nullptr;  // null: the terrain
        const BakeModel* model = nullptr;
        float scale = 1.0f;
        std::int32_t mesh = -1;          // resolved glTF mesh index (-1: whole model)
        glm::mat4 world{1.0f};           // the drawn transform (a part's node transform removed)
        glm::vec2 uv_min{0.0f}, uv_extent{1.0f};  // the rectangle of the model's lightmap UVs
        std::uint32_t terrain_texels = 0;
    };
    std::vector<Placed> placed;
    std::vector<lightmap::PackRect> rects;
    std::size_t parts = 0;
    for (const GameSession::LightmapInstance& inst : instances) {
        const auto it = models.find(inst.model);
        if (it == models.end() || !it->second.ok) continue;
        const ModelData& data = *it->second.data;
        Placed pl;
        pl.inst = &inst;
        pl.model = &it->second;
        pl.world = inst.world;
        if (inst.mesh_index >= 0 || !inst.mesh_name.empty()) {
            // The renderer's selection (Renderer::build_frame_instances): by index, else by name.
            std::int32_t mesh = inst.mesh_index;
            if (mesh < 0) {
                for (std::size_t k = 0; k < data.meshes.size(); ++k) {
                    if (data.meshes[k].name == inst.mesh_name) {
                        mesh = static_cast<std::int32_t>(k);
                        break;
                    }
                }
            }
            const bool known = mesh >= 0 && static_cast<std::size_t>(mesh) < data.meshes.size() &&
                               data.meshes[static_cast<std::size_t>(mesh)].first_node != ~0u;
            glm::vec2 lo(0.0f), hi(1.0f);
            if (!known || !lightmap::mesh_uv2_bounds(data, mesh, lo, hi)) {
                ENGINE_LOG_WARN("Lightmap bake: entity '{}': model {} has no lightmappable mesh {}; not baked",
                                inst.entity, inst.model,
                                inst.mesh_name.empty() ? std::to_string(inst.mesh_index) : "'" + inst.mesh_name + "'");
                continue;
            }
            const glm::mat4& node = data.meshes[static_cast<std::size_t>(mesh)].node_world;
            const float det = glm::determinant(glm::mat3(node));
            if (det > 1e-12f) pl.world = inst.world * glm::inverse(node);  // mirrored nodes stay in place (renderer)
            // The charts' padding around the rectangle (bilinear filtering and dilation).
            const float pad = 2.0f / static_cast<float>(std::max(it->second.remap.resolution, 1u));
            lo = glm::max(lo - pad, glm::vec2(0.0f));
            hi = glm::min(hi + pad, glm::vec2(1.0f));
            pl.mesh = mesh;
            pl.uv_min = lo;
            pl.uv_extent = hi - lo;
            ++parts;
        }
        pl.scale = max_scale(pl.world);
        const float res = static_cast<float>(it->second.remap.resolution) * pl.scale;
        const auto side = [&](float extent) {
            return static_cast<std::uint32_t>(std::clamp(std::ceil(res * extent), 8.0f, static_cast<float>(bake.max_size)));
        };
        rects.push_back({side(pl.uv_extent.x), side(pl.uv_extent.y)});
        placed.push_back(pl);
    }
    const std::uint32_t terrain_cells = renderer.ray_traced_terrain_cells();
    if (terrain.heights) {
        Placed pl;
        pl.terrain_texels = lightmap::terrain_lightmap_texels(*terrain.heights, bake.terrain_texels_per_unit, bake.max_size);
        const std::uint32_t side = pl.terrain_texels + 2 * lightmap::kTerrainBorder;
        rects.push_back({side, side});
        placed.push_back(pl);
        ENGINE_LOG_INFO("Lightmap bake: terrain '{}' ({:.0f} m) at {} x {} texels ({:.2f} m each){}", terrain.entity,
                        terrain.heights->size, pl.terrain_texels, pl.terrain_texels,
                        terrain.heights->size / static_cast<float>(pl.terrain_texels),
                        terrain_cells > 0 ? std::format(", on its {}-cell ray-traced copy", terrain_cells)
                                          : std::string(" (not in the ray tracing scene: nothing shades it from below)"));
    }
    if (placed.empty()) {
        ENGINE_LOG_ERROR("Lightmap bake: no model could be lightmapped");
        return false;
    }
    std::uint32_t page_size = 0, layers = 0;
    lightmap::pack_rects(rects, bake.max_size, page_size, layers);
    ENGINE_LOG_INFO("Lightmap bake: {} instances ({} mesh parts) of {} models{} in {} page(s) of {} x {}",
                    placed.size() - (terrain.heights ? 1u : 0u), parts, models.size(),
                    terrain.heights ? " and the terrain" : "", layers, page_size, page_size);

    lightmap::LightmapBundle bundle;
    bundle.mode = settings.mode;
    bundle.size = page_size;
    bundle.layers = layers;
    const std::size_t page_texels = std::size_t{page_size} * page_size;
    // BC6H irradiance (4x smaller than RGB9E5) unless ENGINE_LIGHTMAP_BC6H=0.
    const char* bc6h_env = std::getenv("ENGINE_LIGHTMAP_BC6H");
    bundle.bc6h = bc6h_env == nullptr || bc6h_env[0] != '0';
    const std::size_t page_blocks = bc6h::encoded_size(page_size, page_size);
    if (bundle.bc6h) bundle.irradiance_bc6h.assign(page_blocks * layers, 0u);
    bundle.irradiance.assign(page_texels * layers, 0u);
    bundle.direction.assign(page_texels * layers, 0u);
    const float fs = static_cast<float>(page_size);
    std::vector<glm::vec4> scale_offsets(placed.size());
    for (std::size_t i = 0; i < placed.size(); ++i) {
        const lightmap::PackRect& r = rects[i];
        const Placed& pl = placed[i];
        if (pl.inst == nullptr) {
            // The terrain: its texels inside the border.
            const float b = static_cast<float>(lightmap::kTerrainBorder);
            const float n = static_cast<float>(pl.terrain_texels);
            lightmap::TerrainRecord t;
            t.entity = terrain.entity;
            t.origin = terrain.origin;
            t.size = terrain.heights->size;
            t.samples = terrain.heights->samples;
            t.signature = lightmap::terrain_signature(*terrain.heights);
            t.layer = r.layer;
            t.scale_offset = glm::vec4(n / fs, n / fs, (static_cast<float>(r.x) + b) / fs, (static_cast<float>(r.y) + b) / fs);
            scale_offsets[i] = t.scale_offset;
            bundle.terrains.push_back(std::move(t));
            continue;
        }
        lightmap::InstanceRecord rec;
        rec.entity = pl.inst->entity;
        rec.model = pl.inst->model;
        rec.mesh_index = pl.inst->mesh_index;
        rec.mesh_name = pl.inst->mesh_name;
        rec.geometry_hash = pl.model->geometry_hash;
        rec.world = pl.inst->world;
        rec.layer = r.layer;
        // page UV = (uv2 - uv_min) / uv_extent * rect + rect origin.
        const glm::vec2 scale = glm::vec2(static_cast<float>(r.width), static_cast<float>(r.height)) / fs / pl.uv_extent;
        const glm::vec2 offset = glm::vec2(static_cast<float>(r.x), static_cast<float>(r.y)) / fs - pl.uv_min * scale;
        rec.scale_offset = glm::vec4(scale, offset);
        scale_offsets[i] = rec.scale_offset;
        bundle.instances.push_back(std::move(rec));
    }

    // 3. Pages.
    std::string error_unused;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        std::vector<lightmap::Texel> gbuffer(page_texels);
        for (std::size_t i = 0; i < placed.size(); ++i) {
            if (rects[i].layer != layer) continue;
            const Placed& pl = placed[i];
            if (pl.inst == nullptr) {
                lightmap::rasterize_terrain(*terrain.heights, terrain.origin, terrain_cells, pl.terrain_texels,
                                            scale_offsets[i], page_size, static_cast<std::uint32_t>(i), gbuffer);
                continue;
            }
            const BakeModel& m = *pl.model;
            const float wanted = static_cast<float>(m.remap.resolution) * pl.scale * pl.uv_extent.x;
            const float texels_per_metre = m.remap.texels_per_unit * pl.scale *
                                           (wanted > 0.0f ? static_cast<float>(rects[i].width) / wanted : 1.0f);
            lightmap::rasterize_instance(*m.data, pl.world, scale_offsets[i], page_size,
                                         1.0f / std::max(texels_per_metre, 1e-3f), static_cast<std::uint32_t>(i),
                                         gbuffer, pl.mesh);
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
        // Means, the a-trous denoise (GPU unless ENGINE_LIGHTMAP_GPU_DENOISE=0 or unavailable; the
        // CPU filter computes the same), dilation.
        std::vector<lightmap::FilterTexel> filter(page_texels);
        lightmap::resolve_means(gbuffer, page_sums, page_size, filter);
        const char* gpu_env = std::getenv("ENGINE_LIGHTMAP_GPU_DENOISE");
        double denoise_gpu_ms = 0.0;
        const bool on_gpu = (gpu_env == nullptr || gpu_env[0] != '0') &&
                            renderer.denoise_lightmap_page(gbuffer, page_size, filter, &denoise_gpu_ms);
        if (!on_gpu) lightmap::atrous_filter(gbuffer, page_size, filter);
        const double denoise_s = ns_to_seconds(Clock::now_ns() - t0);
        lightmap::finish_resolve(filter, page_size, resolved);
        ENGINE_LOG_INFO("Lightmap bake: page {} filtered on the {} in {:.3f} s{}", layer + 1, on_gpu ? "GPU" : "CPU",
                        denoise_s, on_gpu ? std::format(" ({:.1f} ms of GPU time)", denoise_gpu_ms) : std::string());
        lightmap::encode_page(resolved, std::span(bundle.irradiance).subspan(page_texels * layer, page_texels),
                              std::span(bundle.direction).subspan(page_texels * layer, page_texels));
        ENGINE_LOG_INFO("Lightmap bake: page {} denoised and dilated in {:.1f} s", layer + 1,
                        ns_to_seconds(Clock::now_ns() - t0));
        if (bundle.bc6h) {
            const std::int64_t t1 = Clock::now_ns();
            std::vector<glm::vec3> rgb(page_texels);
            for (std::size_t t = 0; t < page_texels; ++t) rgb[t] = resolved[t].irradiance;
            // Texels no sample ever reads (outside every chart and its dilation) take the mean of
            // the block's valid texels: a black texel would stretch the block's range from zero
            // and cost the valid ones their precision.
            for (std::uint32_t by = 0; by < page_size; by += 4) {
                for (std::uint32_t bx = 0; bx < page_size; bx += 4) {
                    glm::vec3 sum(0.0f);
                    int count = 0;
                    for (std::uint32_t y = by; y < by + 4; ++y) {
                        for (std::uint32_t x = bx; x < bx + 4; ++x) {
                            if (resolved[std::size_t{y} * page_size + x].valid) {
                                sum += rgb[std::size_t{y} * page_size + x];
                                ++count;
                            }
                        }
                    }
                    if (count == 0 || count == 16) continue;
                    for (std::uint32_t y = by; y < by + 4; ++y) {
                        for (std::uint32_t x = bx; x < bx + 4; ++x) {
                            if (!resolved[std::size_t{y} * page_size + x].valid) {
                                rgb[std::size_t{y} * page_size + x] = sum / static_cast<float>(count);
                            }
                        }
                    }
                }
            }
            const auto blocks = std::span(bundle.irradiance_bc6h).subspan(page_blocks * layer, page_blocks);
            bc6h::encode_image(rgb, page_size, page_size, blocks);
            // Error of the covered texels against the uncompressed irradiance (luminance, relative
            // to the texel's own value with a floor of 1% of the page's mean: near-black texels).
            std::vector<glm::vec3> decoded(page_texels);
            bc6h::decode_image(blocks, page_size, page_size, decoded);
            const auto lum = [](glm::vec3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; };
            double page_mean = 0.0;
            std::size_t n = 0;
            for (std::size_t t = 0; t < page_texels; ++t) {
                if (resolved[t].valid) {
                    page_mean += lum(rgb[t]);
                    ++n;
                }
            }
            page_mean /= static_cast<double>(std::max<std::size_t>(n, 1));
            std::vector<float> errors;
            errors.reserve(n);
            double sum = 0.0;
            for (std::size_t t = 0; t < page_texels; ++t) {
                if (!resolved[t].valid) continue;
                const double ref = lum(rgb[t]);
                const double e = std::abs(lum(decoded[t]) - ref) / std::max(ref, 0.01 * page_mean + 1e-6);
                sum += e;
                errors.push_back(static_cast<float>(e));
            }
            std::sort(errors.begin(), errors.end());
            const double p99 = errors.empty() ? 0.0 : errors[errors.size() * 99 / 100];
            ENGINE_LOG_INFO("Lightmap bake: page {} BC6H-encoded in {:.2f} s ({:.1f} MB -> {:.1f} MB; relative error "
                            "mean {:.2f}%, 99th percentile {:.1f}%)",
                            layer + 1, ns_to_seconds(Clock::now_ns() - t1),
                            static_cast<double>(page_texels * 4) / (1024.0 * 1024.0),
                            static_cast<double>(page_blocks) / (1024.0 * 1024.0),
                            n > 0 ? 100.0 * sum / static_cast<double>(n) : 0.0, 100.0 * p99);
        }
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
            ENGINE_LOG_INFO("Lightmap bake: probe volume stored ({} x {} x {} probes{}, after {} sweeps of the slowest)",
                            bundle.probes.counts.x, bundle.probes.counts.y, bundle.probes.counts.z,
                            bundle.probes.more.empty() ? std::string()
                                                       : std::format(" and {} more volume(s)", bundle.probes.more.size()),
                            renderer.probe_volume_sweeps());
        } else {
            ENGINE_LOG_INFO("Lightmap bake: the scene has no light probe volume; none stored");
        }
        if (renderer.read_reflection_probes(bundle.reflections)) {
            ENGINE_LOG_INFO("Lightmap bake: {} reflection probe cube(s) stored (used by GPUs without ray tracing)",
                            bundle.reflections.probes.size());
        }
    }

    // 5. Files.
    if (bundle.bc6h) bundle.irradiance = {};
    lightmap::BakeInfo info;
    info.settings = bake;
    info.quality = std::string(quality_name);
    std::string error;
    if (!lightmap::write_bundle(game_folder / folder, bundle, info, error)) {
        ENGINE_LOG_ERROR("Lightmap bake: {}", error);
        return false;
    }
    ENGINE_LOG_INFO("Lightmap bake done in {:.1f} s: {} ({} page(s), {} instances{}){}", ns_to_seconds(Clock::now_ns() - start),
                    (game_folder / folder).string(), layers, bundle.instances.size(),
                    bundle.terrains.empty() ? "" : " and the terrain",
                    session.lightmap_settings() == nullptr ? "; add a `lightmaps` component to the scene to use it" : "");
    return true;
}

}  // namespace engine
