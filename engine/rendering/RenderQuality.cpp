#include "rendering/RenderQuality.h"

#include "rendering/DebugOverlay.h"

namespace engine {

std::optional<RenderQuality> parse_render_quality(std::string_view text) {
    if (text == "low") return RenderQuality::Low;
    if (text == "medium") return RenderQuality::Medium;
    if (text == "high") return RenderQuality::High;
    return std::nullopt;
}

const char* render_quality_name(RenderQuality q) {
    switch (q) {
        case RenderQuality::Low: return "low";
        case RenderQuality::High: return "high";
        case RenderQuality::Medium: break;
    }
    return "medium";
}

void apply_render_quality(RenderSettings& s, RenderQuality q) {
    s.quality = static_cast<int>(q);
    switch (q) {
        case RenderQuality::Low:
            s.taa_render_scale = 0.75f;  // TAA reconstructs the output resolution
            s.ssr = false;
            s.contact_shadows = false;
            s.shadow_resolution = 1024;
            s.vgeo_pixel_error = 2.0f;
            s.lod_bias = 0.5f;
            s.lod_crossfade = false;
            s.grass_shadow_scale = 0.5f;
            s.local_shadow_lights = 4;
            s.probe_budget_scale = 0.5f;
            s.fluid_resolution = 2;  // half
            return;
        case RenderQuality::High:
            s.taa_render_scale = 1.0f;
            s.ssr = true;
            s.contact_shadows = true;
            s.shadow_resolution = 4096;
            s.vgeo_pixel_error = 0.5f;
            s.lod_bias = -1.0f;
            s.lod_crossfade = true;
            s.grass_shadow_scale = 1.5f;
            s.local_shadow_lights = 8;
            s.probe_budget_scale = 2.0f;
            s.fluid_resolution = 1;  // full
            return;
        case RenderQuality::Medium: break;
    }
    // Medium: the RenderSettings defaults (kept equal by a test).
    const RenderSettings d;
    s.taa_render_scale = d.taa_render_scale;
    s.ssr = d.ssr;
    s.contact_shadows = d.contact_shadows;
    s.shadow_resolution = d.shadow_resolution;
    s.vgeo_pixel_error = d.vgeo_pixel_error;
    s.lod_bias = d.lod_bias;
    s.lod_crossfade = d.lod_crossfade;
    s.grass_shadow_scale = d.grass_shadow_scale;
    s.local_shadow_lights = d.local_shadow_lights;
    s.probe_budget_scale = d.probe_budget_scale;
    s.fluid_resolution = d.fluid_resolution;
}

}  // namespace engine
