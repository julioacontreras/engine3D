#pragma once

// Render quality presets (engine/rendering/README.md "Render quality"): one choice that sets the
// settings trading image quality for GPU time. Medium is the default and is measured to keep
// every example at 60 fps; Low is for slower GPUs; High spends the rest of the frame on detail.
// main.json "render": { "quality": "low" | "medium" | "high" }, ENGINE_RENDER_QUALITY, and the
// overlay's "Quality" combo (which re-applies the whole preset). Explicit main.json values
// ("lod_bias", "taa_render_scale", ...) and ENGINE_* overrides win over the preset.

#include <optional>
#include <string_view>

namespace engine {

struct RenderSettings;

enum class RenderQuality : int { Low = 0, Medium = 1, High = 2 };

std::optional<RenderQuality> parse_render_quality(std::string_view text);  // "low", "medium", "high"
const char* render_quality_name(RenderQuality q);

// Sets the preset's settings; leaves every other setting (and the scene-derived ones) alone.
void apply_render_quality(RenderSettings& s, RenderQuality q);

}  // namespace engine
