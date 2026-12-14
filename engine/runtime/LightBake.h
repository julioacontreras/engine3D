#pragma once

// The headless lighting bake (Phase 10b; `engine <game> --bake-lighting [--scene S]
// [--quality low|medium|high]`, docs/making-a-simulation.md "Baked lighting", engine/rendering/README.md
// "Baked lightmaps"). Runs after the scene has rendered a few hundred frames (the light probes
// converged), then:
//   1. per model of the scene's static whole-model instances: its lightmap UVs (its own
//      TEXCOORD_1, else xatlas charts), saved as <game>/baked/uv2/<model>.uv2 (the asset pipeline
//      applies them when it loads the model);
//   2. one lightmap rect per instance (its model's atlas x the instance's scale), packed into
//      square pages;
//   3. per page: the texel G-buffer (CPU raster in lightmap space), the GPU path tracer, the
//      denoise and dilation (rendering/LightmapBake.h), the encoding;
//   4. the probe volume's state (when the scene's `lightmaps.bake_probes` is on);
//   5. the bundle in the scene's lightmap folder (assets/LightmapFile.h).
// Deterministic: the same scene and quality give the same files. Progress goes to the log.

#include <filesystem>
#include <string_view>

namespace engine {

class GameSession;
class Renderer;

bool bake_lighting(GameSession& session, Renderer& renderer, const std::filesystem::path& game_folder,
                   std::string_view quality);

}  // namespace engine
