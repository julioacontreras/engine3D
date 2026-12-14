#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "editor/ReferenceStore.h"
#include "rendering/ParticleEffect.h"

// The particle editor's model operations (docs/particles-editor.md): templates, the emitter list,
// curve and gradient keys, the summary estimates and the preview scene. Plain functions on
// fx::EffectDesc, no ImGui: the window (ParticleEditorWindow) calls them and they are tested headless.
namespace engine::editor {

// ---- Templates ("material" as a starting point) ---------------------------------------------------
struct EffectTemplate {
    const char* label;    // "Plasma / fire"
    const char* builtin;  // the built-in effect it copies; nullptr = one default point emitter
};
std::span<const EffectTemplate> effect_templates();
// A copy of the template's effect, named `name` (when not empty).
fx::EffectDesc effect_from_template(std::size_t index, const std::string& name);

// ---- Emitters -------------------------------------------------------------------------------------
// `base` when no other emitter (other than `ignore`) has it, else "base 2", "base 3", ...
// An empty base gives "emitter".
std::string unique_emitter_name(const fx::EffectDesc& effect, std::string_view base, std::size_t ignore = SIZE_MAX);
// Makes every emitter name non-empty and unique (the file format needs it: an emitter named like
// an earlier one patches it). Returns whether a name changed.
bool fix_emitter_names(fx::EffectDesc& effect);
// The new emitter's index, or SIZE_MAX when the effect has kMaxEmittersPerEffect already.
std::size_t add_emitter(fx::EffectDesc& effect);
std::size_t duplicate_emitter(fx::EffectDesc& effect, std::size_t index);
// Splash references are kept pointing at the same emitters (a removed one: no splash).
void remove_emitter(fx::EffectDesc& effect, std::size_t index);
void move_emitter(fx::EffectDesc& effect, std::size_t from, std::size_t to);

// ---- Curve and gradient keys (kept sorted by t, at most kMaxCurveKeys, at least one) -------------
// The new key's index, or -1 when the curve is full. t is clamped to [0, 1], value to [lo, hi].
int add_curve_key(fx::Curve& c, float t, float value, float lo, float hi);
// Moves key `index`; returns its index after sorting.
int set_curve_key(fx::Curve& c, int index, float t, float value, float lo, float hi);
// Does nothing on the last key.
void remove_curve_key(fx::Curve& c, int index);
int add_gradient_key(fx::Gradient& g, float t, const glm::vec3& color);
int set_gradient_key(fx::Gradient& g, int index, float t, const glm::vec3& color);
void remove_gradient_key(fx::Gradient& g, int index);

// ---- Summary ----------------------------------------------------------------------------------
struct EmitterEstimate {
    float alive = 0.0f;           // particles alive at once (rate x mean lifetime + overlapping bursts)
    std::uint32_t limit = 0;      // spawn.max_particles
    bool capped = false;          // the limit cuts the emission
    float lifetime = 0.0f;        // mean lifetime (s); the ribbon's point lifetime for ribbons
};
EmitterEstimate estimate_emitter(const fx::EmitterDesc& e);

// ---- Files ------------------------------------------------------------------------------------
// Where "New effect" saves an effect named `name`: effects/<slug>.json ("effect" when the name has
// no letters or digits).
std::string new_effect_path(std::string_view name);
// The scene the Particles tab's viewer plays for an effect ("effects/fx/fire.json" or
// "builtin:fire"): scenes/previews/effects/<key>.json, one per effect.
std::string effect_preview_scene(std::string_view reference);
// The game's effect files: every .json under effects/ (game-relative, sorted).
std::vector<std::string> list_effect_files(const std::filesystem::path& game_folder);
// A game-relative effect path the editor may write: relative, ends in .json, no "..", ":" or "\\".
// (New effects and "Save as" go under effects/.)
bool is_writable_effect_path(std::string_view rel);
// Whether effect JSON text has a top-level "extends" (saving from the editor writes it whole).
bool effect_text_extends(std::string_view text, std::string* base = nullptr);
// A scene that shows only the effect `effect_ref` (sky, sun, a camera looking at it), for the
// preview of a row whose scene Claude has not written.
std::string preview_scene_text(std::string_view effect_ref, std::string_view title);
// Writes through a temporary file and a rename (hot reload never sees half a file). Creates
// the folder. Returns an empty string, or why it failed.
std::string write_file_atomic(const std::filesystem::path& file, std::string_view text);

}  // namespace engine::editor
