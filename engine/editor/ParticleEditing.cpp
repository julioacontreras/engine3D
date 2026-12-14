#include "editor/ParticleEditing.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#include "assets/EffectFile.h"
#include "rendering/ParticleLibrary.h"

namespace engine::editor {
namespace fs = std::filesystem;

namespace {

constexpr EffectTemplate kTemplates[] = {
    {"Plasma / fire", "fire"},
    {"Gas / smoke", "smoke"},
    {"Liquid / rain", "rain"},
    {"Solid / sparks", "sparks"},
    {"Solid / debris", "fracture"},
    {"Solid / wood splinters", "fracture_wood"},
    {"Snow", "snow"},
    {"Dust", "dust_motes"},
    {"Magic orb", "magic_orb"},
    {"Magic impact", "magic_impact"},
    {"Empty", nullptr},
};

// Splash indices after the emitters were reordered: `map[old] = new` (-1 = gone).
void remap_splashes(fx::EffectDesc& effect, const std::vector<int>& map) {
    for (fx::EmitterDesc& e : effect.emitters) {
        std::int32_t& s = e.collision.splash_emitter;
        if (s < 0) continue;
        s = static_cast<std::size_t>(s) < map.size() ? map[static_cast<std::size_t>(s)] : -1;
    }
}

template <typename Keys, typename Key>
int insert_sorted(Keys& keys, std::uint32_t& count, const Key& key) {
    std::uint32_t at = count;
    while (at > 0 && keys[at - 1].t > key.t) {
        keys[at] = keys[at - 1];
        --at;
    }
    keys[at] = key;
    ++count;
    return static_cast<int>(at);
}

// Removes key `index` (valid), even the last one: the caller inserts it back.
template <typename Keys>
void take_out(Keys& keys, std::uint32_t& count, int index) {
    for (std::uint32_t i = static_cast<std::uint32_t>(index); i + 1 < count; ++i) keys[i] = keys[i + 1];
    --count;
}

// Removes key `index`; a curve keeps at least one key.
template <typename Keys>
void erase_at(Keys& keys, std::uint32_t& count, int index) {
    if (count <= 1 || index < 0 || static_cast<std::uint32_t>(index) >= count) return;
    take_out(keys, count, index);
}

float clamp01(float t) { return std::isfinite(t) ? std::clamp(t, 0.0f, 1.0f) : 0.0f; }

}  // namespace

std::span<const EffectTemplate> effect_templates() { return kTemplates; }

fx::EffectDesc effect_from_template(std::size_t index, const std::string& name) {
    fx::EffectDesc d;
    if (index < std::size(kTemplates) && kTemplates[index].builtin != nullptr) {
        if (auto b = fx::builtin_effect(kTemplates[index].builtin)) d = std::move(*b);
    }
    if (d.emitters.empty()) {
        fx::EmitterDesc e;
        e.name = "particles";
        d.emitters.push_back(std::move(e));
    }
    if (!name.empty()) d.name = name;
    fix_emitter_names(d);
    return d;
}

std::string unique_emitter_name(const fx::EffectDesc& effect, std::string_view base, std::size_t ignore) {
    const std::string stem = base.empty() ? std::string("emitter") : std::string(base);
    auto taken = [&](const std::string& n) {
        for (std::size_t i = 0; i < effect.emitters.size(); ++i) {
            if (i != ignore && effect.emitters[i].name == n) return true;
        }
        return false;
    };
    if (!taken(stem)) return stem;
    for (int k = 2;; ++k) {
        std::string n = stem + " " + std::to_string(k);
        if (!taken(n)) return n;
    }
}

bool fix_emitter_names(fx::EffectDesc& effect) {
    bool changed = false;
    for (std::size_t i = 0; i < effect.emitters.size(); ++i) {
        std::string& name = effect.emitters[i].name;
        // Unique among the emitters before it (the first of two equal names keeps it).
        fx::EffectDesc before;
        before.emitters.assign(effect.emitters.begin(), effect.emitters.begin() + static_cast<std::ptrdiff_t>(i));
        const std::string fixed = unique_emitter_name(before, name);
        if (fixed != name) {
            name = fixed;
            changed = true;
        }
    }
    return changed;
}

std::size_t add_emitter(fx::EffectDesc& effect) {
    if (effect.emitters.size() >= fx::kMaxEmittersPerEffect) return SIZE_MAX;
    fx::EmitterDesc e;
    e.name = unique_emitter_name(effect, "emitter");
    effect.emitters.push_back(std::move(e));
    return effect.emitters.size() - 1;
}

std::size_t duplicate_emitter(fx::EffectDesc& effect, std::size_t index) {
    if (index >= effect.emitters.size() || effect.emitters.size() >= fx::kMaxEmittersPerEffect) return SIZE_MAX;
    fx::EmitterDesc copy = effect.emitters[index];
    copy.name = unique_emitter_name(effect, copy.name);
    effect.emitters.insert(effect.emitters.begin() + static_cast<std::ptrdiff_t>(index) + 1, std::move(copy));
    std::vector<int> map(effect.emitters.size() - 1);
    for (std::size_t i = 0; i < map.size(); ++i) map[i] = static_cast<int>(i <= index ? i : i + 1);
    remap_splashes(effect, map);
    return index + 1;
}

void remove_emitter(fx::EffectDesc& effect, std::size_t index) {
    if (index >= effect.emitters.size()) return;
    effect.emitters.erase(effect.emitters.begin() + static_cast<std::ptrdiff_t>(index));
    std::vector<int> map(effect.emitters.size() + 1);
    for (std::size_t i = 0; i < map.size(); ++i) map[i] = i < index ? static_cast<int>(i) : i == index ? -1 : static_cast<int>(i - 1);
    remap_splashes(effect, map);
}

void move_emitter(fx::EffectDesc& effect, std::size_t from, std::size_t to) {
    const std::size_t n = effect.emitters.size();
    if (from >= n || to >= n || from == to) return;
    std::vector<std::size_t> order(n);  // order[new] = old
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    order.erase(order.begin() + static_cast<std::ptrdiff_t>(from));
    order.insert(order.begin() + static_cast<std::ptrdiff_t>(to), from);
    std::vector<fx::EmitterDesc> moved;
    moved.reserve(n);
    std::vector<int> map(n);
    for (std::size_t i = 0; i < n; ++i) {
        moved.push_back(std::move(effect.emitters[order[i]]));
        map[order[i]] = static_cast<int>(i);
    }
    effect.emitters = std::move(moved);
    remap_splashes(effect, map);
}

int add_curve_key(fx::Curve& c, float t, float value, float lo, float hi) {
    if (c.count >= fx::kMaxCurveKeys) return -1;
    return insert_sorted(c.keys, c.count, fx::CurveKey{clamp01(t), std::clamp(value, lo, hi)});
}

int set_curve_key(fx::Curve& c, int index, float t, float value, float lo, float hi) {
    if (index < 0 || static_cast<std::uint32_t>(index) >= c.count) return index;
    take_out(c.keys, c.count, index);
    return insert_sorted(c.keys, c.count, fx::CurveKey{clamp01(t), std::clamp(value, lo, hi)});
}

void remove_curve_key(fx::Curve& c, int index) { erase_at(c.keys, c.count, index); }

int add_gradient_key(fx::Gradient& g, float t, const glm::vec3& color) {
    if (g.count >= fx::kMaxCurveKeys) return -1;
    return insert_sorted(g.keys, g.count, fx::GradientKey{clamp01(t), glm::max(color, glm::vec3(0.0f))});
}

int set_gradient_key(fx::Gradient& g, int index, float t, const glm::vec3& color) {
    if (index < 0 || static_cast<std::uint32_t>(index) >= g.count) return index;
    take_out(g.keys, g.count, index);
    return insert_sorted(g.keys, g.count, fx::GradientKey{clamp01(t), glm::max(color, glm::vec3(0.0f))});
}

void remove_gradient_key(fx::Gradient& g, int index) { erase_at(g.keys, g.count, index); }

EmitterEstimate estimate_emitter(const fx::EmitterDesc& e) {
    EmitterEstimate out;
    out.limit = e.spawn.max_particles;
    const bool ribbon = e.render.mode == fx::RenderMode::Ribbon;
    out.lifetime = ribbon ? e.ribbon.lifetime : 0.5f * (e.motion.lifetime_min + e.motion.lifetime_max);
    // Rate: Little's law (alive = arrival rate x time in the system); a one-shot emitter stops
    // after `duration`, so its particles never overlap for longer than that.
    const float rate_time = e.spawn.loop ? out.lifetime : std::min(out.lifetime, e.spawn.duration);
    float alive = e.spawn.rate * rate_time;
    // Bursts: each adds its count, times the repetitions still alive at once.
    for (const fx::BurstDesc& b : e.spawn.bursts) {
        const float interval = std::max(b.interval, 1e-3f);
        float overlapping = std::max(1.0f, std::ceil(out.lifetime / interval));
        if (b.cycles > 0) overlapping = std::min(overlapping, static_cast<float>(b.cycles));
        alive += static_cast<float>(b.count) * overlapping;
    }
    out.alive = alive;
    out.capped = alive > static_cast<float>(out.limit);
    return out;
}

std::string new_effect_path(std::string_view name) {
    ReferenceRow row;
    row.name = std::string(name);
    std::string slug = reference_slug(row, 0);
    if (slug == "reference-1") slug = "effect";  // no letters or digits in the name
    return "effects/" + slug + ".json";
}

std::string effect_preview_scene(std::string_view reference) {
    std::string key;
    if (fx::is_builtin_reference(reference)) {
        key = "builtin-" + std::string(reference.substr(fx::kBuiltinPrefix.size()));
    } else {
        std::string_view rel = reference;
        if (rel.starts_with("effects/")) rel.remove_prefix(8);
        if (rel.ends_with(".json")) rel.remove_suffix(5);
        key = std::string(rel);
    }
    for (char& c : key) {
        const auto u = static_cast<unsigned char>(c);
        if (!std::isalnum(u) && c != '-' && c != '_') c = '-';
    }
    if (key.empty()) key = "effect";
    return "scenes/previews/effects/" + key + ".json";
}

std::vector<std::string> list_effect_files(const fs::path& game_folder) {
    std::vector<std::string> out;
    std::error_code ec;
    const fs::path root = game_folder / "effects";
    if (!fs::is_directory(root, ec)) return out;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".json") continue;
        std::string rel = it->path().lexically_relative(game_folder).generic_string();
        if (is_writable_effect_path(rel)) out.push_back(std::move(rel));
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool is_writable_effect_path(std::string_view rel) {
    if (rel.empty() || rel.front() == '/' || !rel.ends_with(".json") || rel.size() <= 5) return false;
    if (rel.find("..") != std::string_view::npos || rel.find('\\') != std::string_view::npos || rel.find(':') != std::string_view::npos) {
        return false;
    }
    const std::string_view name = rel.substr(rel.find_last_of('/') == std::string_view::npos ? 0 : rel.find_last_of('/') + 1);
    return name.size() > 5 && rel.find("//") == std::string_view::npos;
}

bool effect_text_extends(std::string_view text, std::string* base) {
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object()) return false;
    const auto it = j.find("extends");
    if (it == j.end()) return false;
    if (base) *base = it->is_string() ? it->get<std::string>() : std::string();
    return true;
}

std::string preview_scene_text(std::string_view effect_ref, std::string_view title) {
    using Json = nlohmann::ordered_json;
    Json entities = Json::array();
    entities.push_back({{"id", "sky"}, {"environment", {{"sky", "atmosphere"}, {"exposure", 0.8}}}});
    entities.push_back({{"id", "sun"},
                        {"transform", {{"rotation", {-12, 200, 0}}}},
                        {"light", {{"type", "directional"}, {"color", {1, 0.95, 0.9}}, {"intensity", 100000}, {"casts_shadows", true}}}});
    entities.push_back({{"id", "camera"},
                        {"name", "Preview Camera"},
                        {"transform", {{"position", {0, 1.4, 4.5}}, {"rotation", {-8, 0, 0}}}},
                        {"camera", {{"fov", 50}, {"near", 0.05}}}});
    entities.push_back({{"id", "effect"}, {"name", std::string(title)}, {"particles", {{"effect", std::string(effect_ref)}}}});
    const Json scene = {{"format_version", 1}, {"name", "Preview: " + std::string(title)}, {"entities", entities}};
    return scene.dump(2) + "\n";
}

std::string write_file_atomic(const fs::path& file, std::string_view text) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    if (ec) return "could not create " + file.parent_path().string() + ": " + ec.message();
    const fs::path tmp = file.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return "could not write " + tmp.string();
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!out) return "could not write " + tmp.string();
    }
    fs::rename(tmp, file, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return "could not replace " + file.string();
    }
    return {};
}

}  // namespace engine::editor
