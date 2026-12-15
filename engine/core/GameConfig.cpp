#include "core/GameConfig.h"

#include <cmath>
#include <format>

#include "core/JsonUtil.h"

namespace engine {
namespace {

std::optional<std::int32_t> window_size(const json::Value& window, std::string_view key, json::Diagnostics& diag) {
    const auto it = window.find(key);
    if (it == window.end()) return std::nullopt;
    const json::Value& v = *it;
    const double n = v.is_number() ? v.get<double>() : 0.0;
    if (!v.is_number() || n != std::floor(n) || n < GameConfig::kMinWindowSize || n > GameConfig::kMaxWindowSize) {
        diag.warn(json::join("window", key),
                  std::format("expected an integer in [{}, {}], got {}; using the default", GameConfig::kMinWindowSize,
                              GameConfig::kMaxWindowSize, v.is_number() ? v.dump() : json::describe(v)));
        return std::nullopt;
    }
    return static_cast<std::int32_t>(n);
}

void read_render(const json::Value& render, GameConfig& cfg, json::Diagnostics& diag) {
    if (!render.is_object()) {
        diag.warn("render", std::format("expected an object, got {}; using the defaults", json::describe(render)));
        return;
    }
    json::warn_unknown_keys(render, "render", {"anti_aliasing", "render_scale", "vsync", "show_debug_overlay", "lod_bias", "present_rate",
                                         "taa_render_scale", "lod_crossfade", "quality"}, diag);
    if (const auto it = render.find("quality"); it != render.end()) {
        const std::string v = it->is_string() ? it->get<std::string>() : std::string();
        if (v == "low") {
            cfg.quality = GameConfig::Quality::Low;
        } else if (v == "medium") {
            cfg.quality = GameConfig::Quality::Medium;
        } else if (v == "high") {
            cfg.quality = GameConfig::Quality::High;
        } else {
            diag.warn("render.quality", std::format("expected \"low\", \"medium\" or \"high\", got {}; using the "
                                                    "default (medium)",
                                                    it->is_string() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = render.find("anti_aliasing"); it != render.end()) {
        const std::string v = it->is_string() ? it->get<std::string>() : std::string();
        if (v == "taa") {
            cfg.anti_aliasing = GameConfig::AntiAliasing::Taa;
        } else if (v == "upscaler") {
            cfg.anti_aliasing = GameConfig::AntiAliasing::Upscaler;
        } else if (v == "off") {
            cfg.anti_aliasing = GameConfig::AntiAliasing::Off;
        } else {
            diag.warn("render.anti_aliasing", std::format("expected \"taa\", \"upscaler\" or \"off\", got {}; using "
                                                          "the default",
                                                          it->is_string() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = render.find("render_scale"); it != render.end()) {
        const double s = it->is_number() ? it->get<double>() : -1.0;
        if (s >= GameConfig::kMinRenderScale && s <= 1.0) {
            cfg.render_scale = static_cast<float>(s);
        } else {
            diag.warn("render.render_scale", std::format("expected a number in [{}, 1], got {}; using the default",
                                                         GameConfig::kMinRenderScale,
                                                         it->is_number() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = render.find("present_rate"); it != render.end()) {
        const std::string v = it->is_string() ? it->get<std::string>() : std::string();
        const double hz = it->is_number() ? it->get<double>() : 0.0;
        if (v == "auto") {
            cfg.present_rate = GameConfig::PresentRate::Auto;
        } else if (v == "display") {
            cfg.present_rate = GameConfig::PresentRate::Display;
        } else if (it->is_number() && hz >= 20.0 && hz <= 500.0) {
            cfg.present_rate = GameConfig::PresentRate::Fixed;
            cfg.present_fixed_hz = hz;
        } else {
            diag.warn("render.present_rate",
                      std::format("expected \"auto\", \"display\" or a number of Hz in [20, 500], got {}; using the "
                                  "default",
                                  it->is_string() || it->is_number() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = render.find("taa_render_scale"); it != render.end()) {
        const double s = it->is_number() ? it->get<double>() : -1.0;
        if (s >= 0.5 && s <= 1.0) {
            cfg.taa_render_scale = static_cast<float>(s);
        } else {
            diag.warn("render.taa_render_scale", std::format("expected a number in [0.5, 1], got {}; using the default",
                                                             it->is_number() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = render.find("lod_bias"); it != render.end()) {
        const double b = it->is_number() ? it->get<double>() : 1e9;
        if (b >= -4.0 && b <= 6.0) {
            cfg.lod_bias = static_cast<float>(b);
        } else {
            diag.warn("render.lod_bias", std::format("expected a number in [-4, 6], got {}; using the default",
                                                     it->is_number() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = render.find("lod_crossfade"); it != render.end()) {
        if (it->is_boolean()) {
            cfg.lod_crossfade = it->get<bool>();
        } else {
            diag.warn("render.lod_crossfade", std::format("expected true or false, got {}; using the default",
                                                          json::describe(*it)));
        }
    }
    if (const auto it = render.find("vsync"); it != render.end()) {
        if (it->is_boolean()) {
            cfg.vsync = it->get<bool>();
        } else {
            diag.warn("render.vsync", std::format("expected true or false, got {}; using the default",
                                                  json::describe(*it)));
        }
    }
    if (const auto it = render.find("show_debug_overlay"); it != render.end()) {
        if (it->is_boolean()) {
            cfg.show_debug_overlay = it->get<bool>();
        } else {
            diag.warn("render.show_debug_overlay", std::format("expected true or false, got {}; using the default",
                                                               json::describe(*it)));
        }
    }
}

void read_audio(const json::Value& a, GameConfig& cfg, json::Diagnostics& diag) {
    if (!a.is_object()) {
        diag.warn("audio", std::format("expected an object, got {}; using the defaults", json::describe(a)));
        return;
    }
    json::warn_unknown_keys(a, "audio", {"master", "music", "sfx", "ambient", "voices"}, diag);
    for (std::size_t b = 0; b < audio::kBusCount; ++b) {
        const std::string key(audio::kBusNames[b]);
        const auto it = a.find(key);
        if (it == a.end()) continue;
        const double v = it->is_number() ? it->get<double>() : -1.0;
        if (v >= 0.0 && v <= 4.0) {
            cfg.audio.volumes.gain[b] = static_cast<float>(v);
        } else {
            diag.warn("audio." + key, std::format("expected a volume in [0, 4], got {}; using 1",
                                                  it->is_number() ? it->dump() : json::describe(*it)));
        }
    }
    if (const auto it = a.find("voices"); it != a.end()) {
        const std::int64_t n = it->is_number_integer() ? it->get<std::int64_t>() : -1;
        if (n >= audio::AudioSettings::kMinVoices && n <= audio::AudioSettings::kMaxVoices) {
            cfg.audio.voices = static_cast<std::uint32_t>(n);
        } else {
            diag.warn("audio.voices", std::format("expected a whole number in [{}, {}], got {}; using {}",
                                                  audio::AudioSettings::kMinVoices, audio::AudioSettings::kMaxVoices,
                                                  it->is_number() ? it->dump() : json::describe(*it), cfg.audio.voices));
        }
    }
}

void read_ui(const json::Value& ui, GameConfig& cfg, json::Diagnostics& diag) {
    if (!ui.is_object()) {
        diag.warn("ui", std::format("expected an object, got {}; ignored", json::describe(ui)));
        return;
    }
    cfg.ui = true;
    json::warn_unknown_keys(ui, "ui", {"fonts", "images"}, diag);
    if (const auto it = ui.find("fonts"); it != ui.end()) {
        if (!it->is_object()) {
            diag.warn("ui.fonts", std::format("expected an object of name: file, got {}; ignored", json::describe(*it)));
        } else {
            for (const auto& [name, value] : it->items()) {
                const std::string where = json::join("ui.fonts", name);
                if (name == "default" || name == "bold") {
                    diag.warn(where, "\"default\" and \"bold\" are the engine's fonts; pick another name. Ignored");
                    continue;
                }
                GameConfig::UiFont font;
                font.name = name;
                const json::Value* file = nullptr;
                if (value.is_string()) {
                    file = &value;
                } else if (value.is_object()) {
                    json::warn_unknown_keys(value, where, {"file", "sizes"}, diag);
                    if (const auto f = value.find("file"); f != value.end()) file = &*f;
                    if (const auto sz = value.find("sizes"); sz != value.end()) {
                        if (!sz->is_array() || sz->empty() || sz->size() > 8) {
                            diag.warn(json::join(where, "sizes"), "expected 1 to 8 sizes in points; using the defaults");
                        } else {
                            for (const auto& v : *sz) {
                                const double n = v.is_number() ? v.get<double>() : 0.0;
                                if (n >= 6.0 && n <= 200.0) {
                                    font.sizes.push_back(static_cast<float>(n));
                                } else {
                                    diag.warn(json::join(where, "sizes"),
                                              std::format("expected sizes in [6, 200] points, got {}; skipped",
                                                          v.is_number() ? v.dump() : json::describe(v)));
                                }
                            }
                        }
                    }
                }
                if (file == nullptr || !file->is_string() || file->get_ref<const std::string&>().empty()) {
                    diag.warn(where, "expected a font file (\"assets/fonts/Name.ttf\") or { \"file\": ..., \"sizes\": [...] }; "
                                     "ignored");
                    continue;
                }
                font.file = file->get<std::string>();
                if (cfg.ui_fonts.size() >= 8) {
                    diag.warn(where, "at most 8 fonts; ignored");
                    continue;
                }
                cfg.ui_fonts.push_back(std::move(font));
            }
        }
    }
    if (const auto it = ui.find("images"); it != ui.end()) {
        const auto add = [&](const json::Value& v) {
            if (v.is_string() && !v.get_ref<const std::string&>().empty()) {
                cfg.ui_image_folders.push_back(v.get<std::string>());
            } else {
                diag.warn("ui.images", std::format("expected a folder such as \"assets/ui\", got {}; ignored",
                                                   json::describe(v)));
            }
        };
        if (it->is_array()) {
            for (const auto& v : *it) add(v);
        } else {
            add(*it);
        }
    }
}

}  // namespace

GameConfigResult parse_game_config(std::string_view text) {
    GameConfigResult result;
    json::ParseResult parsed = json::parse(text);
    if (!parsed.ok()) {
        result.error = parsed.error;
        return result;
    }
    const json::Value& root = parsed.value;
    if (!root.is_object()) {
        result.error = std::format("the top level of main.json must be an object, got {}", json::describe(root));
        return result;
    }

    json::Diagnostics diag;
    json::warn_unknown_keys(root, "",
                            {"name", "start_scene", "window", "render", "audio", "ui", "quit_on_escape",
                             "preview_model", "environment", "environment_rotation", "camera"},
                            diag);
    for (std::string_view removed : {"preview_model", "environment", "environment_rotation", "camera"}) {
        if (root.contains(removed)) {
            diag.warn(removed, "this Phase 2-3 key was removed; scenes now provide models, the environment and the "
                               "camera (see docs/scene-format.md). Ignored");
        }
    }

    GameConfig& cfg = result.config;
    if (const auto it = root.find("name"); it != root.end()) {
        if (it->is_string() && !it->get_ref<const std::string&>().empty()) {
            cfg.name = it->get<std::string>();
            result.name_from_file = true;
        } else {
            diag.warn("name", std::format("expected a non-empty string, got {}; using the default",
                                          json::describe(*it)));
        }
    }
    if (const auto it = root.find("start_scene"); it != root.end()) {
        if (it->is_string() && !it->get_ref<const std::string&>().empty()) {
            cfg.start_scene = it->get<std::string>();
        } else {
            diag.warn("start_scene", std::format("expected a path such as \"scenes/main.json\", got {}; starting "
                                                 "with an empty scene",
                                                 json::describe(*it)));
        }
    }

    bool title_set = false;
    if (const auto it = root.find("window"); it != root.end()) {
        const json::Value& window = *it;
        if (!window.is_object()) {
            diag.warn("window", std::format("expected an object, got {}; using the defaults", json::describe(window)));
        } else {
            json::warn_unknown_keys(window, "window", {"title", "width", "height"}, diag);
            if (const auto t = window.find("title"); t != window.end()) {
                if (t->is_string() && !t->get_ref<const std::string&>().empty()) {
                    cfg.window_title = t->get<std::string>();
                    title_set = true;
                } else {
                    diag.warn("window.title", std::format("expected a non-empty string, got {}; using the default",
                                                          json::describe(*t)));
                }
            }
            const auto w = window_size(window, "width", diag);
            const auto h = window_size(window, "height", diag);
            if (w && h) {
                cfg.window_width = *w;
                cfg.window_height = *h;
                result.size_from_file = true;
            } else if (w || h) {
                diag.warn("window", "width and height must be given together; using the default size");
            }
        }
    }
    if (const auto it = root.find("render"); it != root.end()) read_render(*it, cfg, diag);
    if (const auto it = root.find("audio"); it != root.end()) read_audio(*it, cfg, diag);
    if (const auto it = root.find("ui"); it != root.end()) read_ui(*it, cfg, diag);
    if (const auto it = root.find("quit_on_escape"); it != root.end()) {
        if (it->is_boolean()) {
            cfg.quit_on_escape = it->get<bool>();
        } else {
            diag.warn("quit_on_escape", std::format("expected true or false, got {}; using the default (true)",
                                                    json::describe(*it)));
        }
    }

    if (!title_set && result.name_from_file) cfg.window_title = cfg.name;
    result.title_from_file = title_set || result.name_from_file;
    result.warnings = std::move(diag.warnings);
    return result;
}

}  // namespace engine
