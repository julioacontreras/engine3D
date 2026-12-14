#include "assets/EffectFile.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <format>
#include <memory>
#include <span>

#include "assets/AssetManager.h"
#include "assets/Image.h"
#include "assets/TextureLoader.h"
#include "core/JsonUtil.h"
#include "platform/FileSystem.h"
#include "rendering/ParticleLibrary.h"

namespace engine::fx {
namespace {

using json::Diagnostics;
using json::Value;

constexpr int kMaxExtendsDepth = 8;

std::string got(const Value& v) {
    if (v.is_number() || v.is_boolean()) return v.dump();
    if (v.is_string()) {
        std::string s = v.dump();
        if (s.size() > 40) s = s.substr(0, 37) + "...\"";
        return std::format("the string {}", s);
    }
    return std::string(json::describe(v));
}

std::string num_text(double d) { return std::format("{}", json::tidy(static_cast<float>(d))); }

bool read_number(const Value& v, const std::string& path, Diagnostics& diag, float& out, float min, float max,
                 std::string_view unit = {}) {
    if (!v.is_number() || !std::isfinite(v.get<double>())) {
        diag.error(path, std::format("expected a number{}, got {}; keeping {}", unit, got(v), json::tidy(out)));
        return false;
    }
    const double d = v.get<double>();
    if (d < min || d > max) {
        diag.error(path, std::format("expected a number in [{}, {}]{}, got {}; keeping {}", num_text(min),
                                     num_text(max), unit, num_text(d), json::tidy(out)));
        return false;
    }
    out = static_cast<float>(d);
    return true;
}

bool read_uint(const Value& v, const std::string& path, Diagnostics& diag, std::uint32_t& out, std::uint32_t min,
               std::uint32_t max, std::string_view unit = {}) {
    if (!v.is_number_integer() || v.get<std::int64_t>() < min || v.get<std::int64_t>() > max) {
        diag.error(path, std::format("expected a whole number in [{}, {}]{}, got {}; keeping {}", min, max, unit,
                                     got(v), out));
        return false;
    }
    out = static_cast<std::uint32_t>(v.get<std::int64_t>());
    return true;
}

bool read_bool(const Value& v, const std::string& path, Diagnostics& diag, bool& out) {
    if (!v.is_boolean()) {
        diag.error(path, std::format("expected true or false, got {}; keeping {}", got(v), out));
        return false;
    }
    out = v.get<bool>();
    return true;
}

bool read_string(const Value& v, const std::string& path, Diagnostics& diag, std::string& out,
                 std::string_view example) {
    if (!v.is_string() || v.get_ref<const std::string&>().empty()) {
        diag.error(path, std::format("expected a non-empty string such as \"{}\", got {}", example, got(v)));
        return false;
    }
    out = v.get<std::string>();
    return true;
}

bool read_vec3(const Value& v, const std::string& path, Diagnostics& diag, glm::vec3& out) {
    bool ok = v.is_array() && v.size() == 3;
    if (ok) {
        for (const Value& e : v) ok = ok && e.is_number() && std::isfinite(e.get<double>());
    }
    if (!ok) {
        diag.error(path, std::format("expected an array of 3 numbers such as [0, 1, 0], got {}; keeping [{}, {}, {}]",
                                     v.is_array() ? std::format("an array of {} values", v.size()) : got(v),
                                     json::tidy(out.x), json::tidy(out.y), json::tidy(out.z)));
        return false;
    }
    out = glm::vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
    return true;
}

// A number, or [min, max] (min <= max).
bool read_range(const Value& v, const std::string& path, Diagnostics& diag, float& lo, float& hi, float min, float max,
                std::string_view unit = {}) {
    float a = lo, b = hi;
    if (v.is_number()) {
        if (!read_number(v, path, diag, a, min, max, unit)) return false;
        lo = hi = a;
        return true;
    }
    if (v.is_array() && v.size() == 2 && v[0].is_number() && v[1].is_number()) {
        if (!read_number(v[0], json::join(path, 0), diag, a, min, max, unit) ||
            !read_number(v[1], json::join(path, 1), diag, b, min, max, unit)) {
            return false;
        }
        if (a > b) {
            diag.error(path, std::format("the range [{}, {}] has min above max; keeping [{}, {}]", num_text(a),
                                         num_text(b), json::tidy(lo), json::tidy(hi)));
            return false;
        }
        lo = a;
        hi = b;
        return true;
    }
    diag.error(path, std::format("expected a number or a [min, max] pair{}, got {}; keeping [{}, {}]", unit, got(v),
                                 json::tidy(lo), json::tidy(hi)));
    return false;
}

float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

// [r, g, b] linear (may exceed 1 for HDR colors), or "#rrggbb" in sRGB.
bool read_color(const Value& v, const std::string& path, Diagnostics& diag, glm::vec3& out) {
    if (v.is_string()) {
        const std::string& s = v.get_ref<const std::string&>();
        bool ok = s.size() == 7 && s[0] == '#';
        unsigned rgb = 0;
        for (std::size_t i = 1; ok && i < s.size(); ++i) {
            const char c = s[i];
            const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
                          : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (d < 0) ok = false;
            rgb = rgb * 16 + static_cast<unsigned>(std::max(d, 0));
        }
        if (!ok) {
            diag.error(path, std::format("expected a color: [r, g, b] (linear) or \"#rrggbb\" (sRGB), got {}; keeping "
                                         "[{}, {}, {}]",
                                         got(v), json::tidy(out.x), json::tidy(out.y), json::tidy(out.z)));
            return false;
        }
        out = {srgb_to_linear(static_cast<float>((rgb >> 16) & 255) / 255.0f),
               srgb_to_linear(static_cast<float>((rgb >> 8) & 255) / 255.0f),
               srgb_to_linear(static_cast<float>(rgb & 255) / 255.0f)};
        return true;
    }
    glm::vec3 c = out;
    if (!read_vec3(v, path, diag, c)) return false;
    if (c.x < 0 || c.y < 0 || c.z < 0) {
        diag.error(path, "color components must be 0 or more; keeping the previous color");
        return false;
    }
    out = c;
    return true;
}

// Curve: a number (constant) or [[t, value], ...] with t in [0, 1].
bool read_curve(const Value& v, const std::string& path, Diagnostics& diag, Curve& out, float min, float max) {
    if (v.is_number()) {
        float x = out.count > 0 ? out.keys[0].value : 1.0f;
        if (!read_number(v, path, diag, x, min, max)) return false;
        out = Curve::constant(x);
        return true;
    }
    if (!v.is_array() || v.empty()) {
        diag.error(path, std::format("expected a number or a list of [t, value] keys such as [[0, 0], [0.2, 1], "
                                     "[1, 0]], got {}; keeping the previous curve",
                                     v.is_array() ? "an empty array" : got(v)));
        return false;
    }
    Curve c;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string kp = json::join(path, i);
        const Value& k = v[i];
        if (!k.is_array() || k.size() != 2 || !k[0].is_number() || !k[1].is_number()) {
            diag.error(kp, std::format("expected a key [t, value] (two numbers), got {}; keeping the previous curve",
                                       k.is_array() ? std::format("an array of {} values", k.size()) : got(k)));
            return false;
        }
        float t = 0, x = 0;
        if (!read_number(k[0], json::join(kp, 0), diag, t, 0.0f, 1.0f, " (age 0 = birth, 1 = death)") ||
            !read_number(k[1], json::join(kp, 1), diag, x, min, max)) {
            return false;
        }
        if (c.count == kMaxCurveKeys) {
            diag.warn(path, std::format("more than {} keys; the extra keys are ignored", kMaxCurveKeys));
            break;
        }
        c.keys[c.count++] = {t, x};
    }
    std::stable_sort(c.keys.begin(), c.keys.begin() + c.count,
                     [](const CurveKey& a, const CurveKey& b) { return a.t < b.t; });
    out = c;
    return true;
}

// Gradient: one color (constant) or [[t, color], ...].
bool read_gradient(const Value& v, const std::string& path, Diagnostics& diag, Gradient& out) {
    const bool is_color = v.is_string() || (v.is_array() && v.size() == 3 && v[0].is_number());
    if (is_color) {
        glm::vec3 c = out.count > 0 ? out.keys[0].color : glm::vec3(1.0f);
        if (!read_color(v, path, diag, c)) return false;
        out = Gradient::constant(c);
        return true;
    }
    if (!v.is_array() || v.empty()) {
        diag.error(path, std::format("expected a color or a list of [t, color] keys such as [[0, [1, 0.8, 0.4]], "
                                     "[1, [0.5, 0.1, 0]]], got {}; keeping the previous gradient",
                                     v.is_array() ? "an empty array" : got(v)));
        return false;
    }
    Gradient g;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string kp = json::join(path, i);
        const Value& k = v[i];
        if (!k.is_array() || k.size() != 2 || !k[0].is_number()) {
            diag.error(kp, std::format("expected a key [t, color], got {}; keeping the previous gradient", got(k)));
            return false;
        }
        float t = 0;
        glm::vec3 c(1.0f);
        if (!read_number(k[0], json::join(kp, 0), diag, t, 0.0f, 1.0f, " (age 0 = birth, 1 = death)") ||
            !read_color(k[1], json::join(kp, 1), diag, c)) {
            return false;
        }
        if (g.count == kMaxCurveKeys) {
            diag.warn(path, std::format("more than {} keys; the extra keys are ignored", kMaxCurveKeys));
            break;
        }
        g.keys[g.count++] = {t, c};
    }
    std::stable_sort(g.keys.begin(), g.keys.begin() + g.count,
                     [](const GradientKey& a, const GradientKey& b) { return a.t < b.t; });
    out = g;
    return true;
}

template <typename E>
struct EnumName {
    std::string_view name;
    E value;
};

template <typename E, std::size_t N>
bool read_enum(const Value& v, const std::string& path, Diagnostics& diag, E& out, const EnumName<E> (&table)[N]) {
    if (v.is_string()) {
        const std::string& s = v.get_ref<const std::string&>();
        for (const auto& e : table) {
            if (e.name == s) {
                out = e.value;
                return true;
            }
        }
    }
    std::string list;
    std::string current;
    for (const auto& e : table) {
        if (!list.empty()) list += ", ";
        list += std::format("\"{}\"", e.name);
        if (e.value == out) current = e.name;
    }
    diag.error(path, std::format("expected one of {}, got {}; keeping \"{}\"", list, got(v), current));
    return false;
}

constexpr EnumName<EmitterShape> kShapes[] = {{"point", EmitterShape::Point},   {"sphere", EmitterShape::Sphere},
                                              {"hemisphere", EmitterShape::Hemisphere}, {"cone", EmitterShape::Cone},
                                              {"box", EmitterShape::Box},       {"disc", EmitterShape::Disc},
                                              {"mesh", EmitterShape::Mesh}};
constexpr EnumName<RenderMode> kModes[] = {{"billboard", RenderMode::Billboard},
                                           {"stretched", RenderMode::Stretched},
                                           {"ribbon", RenderMode::Ribbon}};
constexpr EnumName<BlendMode> kBlends[] = {{"additive", BlendMode::Additive},
                                           {"alpha", BlendMode::Alpha},
                                           {"premultiplied", BlendMode::Premultiplied}};
constexpr EnumName<LightingMode> kLightings[] = {{"unlit", LightingMode::Unlit}, {"lit", LightingMode::Lit}};
constexpr EnumName<CollisionMode> kCollisions[] = {{"none", CollisionMode::None},
                                                   {"depth", CollisionMode::Depth},
                                                   {"height_map", CollisionMode::HeightMap}};
constexpr EnumName<BuiltinTexture> kTextures[] = {{"soft_circle", BuiltinTexture::SoftCircle},
                                                  {"smoke", BuiltinTexture::Smoke},
                                                  {"fire", BuiltinTexture::Fire},
                                                  {"spark", BuiltinTexture::Spark},
                                                  {"rain_streak", BuiltinTexture::RainStreak},
                                                  {"snowflake", BuiltinTexture::Snowflake},
                                                  {"magic_glow", BuiltinTexture::MagicGlow},
                                                  {"magic_star", BuiltinTexture::MagicStar},
                                                  {"trail", BuiltinTexture::Trail}};

template <typename Fn>
void each_field(const Value& obj, const std::string& path, std::initializer_list<std::string_view> known,
                Diagnostics& diag, Fn&& fn) {
    json::warn_unknown_keys(obj, path, known, diag);
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        for (std::string_view k : known) {
            if (k == it.key()) {
                fn(it.key(), it.value(), json::join(path, it.key()));
                break;
            }
        }
    }
}

bool expect_object(const Value& v, const std::string& path, Diagnostics& diag) {
    if (v.is_object()) return true;
    diag.error(path, std::format("expected an object {{ ... }}, got {}; ignored", got(v)));
    return false;
}

void read_shape(const Value& v, const std::string& path, Diagnostics& diag, ShapeDesc& s) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"type", "radius", "thickness", "angle", "half_extents", "offset", "mesh", "normal_offset"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "type") read_enum(f, p, diag, s.type, kShapes);
                   if (k == "mesh") read_string(f, p, diag, s.mesh_name, "Body");
                   if (k == "normal_offset") read_number(f, p, diag, s.normal_offset, -10.0f, 10.0f, " of metres");
                   if (k == "radius") read_number(f, p, diag, s.radius, 0.0f, 1000.0f, " of metres");
                   if (k == "thickness") read_number(f, p, diag, s.thickness, 0.0f, 1.0f);
                   if (k == "angle") read_number(f, p, diag, s.angle_degrees, 0.0f, 89.0f, " of degrees");
                   if (k == "half_extents") {
                       if (f.is_number()) {
                           float x = s.box_half_extents.x;
                           if (read_number(f, p, diag, x, 0.0f, 1000.0f, " of metres")) s.box_half_extents = glm::vec3(x);
                       } else {
                           read_vec3(f, p, diag, s.box_half_extents);
                       }
                   }
                   if (k == "offset") read_vec3(f, p, diag, s.offset);
               });
}

void read_bursts(const Value& v, const std::string& path, Diagnostics& diag, std::vector<BurstDesc>& out) {
    if (!v.is_array()) {
        diag.error(path, std::format("expected a list of bursts [{{ \"time\": 0, \"count\": 30 }}], got {}; keeping "
                                     "the previous bursts",
                                     got(v)));
        return;
    }
    std::vector<BurstDesc> bursts;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string bp = json::join(path, i);
        if (!expect_object(v[i], bp, diag)) continue;
        BurstDesc b;
        each_field(v[i], bp, {"time", "count", "cycles", "interval"}, diag,
                   [&](const std::string& k, const Value& f, const std::string& p) {
                       if (k == "time") read_number(f, p, diag, b.time, 0.0f, 3600.0f, " of seconds");
                       if (k == "count") read_uint(f, p, diag, b.count, 0, 100000, " of particles");
                       if (k == "cycles") read_uint(f, p, diag, b.cycles, 0, 100000, " (0 = repeat forever)");
                       if (k == "interval") read_number(f, p, diag, b.interval, 0.001f, 3600.0f, " of seconds");
                   });
        bursts.push_back(b);
    }
    out = std::move(bursts);
}

void read_spawn(const Value& v, const std::string& path, Diagnostics& diag, SpawnDesc& s) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"rate", "bursts", "duration", "loop", "start_delay", "max_particles"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "rate") read_number(f, p, diag, s.rate, 0.0f, 1.0e6f, " of particles per second");
                   if (k == "bursts") read_bursts(f, p, diag, s.bursts);
                   if (k == "duration") read_number(f, p, diag, s.duration, 0.0f, 86400.0f, " of seconds");
                   if (k == "loop") read_bool(f, p, diag, s.loop);
                   if (k == "start_delay") read_number(f, p, diag, s.start_delay, 0.0f, 3600.0f, " of seconds");
                   if (k == "max_particles") read_uint(f, p, diag, s.max_particles, 1, 262144, " of particles");
               });
}

void read_motion(const Value& v, const std::string& path, Diagnostics& diag, MotionDesc& m) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path,
               {"lifetime", "speed", "velocity", "inherit_velocity", "gravity", "acceleration", "drag", "wind",
                "turbulence", "turbulence_frequency", "turbulence_speed"},
               diag, [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "lifetime") read_range(f, p, diag, m.lifetime_min, m.lifetime_max, 0.01f, 600.0f, " of seconds");
                   if (k == "speed") read_range(f, p, diag, m.speed_min, m.speed_max, -1000.0f, 1000.0f, " of m/s");
                   if (k == "velocity") read_vec3(f, p, diag, m.velocity);
                   if (k == "inherit_velocity") read_number(f, p, diag, m.inherit_velocity, 0.0f, 1.0f);
                   if (k == "gravity") read_number(f, p, diag, m.gravity, -100.0f, 100.0f, " in multiples of 9.81 m/s^2");
                   if (k == "acceleration") read_vec3(f, p, diag, m.acceleration);
                   if (k == "drag") read_number(f, p, diag, m.drag, 0.0f, 1000.0f, " per second");
                   if (k == "wind") read_number(f, p, diag, m.wind, 0.0f, 1.0f);
                   if (k == "turbulence") read_number(f, p, diag, m.turbulence, 0.0f, 1000.0f, " of m/s^2");
                   if (k == "turbulence_frequency") read_number(f, p, diag, m.turbulence_frequency, 0.001f, 100.0f, " per metre");
                   if (k == "turbulence_speed") read_number(f, p, diag, m.turbulence_speed, 0.0f, 100.0f, " per second");
               });
}

void read_appearance(const Value& v, const std::string& path, Diagnostics& diag, AppearanceDesc& a) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path,
               {"size", "rotation", "spin", "color", "opacity", "size_over_life", "rotation_over_life", "emissive",
                "emissive_intensity", "emission", "color_variation"},
               diag, [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "size") read_range(f, p, diag, a.size_min, a.size_max, 0.0f, 1000.0f, " of metres");
                   if (k == "rotation") read_range(f, p, diag, a.rotation_min, a.rotation_max, -3600.0f, 3600.0f, " of degrees");
                   if (k == "spin") read_range(f, p, diag, a.spin_min, a.spin_max, -100000.0f, 100000.0f, " of degrees per second");
                   if (k == "color") read_gradient(f, p, diag, a.color);
                   if (k == "opacity") read_curve(f, p, diag, a.opacity, 0.0f, 1.0f);
                   if (k == "size_over_life") read_curve(f, p, diag, a.size, 0.0f, 1000.0f);
                   if (k == "rotation_over_life") read_curve(f, p, diag, a.rotation, -100000.0f, 100000.0f);
                   if (k == "emissive") read_curve(f, p, diag, a.emissive, 0.0f, 1000.0f);
                   if (k == "emissive_intensity") read_number(f, p, diag, a.emissive_intensity, 0.0f, 1000.0f);
                   if (k == "emission") read_number(f, p, diag, a.emission, 0.0f, 1000.0f);
                   if (k == "color_variation") read_number(f, p, diag, a.color_variation, 0.0f, 1.0f);
               });
}

void read_flipbook(const Value& v, const std::string& path, Diagnostics& diag, FlipbookDesc& fb) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"columns", "rows", "frames", "frame_rate", "random_start", "blend_frames"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "columns") read_uint(f, p, diag, fb.columns, 1, 64);
                   if (k == "rows") read_uint(f, p, diag, fb.rows, 1, 64);
                   if (k == "frames") read_uint(f, p, diag, fb.frame_count, 1, 4096);
                   if (k == "frame_rate") read_number(f, p, diag, fb.frame_rate, 0.0f, 1000.0f, " of frames per second (0 = once over the lifetime)");
                   if (k == "random_start") read_bool(f, p, diag, fb.random_start);
                   if (k == "blend_frames") read_bool(f, p, diag, fb.blend_frames);
               });
    // Without "frames", the whole grid plays.
    if (!v.contains("frames") && (v.contains("columns") || v.contains("rows"))) fb.frame_count = fb.columns * fb.rows;
    if (fb.frame_count > fb.columns * fb.rows) {
        diag.error(path, std::format("frames ({}) is more than columns x rows ({}); using {}", fb.frame_count,
                                     fb.columns * fb.rows, fb.columns * fb.rows));
        fb.frame_count = fb.columns * fb.rows;
    }
}

// "texture": a built-in name, or a PNG / KTX2 file of the game folder (a flipbook atlas whose
// grid is "flipbook"). The file's pixels are read by load_effect (load_custom_textures).
void read_texture(const Value& v, const std::string& path, Diagnostics& diag, RenderDesc& r) {
    if (v.is_string()) {
        const std::string& s = v.get_ref<const std::string&>();
        std::string ext = std::filesystem::path(s).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".png" || ext == ".ktx2") {
            auto image = std::make_shared<TextureImage>();
            image->path = s;
            r.custom_texture = std::move(image);
            return;
        }
    }
    if (read_enum(v, path, diag, r.texture, kTextures)) r.custom_texture.reset();
}

void read_render(const Value& v, const std::string& path, Diagnostics& diag, RenderDesc& r) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path,
               {"mode", "blend", "texture", "flipbook", "stretch", "soft_fade", "camera_fade", "lighting", "lit_wrap",
                "lit_translucency", "distortion", "sort", "draw_order"},
               diag, [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "mode") read_enum(f, p, diag, r.mode, kModes);
                   if (k == "blend") read_enum(f, p, diag, r.blend, kBlends);
                   if (k == "texture") read_texture(f, p, diag, r);
                   if (k == "flipbook") read_flipbook(f, p, diag, r.flipbook);
                   if (k == "stretch") read_number(f, p, diag, r.stretch, 0.0f, 10.0f, " of seconds of length per m/s");
                   if (k == "soft_fade") read_number(f, p, diag, r.soft_fade, 0.0f, 100.0f, " of metres");
                   if (k == "camera_fade") read_number(f, p, diag, r.camera_fade, 0.0f, 100.0f, " of metres");
                   if (k == "lighting") read_enum(f, p, diag, r.lighting, kLightings);
                   if (k == "lit_wrap") read_number(f, p, diag, r.lit_wrap, 0.0f, 1.0f);
                   if (k == "lit_translucency") read_number(f, p, diag, r.lit_translucency, 0.0f, 100.0f);
                   if (k == "distortion") read_number(f, p, diag, r.distortion, 0.0f, 100.0f, " in percent of the screen");
                   if (k == "sort") read_bool(f, p, diag, r.sort);
                   if (k == "draw_order") read_uint(f, p, diag, r.draw_order, 0, 1000);
               });
}

void read_ribbon(const Value& v, const std::string& path, Diagnostics& diag, RibbonDesc& r) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"points_per_second", "width", "lifetime", "min_distance"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "points_per_second") read_number(f, p, diag, r.points_per_second, 1.0f, 1000.0f);
                   if (k == "width") read_number(f, p, diag, r.width, 0.0f, 100.0f, " of metres");
                   if (k == "lifetime") read_number(f, p, diag, r.lifetime, 0.01f, 60.0f, " of seconds");
                   if (k == "min_distance") read_number(f, p, diag, r.min_distance, 0.0f, 10.0f, " of metres");
               });
}

// `splash_name`: set when "splash_emitter" is a name; resolved once every emitter is known.
void read_collision(const Value& v, const std::string& path, Diagnostics& diag, CollisionDesc& c,
                    std::string& splash_name, std::string& splash_path) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"mode", "bounce", "friction", "kill", "splash_emitter", "splash_count", "shapes"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "mode") read_enum(f, p, diag, c.mode, kCollisions);
                   if (k == "shapes") read_bool(f, p, diag, c.shapes);
                   if (k == "bounce") read_number(f, p, diag, c.bounce, 0.0f, 1.0f);
                   if (k == "friction") read_number(f, p, diag, c.friction, 0.0f, 1.0f);
                   if (k == "kill") read_bool(f, p, diag, c.kill);
                   if (k == "splash_count") read_uint(f, p, diag, c.splash_count, 0, 64, " of particles per hit");
                   if (k == "splash_emitter") {
                       if (f.is_string()) {
                           splash_name = f.get<std::string>();
                           splash_path = p;
                       } else if (f.is_null()) {
                           c.splash_emitter = -1;
                       } else if (f.is_number_integer() && f.get<std::int64_t>() >= 0 &&
                                  f.get<std::int64_t>() < static_cast<std::int64_t>(kMaxEmittersPerEffect)) {
                           c.splash_emitter = static_cast<std::int32_t>(f.get<std::int64_t>());
                       } else {
                           diag.error(p, std::format("expected the name of an emitter of this effect, its index, or "
                                                     "null, got {}; keeping {}",
                                                     got(f), c.splash_emitter));
                       }
                   }
               });
}

void read_camera_volume(const Value& v, const std::string& path, Diagnostics& diag, CameraVolumeDesc& c) {
    if (!expect_object(v, path, diag)) return;
    c.enabled = true;  // naming the volume turns it on, unless "enabled": false
    each_field(v, path, {"enabled", "half_extents", "height_offset"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "enabled") read_bool(f, p, diag, c.enabled);
                   if (k == "half_extents") read_vec3(f, p, diag, c.half_extents);
                   if (k == "height_offset") read_number(f, p, diag, c.height_offset, -1000.0f, 1000.0f, " of metres");
               });
}

void read_light(const Value& v, const std::string& path, Diagnostics& diag, LightDesc& l) {
    if (!expect_object(v, path, diag)) return;
    l.enabled = true;  // naming the light turns it on, unless "enabled": false
    each_field(v, path, {"enabled", "color", "intensity", "radius", "flicker", "flicker_speed", "offset"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "enabled") read_bool(f, p, diag, l.enabled);
                   if (k == "color") read_color(f, p, diag, l.color);
                   if (k == "intensity") read_number(f, p, diag, l.intensity, 0.0f, 1.0e6f, " of candela");
                   if (k == "radius") read_number(f, p, diag, l.radius, 0.0f, 1000.0f, " of metres");
                   if (k == "flicker") read_number(f, p, diag, l.flicker, 0.0f, 1.0f);
                   if (k == "flicker_speed") read_number(f, p, diag, l.flicker_speed, 0.0f, 100.0f);
                   if (k == "offset") read_vec3(f, p, diag, l.offset);
               });
}

// "emit_from": "mesh" (the surface of the mesh the effect is attached to), "shape" (back to
// the shape's own type: a sphere when it was a mesh), or { "mesh": "<glTF mesh name>",
// "normal_offset": m } for a named mesh of that model.
void read_emit_from(const Value& v, const std::string& path, Diagnostics& diag, ShapeDesc& s) {
    if (v.is_string() && v.get_ref<const std::string&>() == "mesh") {
        s.type = EmitterShape::Mesh;
        return;
    }
    if (v.is_string() && v.get_ref<const std::string&>() == "shape") {
        if (s.type == EmitterShape::Mesh) s.type = EmitterShape::Sphere;
        return;
    }
    if (v.is_object()) {
        s.type = EmitterShape::Mesh;
        each_field(v, path, {"mesh", "normal_offset"}, diag, [&](const std::string& k, const Value& f, const std::string& p) {
            if (k == "mesh") read_string(f, p, diag, s.mesh_name, "Body");
            if (k == "normal_offset") read_number(f, p, diag, s.normal_offset, -10.0f, 10.0f, " of metres");
        });
        return;
    }
    diag.error(path, std::format("expected \"mesh\", \"shape\" or {{ \"mesh\": \"<glTF mesh name>\" }}, got {}; ignored",
                                 got(v)));
}

// Reads the keys of one emitter object into `e` (which holds the defaults or the base).
void read_emitter(const Value& v, const std::string& path, Diagnostics& diag, EmitterDesc& e, std::string& splash_name,
                  std::string& splash_path) {
    each_field(v, path,
               {"name", "remove", "local_space", "shape", "spawn", "motion", "appearance", "render", "ribbon",
                "collision", "camera_volume", "emit_from"},
               diag, [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "name") read_string(f, p, diag, e.name, "flames");
                   if (k == "emit_from") read_emit_from(f, p, diag, e.shape);
                   if (k == "local_space") read_bool(f, p, diag, e.local_space);
                   if (k == "shape") read_shape(f, p, diag, e.shape);
                   if (k == "spawn") read_spawn(f, p, diag, e.spawn);
                   if (k == "motion") read_motion(f, p, diag, e.motion);
                   if (k == "appearance") read_appearance(f, p, diag, e.appearance);
                   if (k == "render") read_render(f, p, diag, e.render);
                   if (k == "ribbon") read_ribbon(f, p, diag, e.ribbon);
                   if (k == "collision") read_collision(f, p, diag, e.collision, splash_name, splash_path);
                   if (k == "camera_volume") read_camera_volume(f, p, diag, e.camera_volume);
               });
}

struct Context {
    std::filesystem::path game_folder;
    std::vector<std::string>* errors = nullptr;
    std::vector<std::string>* warnings = nullptr;
    std::vector<std::string> stack;  // files being read ("extends" cycle detection)
};

bool load_into(Context& ctx, std::string_view reference, EffectDesc& out, std::string_view from_file, int depth);

// Applies the effect object `root` of `file` on top of `out` (the base, or an empty effect).
void apply_effect(const Value& root, Diagnostics& diag, EffectDesc& out) {
    std::vector<std::pair<std::size_t, std::pair<std::string, std::string>>> splashes;  // emitter, name, path
    each_field(root, "", {"name", "extends", "light", "emitters"}, diag,
               [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "name") read_string(f, p, diag, out.name, "campfire");
                   if (k == "light") read_light(f, p, diag, out.light);
                   if (k != "emitters") return;
                   if (!f.is_array()) {
                       diag.error(p, std::format("expected a list of emitters [ {{ ... }}, ... ], got {}; keeping the "
                                                 "previous emitters",
                                                 got(f)));
                       return;
                   }
                   for (std::size_t i = 0; i < f.size(); ++i) {
                       const std::string ep = json::join(p, i);
                       const Value& ev = f[i];
                       if (!expect_object(ev, ep, diag)) continue;
                       // An emitter whose name matches one of the base's patches it; others are new.
                       std::string name;
                       if (const auto n = ev.find("name"); n != ev.end() && n->is_string()) name = n->get<std::string>();
                       std::size_t index = out.emitters.size();
                       bool patch = false;
                       if (!name.empty()) {
                           for (std::size_t j = 0; j < out.emitters.size(); ++j) {
                               if (out.emitters[j].name == name) {
                                   index = j;
                                   patch = true;
                                   break;
                               }
                           }
                       }
                       if (patch && ev.contains("remove")) {
                           bool remove = false;
                           if (read_bool(ev["remove"], json::join(ep, "remove"), diag, remove) && remove) {
                               out.emitters.erase(out.emitters.begin() + static_cast<std::ptrdiff_t>(index));
                               for (auto& s : splashes) {
                                   if (s.first > index) --s.first;
                               }
                               continue;
                           }
                       } else if (ev.contains("remove")) {
                           diag.warn(json::join(ep, "remove"),
                                     "only removes an emitter of the \"extends\" base that has this name; ignored");
                       }
                       if (!patch) {
                           if (out.emitters.size() >= kMaxEmittersPerEffect) {
                               diag.error(ep, std::format("an effect has at most {} emitters; this one is ignored",
                                                          kMaxEmittersPerEffect));
                               continue;
                           }
                           EmitterDesc fresh;
                           fresh.name = name.empty() ? std::format("emitter {}", out.emitters.size()) : name;
                           out.emitters.push_back(std::move(fresh));
                       }
                       std::string splash_name, splash_path;
                       read_emitter(ev, ep, diag, out.emitters[index], splash_name, splash_path);
                       if (!splash_name.empty()) splashes.push_back({index, {splash_name, splash_path}});
                   }
               });
    for (const auto& [index, np] : splashes) {
        if (index >= out.emitters.size()) continue;
        std::int32_t found = -1;
        for (std::size_t j = 0; j < out.emitters.size(); ++j) {
            if (out.emitters[j].name == np.first) found = static_cast<std::int32_t>(j);
        }
        if (found < 0) {
            std::string names;
            for (const EmitterDesc& e : out.emitters) names += (names.empty() ? "\"" : ", \"") + e.name + "\"";
            diag.error(np.second, std::format("no emitter of this effect is named \"{}\" (emitters: {}); no splash",
                                              np.first, names));
        }
        out.emitters[index].collision.splash_emitter = found;
    }
}

bool apply_text(Context& ctx, std::string_view text, std::string_view file, EffectDesc& out, int depth) {
    Diagnostics diag;
    auto flush = [&] {
        for (const std::string& m : diag.errors) ctx.errors->push_back(std::format("{}: {}", file, m));
        for (const std::string& m : diag.warnings) ctx.warnings->push_back(std::format("{}: {}", file, m));
    };
    json::ParseResult parsed = json::parse(text);
    if (!parsed.ok()) {
        ctx.errors->push_back(std::format("{}: {} (the file is not valid JSON)", file, parsed.error));
        return false;
    }
    const Value& root = parsed.value;
    if (!root.is_object()) {
        ctx.errors->push_back(std::format("{}: the top level must be an object {{ \"emitters\": [...] }}, got {}", file,
                                          json::describe(root)));
        return false;
    }
    if (const auto it = root.find("extends"); it != root.end()) {
        std::string base;
        if (!read_string(*it, "extends", diag, base, "builtin:fire")) {
            flush();
            return false;
        }
        flush();
        diag = {};
        if (!load_into(ctx, base, out, file, depth + 1)) return false;
    } else {
        out = EffectDesc{};
    }
    apply_effect(root, diag, out);
    if (out.emitters.empty()) diag.warn("emitters", "the effect has no emitters; nothing will be drawn");
    flush();
    return true;
}

bool load_into(Context& ctx, std::string_view reference, EffectDesc& out, std::string_view from_file, int depth) {
    if (is_builtin_reference(reference)) {
        const std::string_view name = reference.substr(kBuiltinPrefix.size());
        std::optional<EffectDesc> d = builtin_effect(name);
        if (!d) {
            std::string list;
            for (std::string_view n : builtin_effect_names()) {
                if (!list.empty()) list += ", ";
                list += n;
            }
            ctx.errors->push_back(std::format("{}: extends: there is no built-in effect \"{}\"; the built-in effects "
                                              "are: {}",
                                              from_file.empty() ? std::string("effect") : std::string(from_file), name,
                                              list));
            return false;
        }
        out = std::move(*d);
        return true;
    }
    const std::string where = from_file.empty() ? std::string("effect") : std::string(from_file);
    if (depth > kMaxExtendsDepth) {
        ctx.errors->push_back(std::format("{}: extends: more than {} levels of \"extends\"", where, kMaxExtendsDepth));
        return false;
    }
    const std::string key = normalize_game_path(reference);
    if (std::find(ctx.stack.begin(), ctx.stack.end(), key) != ctx.stack.end()) {
        ctx.errors->push_back(std::format("{}: extends: \"{}\" extends itself (a cycle)", where, reference));
        return false;
    }
    std::filesystem::path absolute;
    std::string error;
    if (!resolve_game_path(ctx.game_folder, reference, absolute, error)) {
        ctx.errors->push_back(std::format("{}: {}{}", where, from_file.empty() ? "" : "extends: ", error));
        return false;
    }
    auto text = fs::read_text_file(absolute, error);
    if (!text) {
        ctx.errors->push_back(std::format("{}: {}", key, error));
        return false;
    }
    ctx.stack.push_back(key);
    const bool ok = apply_text(ctx, *text, key, out, depth);
    ctx.stack.pop_back();
    return ok;
}

}  // namespace

EffectParseResult parse_effect(std::string_view text, std::string_view file, const std::filesystem::path& game_folder) {
    EffectParseResult r;
    Context ctx;
    ctx.game_folder = game_folder;
    ctx.errors = &r.errors;
    ctx.warnings = &r.warnings;
    ctx.stack.push_back(normalize_game_path(file));
    EffectDesc desc;
    if (apply_text(ctx, text, file, desc, 0)) {
        if (desc.name.empty()) desc.name = std::filesystem::path(file).stem().string();
        r.effect = std::move(desc);
    }
    return r;
}

std::shared_ptr<const TextureImage> load_texture_image(const std::filesystem::path& game_folder, const std::string& path,
                                                       std::string& error) {
    std::filesystem::path absolute;
    if (!resolve_game_path(game_folder, path, absolute, error)) return nullptr;
    auto bytes = fs::read_text_file(absolute, error);
    if (!bytes) return nullptr;
    const auto* data = reinterpret_cast<const std::byte*>(bytes->data());
    const std::span<const std::byte> encoded(data, bytes->size());
    auto image = std::make_shared<TextureImage>();
    image->path = path;
    if (is_ktx2(encoded)) {
        TextureData t;
        if (!decode_texture(encoded, true, TranscodeTarget::RGBA8, t, error)) return nullptr;
        if ((t.format != rhi::Format::RGBA8Unorm && t.format != rhi::Format::RGBA8Srgb) || t.mips.empty()) {
            error = "a KTX2 flipbook must hold RGBA8 (sRGB) or Basis Universal data";
            return nullptr;
        }
        image->width = t.width;
        image->height = t.height;
        image->rgba = std::move(t.mips[0]);
    } else {
        ImageRgba8 decoded;
        if (!decode_image_rgba8(encoded, decoded, error)) return nullptr;
        image->width = decoded.width;
        image->height = decoded.height;
        image->rgba = std::move(decoded.mips[0]);
    }
    if (image->width == 0 || image->height == 0 || image->width > 8192 || image->height > 8192 ||
        image->rgba.size() != std::size_t{image->width} * image->height * 4) {
        error = std::format("unsupported size {} x {} (1 to 8192 pixels per side)", image->width, image->height);
        return nullptr;
    }
    return image;
}

// Reads the pixels of every emitter's custom texture (each file once). A file that fails keeps
// the emitter on its built-in texture, with an error.
void load_custom_textures(const std::filesystem::path& game_folder, std::string_view file, EffectDesc& desc,
                          std::vector<std::string>& errors) {
    std::vector<std::shared_ptr<const TextureImage>> loaded;
    for (std::size_t i = 0; i < desc.emitters.size(); ++i) {
        RenderDesc& r = desc.emitters[i].render;
        if (!r.custom_texture || !r.custom_texture->rgba.empty()) continue;
        const std::string path = r.custom_texture->path;
        r.custom_texture.reset();
        for (const auto& img : loaded) {
            if (img->path == path) r.custom_texture = img;
        }
        if (r.custom_texture) continue;
        std::string error;
        std::shared_ptr<const TextureImage> img = load_texture_image(game_folder, path, error);
        if (!img) {
            errors.push_back(std::format("{}: emitters[{}].render.texture: \"{}\": {}; drawing the built-in texture", file,
                                         i, path, error));
            continue;
        }
        loaded.push_back(img);
        r.custom_texture = std::move(img);
    }
}

EffectParseResult load_effect(const std::filesystem::path& game_folder, std::string_view reference) {
    EffectParseResult r;
    Context ctx;
    ctx.game_folder = game_folder;
    ctx.errors = &r.errors;
    ctx.warnings = &r.warnings;
    EffectDesc desc;
    if (load_into(ctx, reference, desc, {}, 0)) {
        if (desc.name.empty()) desc.name = std::filesystem::path(reference).stem().string();
        if (!is_builtin_reference(reference)) load_custom_textures(game_folder, reference, desc, r.errors);
        r.effect = std::move(desc);
    }
    return r;
}

// ---- Writing (write_effect) -------------------------------------------------------------------
namespace {

// A float as parse_effect reads it back exactly: the shortest decimal form, whole numbers as
// integers ("70", not "70.0").
Value num(float f) {
    const double d = json::tidy(f);
    if (std::abs(d) < 1.0e9 && d == std::floor(d)) return Value(static_cast<std::int64_t>(d));
    return Value(d);
}

Value vec3(const glm::vec3& v) { return Value::array({num(v.x), num(v.y), num(v.z)}); }

Value range(float lo, float hi) { return lo == hi ? num(lo) : Value::array({num(lo), num(hi)}); }

template <typename E, std::size_t N>
Value enum_name(E value, const EnumName<E> (&table)[N]) {
    for (const auto& e : table) {
        if (e.value == value) return Value(std::string(e.name));
    }
    return Value(std::string(table[0].name));
}

bool same_curve(const Curve& a, const Curve& b) {
    if (a.count != b.count) return false;
    for (std::uint32_t i = 0; i < a.count; ++i) {
        if (a.keys[i].t != b.keys[i].t || a.keys[i].value != b.keys[i].value) return false;
    }
    return true;
}

bool same_gradient(const Gradient& a, const Gradient& b) {
    if (a.count != b.count) return false;
    for (std::uint32_t i = 0; i < a.count; ++i) {
        if (a.keys[i].t != b.keys[i].t || a.keys[i].color != b.keys[i].color) return false;
    }
    return true;
}

// A single key at t = 0 is a constant (a number); anything else the list of keys.
Value curve(const Curve& c) {
    if (c.count == 1 && c.keys[0].t == 0.0f) return num(c.keys[0].value);
    Value out = Value::array();
    for (std::uint32_t i = 0; i < c.count; ++i) out.push_back(Value::array({num(c.keys[i].t), num(c.keys[i].value)}));
    return out;
}

Value gradient(const Gradient& g) {
    if (g.count == 1 && g.keys[0].t == 0.0f) return vec3(g.keys[0].color);
    Value out = Value::array();
    for (std::uint32_t i = 0; i < g.count; ++i) out.push_back(Value::array({num(g.keys[i].t), vec3(g.keys[i].color)}));
    return out;
}

// Adds `key` to `obj` when the value differs from the default.
template <typename T>
void put_if(Value& obj, const char* key, const T& value, const T& def, Value json_value) {
    if (!(value == def)) obj[key] = std::move(json_value);
}

Value write_shape(const ShapeDesc& s) {
    const ShapeDesc d;
    Value o = Value::object();
    put_if(o, "type", s.type, d.type, enum_name(s.type, kShapes));
    put_if(o, "radius", s.radius, d.radius, num(s.radius));
    put_if(o, "thickness", s.thickness, d.thickness, num(s.thickness));
    put_if(o, "angle", s.angle_degrees, d.angle_degrees, num(s.angle_degrees));
    if (s.box_half_extents != d.box_half_extents) {
        const glm::vec3& h = s.box_half_extents;
        o["half_extents"] = h.x == h.y && h.y == h.z ? num(h.x) : vec3(h);
    }
    put_if(o, "offset", s.offset, d.offset, vec3(s.offset));
    if (!s.mesh_name.empty()) o["mesh"] = s.mesh_name;
    put_if(o, "normal_offset", s.normal_offset, d.normal_offset, num(s.normal_offset));
    return o;
}

Value write_spawn(const SpawnDesc& s) {
    const SpawnDesc d;
    Value o = Value::object();
    put_if(o, "rate", s.rate, d.rate, num(s.rate));
    if (!s.bursts.empty()) {
        const BurstDesc db;
        Value list = Value::array();
        for (const BurstDesc& b : s.bursts) {
            Value bo = Value::object({{"time", num(b.time)}, {"count", b.count}});
            put_if(bo, "cycles", b.cycles, db.cycles, Value(b.cycles));
            put_if(bo, "interval", b.interval, db.interval, num(b.interval));
            list.push_back(std::move(bo));
        }
        o["bursts"] = std::move(list);
    }
    put_if(o, "duration", s.duration, d.duration, num(s.duration));
    put_if(o, "loop", s.loop, d.loop, Value(s.loop));
    put_if(o, "start_delay", s.start_delay, d.start_delay, num(s.start_delay));
    put_if(o, "max_particles", s.max_particles, d.max_particles, Value(s.max_particles));
    return o;
}

Value write_motion(const MotionDesc& m) {
    const MotionDesc d;
    Value o = Value::object();
    if (m.lifetime_min != d.lifetime_min || m.lifetime_max != d.lifetime_max) o["lifetime"] = range(m.lifetime_min, m.lifetime_max);
    if (m.speed_min != d.speed_min || m.speed_max != d.speed_max) o["speed"] = range(m.speed_min, m.speed_max);
    put_if(o, "velocity", m.velocity, d.velocity, vec3(m.velocity));
    put_if(o, "inherit_velocity", m.inherit_velocity, d.inherit_velocity, num(m.inherit_velocity));
    put_if(o, "gravity", m.gravity, d.gravity, num(m.gravity));
    put_if(o, "acceleration", m.acceleration, d.acceleration, vec3(m.acceleration));
    put_if(o, "drag", m.drag, d.drag, num(m.drag));
    put_if(o, "wind", m.wind, d.wind, num(m.wind));
    put_if(o, "turbulence", m.turbulence, d.turbulence, num(m.turbulence));
    put_if(o, "turbulence_frequency", m.turbulence_frequency, d.turbulence_frequency, num(m.turbulence_frequency));
    put_if(o, "turbulence_speed", m.turbulence_speed, d.turbulence_speed, num(m.turbulence_speed));
    return o;
}

Value write_appearance(const AppearanceDesc& a) {
    const AppearanceDesc d;
    Value o = Value::object();
    if (a.size_min != d.size_min || a.size_max != d.size_max) o["size"] = range(a.size_min, a.size_max);
    if (a.rotation_min != d.rotation_min || a.rotation_max != d.rotation_max) o["rotation"] = range(a.rotation_min, a.rotation_max);
    if (a.spin_min != d.spin_min || a.spin_max != d.spin_max) o["spin"] = range(a.spin_min, a.spin_max);
    // A curve without keys cannot be written; it reads back as the field's default.
    if (a.color.count > 0 && !same_gradient(a.color, d.color)) o["color"] = gradient(a.color);
    if (a.opacity.count > 0 && !same_curve(a.opacity, d.opacity)) o["opacity"] = curve(a.opacity);
    if (a.size.count > 0 && !same_curve(a.size, d.size)) o["size_over_life"] = curve(a.size);
    if (a.rotation.count > 0 && !same_curve(a.rotation, d.rotation)) o["rotation_over_life"] = curve(a.rotation);
    if (a.emissive.count > 0 && !same_curve(a.emissive, d.emissive)) o["emissive"] = curve(a.emissive);
    put_if(o, "emissive_intensity", a.emissive_intensity, d.emissive_intensity, num(a.emissive_intensity));
    put_if(o, "emission", a.emission, d.emission, num(a.emission));
    put_if(o, "color_variation", a.color_variation, d.color_variation, num(a.color_variation));
    return o;
}

Value write_render(const RenderDesc& r) {
    const RenderDesc d;
    Value o = Value::object();
    put_if(o, "mode", r.mode, d.mode, enum_name(r.mode, kModes));
    put_if(o, "blend", r.blend, d.blend, enum_name(r.blend, kBlends));
    if (r.custom_texture && !r.custom_texture->path.empty()) {
        o["texture"] = r.custom_texture->path;
    } else if (r.texture != d.texture) {
        o["texture"] = enum_name(r.texture, kTextures);
    }
    const FlipbookDesc& f = r.flipbook;
    const FlipbookDesc df;
    Value fb = Value::object();
    if (f.columns != df.columns || f.rows != df.rows || f.frame_count != df.frame_count) {
        // With a grid, "frames" is always written: without it the whole grid plays.
        fb["columns"] = f.columns;
        fb["rows"] = f.rows;
        fb["frames"] = f.frame_count;
    }
    put_if(fb, "frame_rate", f.frame_rate, df.frame_rate, num(f.frame_rate));
    put_if(fb, "random_start", f.random_start, df.random_start, Value(f.random_start));
    put_if(fb, "blend_frames", f.blend_frames, df.blend_frames, Value(f.blend_frames));
    if (!fb.empty()) o["flipbook"] = std::move(fb);
    put_if(o, "stretch", r.stretch, d.stretch, num(r.stretch));
    put_if(o, "soft_fade", r.soft_fade, d.soft_fade, num(r.soft_fade));
    put_if(o, "camera_fade", r.camera_fade, d.camera_fade, num(r.camera_fade));
    put_if(o, "lighting", r.lighting, d.lighting, enum_name(r.lighting, kLightings));
    put_if(o, "lit_wrap", r.lit_wrap, d.lit_wrap, num(r.lit_wrap));
    put_if(o, "lit_translucency", r.lit_translucency, d.lit_translucency, num(r.lit_translucency));
    put_if(o, "distortion", r.distortion, d.distortion, num(r.distortion));
    put_if(o, "sort", r.sort, d.sort, Value(r.sort));
    put_if(o, "draw_order", r.draw_order, d.draw_order, Value(r.draw_order));
    return o;
}

Value write_ribbon(const RibbonDesc& r) {
    const RibbonDesc d;
    Value o = Value::object();
    put_if(o, "points_per_second", r.points_per_second, d.points_per_second, num(r.points_per_second));
    put_if(o, "width", r.width, d.width, num(r.width));
    put_if(o, "lifetime", r.lifetime, d.lifetime, num(r.lifetime));
    put_if(o, "min_distance", r.min_distance, d.min_distance, num(r.min_distance));
    return o;
}

Value write_collision(const CollisionDesc& c, const EffectDesc& effect) {
    const CollisionDesc d;
    Value o = Value::object();
    put_if(o, "mode", c.mode, d.mode, enum_name(c.mode, kCollisions));
    put_if(o, "bounce", c.bounce, d.bounce, num(c.bounce));
    put_if(o, "friction", c.friction, d.friction, num(c.friction));
    put_if(o, "kill", c.kill, d.kill, Value(c.kill));
    if (c.splash_emitter >= 0) {
        // By name when it names one emitter, else by index.
        const auto i = static_cast<std::size_t>(c.splash_emitter);
        std::size_t same = 0;
        for (const EmitterDesc& e : effect.emitters) same += i < effect.emitters.size() && e.name == effect.emitters[i].name ? 1 : 0;
        if (i < effect.emitters.size() && same == 1 && !effect.emitters[i].name.empty()) {
            o["splash_emitter"] = effect.emitters[i].name;
        } else {
            o["splash_emitter"] = c.splash_emitter;
        }
    }
    put_if(o, "splash_count", c.splash_count, d.splash_count, Value(c.splash_count));
    put_if(o, "shapes", c.shapes, d.shapes, Value(c.shapes));
    return o;
}

// Reading the object turns the volume on unless "enabled": false, so "enabled" is written when off.
Value write_camera_volume(const CameraVolumeDesc& c) {
    const CameraVolumeDesc d;
    Value o = Value::object();
    if (!c.enabled) o["enabled"] = false;
    put_if(o, "half_extents", c.half_extents, d.half_extents, vec3(c.half_extents));
    put_if(o, "height_offset", c.height_offset, d.height_offset, num(c.height_offset));
    return o;
}

Value write_light(const LightDesc& l) {
    const LightDesc d;
    Value o = Value::object();
    if (!l.enabled) o["enabled"] = false;
    put_if(o, "color", l.color, d.color, vec3(l.color));
    put_if(o, "intensity", l.intensity, d.intensity, num(l.intensity));
    put_if(o, "radius", l.radius, d.radius, num(l.radius));
    put_if(o, "flicker", l.flicker, d.flicker, num(l.flicker));
    put_if(o, "flicker_speed", l.flicker_speed, d.flicker_speed, num(l.flicker_speed));
    put_if(o, "offset", l.offset, d.offset, vec3(l.offset));
    return o;
}

Value write_emitter(const EmitterDesc& e, const EffectDesc& effect) {
    const EmitterDesc d;
    Value o = Value::object();
    o["name"] = e.name;
    if (e.local_space) o["local_space"] = true;
    auto section = [&](const char* key, Value v) {
        if (!v.empty()) o[key] = std::move(v);
    };
    section("shape", write_shape(e.shape));
    section("spawn", write_spawn(e.spawn));
    section("motion", write_motion(e.motion));
    section("appearance", write_appearance(e.appearance));
    section("render", write_render(e.render));
    section("ribbon", write_ribbon(e.ribbon));
    section("collision", write_collision(e.collision, effect));
    const CameraVolumeDesc& cv = e.camera_volume;
    if (cv.enabled || cv.half_extents != d.camera_volume.half_extents || cv.height_offset != d.camera_volume.height_offset) {
        o["camera_volume"] = write_camera_volume(cv);
    }
    return o;
}

// One line: { "a": 1, "b": [0, 1, 0] }.
std::string inline_text(const Value& v) {
    if (v.is_object()) {
        if (v.empty()) return "{}";
        std::string s = "{ ";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) s += ", ";
            first = false;
            s += Value(it.key()).dump() + ": " + inline_text(it.value());
        }
        return s + " }";
    }
    if (v.is_array()) {
        std::string s = "[";
        for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + inline_text(v[i]);
        return s + "]";
    }
    return v.dump();
}

constexpr std::size_t kLineWidth = 100;

// Objects and lists on one line when they fit; `expand` forces the root, the emitter list and
// each emitter onto several lines.
void pretty(const Value& v, std::size_t indent, std::size_t used, bool expand, std::string& out, int depth) {
    if (!v.is_object() && !v.is_array()) {
        out += v.dump();
        return;
    }
    const std::string one = inline_text(v);
    if (!expand && used + one.size() <= kLineWidth) {
        out += one;
        return;
    }
    const std::string pad(indent + 2, ' ');
    if (v.is_object()) {
        out += "{\n";
        std::size_t i = 0;
        for (auto it = v.begin(); it != v.end(); ++it, ++i) {
            const std::string key = Value(it.key()).dump() + ": ";
            out += pad + key;
            const bool child_expand = depth == 0 && it.key() == "emitters";
            pretty(it.value(), indent + 2, indent + 2 + key.size(), child_expand, out, depth + 1);
            out += i + 1 < v.size() ? ",\n" : "\n";
        }
        out += std::string(indent, ' ') + "}";
    } else {
        out += "[\n";
        for (std::size_t i = 0; i < v.size(); ++i) {
            out += pad;
            // The emitters (depth 1 = the "emitters" list) each on several lines.
            pretty(v[i], indent + 2, indent + 2, depth == 1 && expand, out, depth + 1);
            out += i + 1 < v.size() ? ",\n" : "\n";
        }
        out += std::string(indent, ' ') + "]";
    }
}

}  // namespace

std::string write_effect(const EffectDesc& desc) {
    Value root = Value::object();
    if (!desc.name.empty()) root["name"] = desc.name;
    const LightDesc dl;
    const LightDesc& l = desc.light;
    if (l.enabled || l.color != dl.color || l.intensity != dl.intensity || l.radius != dl.radius ||
        l.flicker != dl.flicker || l.flicker_speed != dl.flicker_speed || l.offset != dl.offset) {
        root["light"] = write_light(l);
    }
    Value emitters = Value::array();
    for (const EmitterDesc& e : desc.emitters) emitters.push_back(write_emitter(e, desc));
    root["emitters"] = std::move(emitters);
    std::string out;
    pretty(root, 0, 0, true, out, 0);
    out += '\n';
    return out;
}

EffectDesc with_loop_override(const EffectDesc& desc, bool loop) {
    EffectDesc out = desc;
    for (EmitterDesc& e : out.emitters) {
        e.spawn.loop = loop;
        if (!loop) {
            for (BurstDesc& b : e.spawn.bursts) {
                if (b.cycles == 0) b.cycles = 1;
            }
        }
    }
    return out;
}

}  // namespace engine::fx
