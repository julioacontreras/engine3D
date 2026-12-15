#include "editor/Sketch.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <span>
#include <cmath>
#include <ctime>
#include <fstream>

#include <nlohmann/json.hpp>

namespace engine::editor {
namespace fs = std::filesystem;
namespace {

using Json = nlohmann::json;

constexpr std::size_t kMaxHistory = 200;

}  // namespace

std::string sketch_utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

namespace {

std::string trim(const std::string& s) {
    const std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

}  // namespace

const char* sketch_aspect_key(SketchAspect aspect) {
    switch (aspect) {
        case SketchAspect::Square: return "1:1";
        case SketchAspect::Landscape: return "4:3";
        case SketchAspect::Portrait: return "3:4";
        case SketchAspect::Wide: return "16:9";
    }
    return "1:1";
}

SketchAspect sketch_aspect_from_key(const std::string& key) {
    for (SketchAspect a : kSketchAspects) {
        if (key == sketch_aspect_key(a)) return a;
    }
    return SketchAspect::Square;
}

const char* sketch_style_key(SketchStyle style) {
    switch (style) {
        case SketchStyle::None: return "none";
        case SketchStyle::Realistic: return "realistic";
        case SketchStyle::Stylized3D: return "stylized3d";
        case SketchStyle::LowPoly: return "lowpoly";
        case SketchStyle::PixelArt: return "pixelart";
        case SketchStyle::Cartoon: return "cartoon";
        case SketchStyle::ConceptArt: return "conceptart";
    }
    return "none";
}

const char* sketch_style_label(SketchStyle style) {
    switch (style) {
        case SketchStyle::None: return "None";
        case SketchStyle::Realistic: return "Realistic";
        case SketchStyle::Stylized3D: return "Stylized 3D";
        case SketchStyle::LowPoly: return "Low Poly";
        case SketchStyle::PixelArt: return "Pixel Art";
        case SketchStyle::Cartoon: return "Cartoon";
        case SketchStyle::ConceptArt: return "Concept Art";
    }
    return "None";
}

SketchStyle sketch_style_from_key(const std::string& key) {
    for (SketchStyle s : kSketchStyles) {
        if (key == sketch_style_key(s)) return s;
    }
    return SketchStyle::None;
}

void sketch_size(SketchAspect aspect, std::uint32_t long_side, std::uint32_t& width, std::uint32_t& height) {
    auto shorter = [&](std::uint32_t num, std::uint32_t den) {
        return static_cast<std::uint32_t>(std::lround(static_cast<double>(long_side) * num / den));
    };
    switch (aspect) {
        case SketchAspect::Square: width = height = long_side; return;
        case SketchAspect::Landscape: width = long_side; height = shorter(3, 4); return;
        case SketchAspect::Portrait: width = shorter(3, 4); height = long_side; return;
        case SketchAspect::Wide: width = long_side; height = shorter(9, 16); return;
    }
    width = height = long_side;
}

std::string sketch_prompt(const std::string& prompt, SketchStyle style) {
    std::string p = trim(prompt);
    const char* suffix = nullptr;
    switch (style) {
        case SketchStyle::None: break;
        case SketchStyle::Realistic: suffix = "realistic style, photorealistic materials and lighting"; break;
        case SketchStyle::Stylized3D: suffix = "stylized 3D game asset render"; break;
        case SketchStyle::LowPoly: suffix = "low poly 3D style, flat shaded facets"; break;
        case SketchStyle::PixelArt: suffix = "pixel art style"; break;
        case SketchStyle::Cartoon: suffix = "cartoon style, bold outlines, flat colors"; break;
        case SketchStyle::ConceptArt: suffix = "game concept art, painterly"; break;
    }
    if (suffix == nullptr) return p;
    if (p.empty()) return suffix;
    if (p.back() != '.' && p.back() != ',') p += '.';
    return p + " " + suffix;
}

// ---- Document ----------------------------------------------------------------------------------

SketchDocument::SketchDocument() { sketch_size(settings.aspect, kSketchCanvasLongSide, width_, height_); }

void SketchDocument::remember() {
    ++revision_;
    undo_.push_back(strokes_);
    if (undo_.size() > kMaxHistory) undo_.erase(undo_.begin());
    redo_.clear();
}

void SketchDocument::add_stroke(AnnotationShape stroke) {
    if (stroke.points.empty()) return;
    stroke.kind = AnnotationShape::Kind::Pen;
    remember();
    strokes_.push_back(std::move(stroke));
}

void SketchDocument::clear() {
    if (strokes_.empty()) return;
    remember();
    strokes_.clear();
}

void SketchDocument::undo() {
    if (undo_.empty()) return;
    ++revision_;
    redo_.push_back(std::move(strokes_));
    strokes_ = std::move(undo_.back());
    undo_.pop_back();
}

void SketchDocument::redo() {
    if (redo_.empty()) return;
    ++revision_;
    undo_.push_back(std::move(strokes_));
    strokes_ = std::move(redo_.back());
    redo_.pop_back();
}

void SketchDocument::set_aspect(SketchAspect aspect) {
    settings.aspect = aspect;
    std::uint32_t w = 0, h = 0;
    sketch_size(aspect, kSketchCanvasLongSide, w, h);
    if (w == width_ && h == height_) return;
    const float dx = (static_cast<float>(w) - static_cast<float>(width_)) * 0.5f;
    const float dy = (static_cast<float>(h) - static_cast<float>(height_)) * 0.5f;
    auto shift = [&](std::vector<AnnotationShape>& shapes) {
        for (AnnotationShape& s : shapes) {
            for (AnnotationPoint& p : s.points) {
                p.x += dx;
                p.y += dy;
            }
        }
    };
    shift(strokes_);
    for (auto& v : undo_) shift(v);
    for (auto& v : redo_) shift(v);
    width_ = w;
    height_ = h;
    ++revision_;
}

ImageRgba8 SketchDocument::render() const { return render(std::max(width_, height_)); }

ImageRgba8 SketchDocument::render(std::uint32_t long_side) const {
    long_side = std::max(long_side, 16u);
    std::uint32_t w = 0, h = 0;
    sketch_size(settings.aspect, long_side, w, h);
    const float scale = static_cast<float>(long_side) / static_cast<float>(std::max(width_, height_));
    ImageRgba8 image;
    image.width = w;
    image.height = h;
    image.mips.emplace_back(static_cast<std::size_t>(w) * h * 4, std::uint8_t{255});
    if (scale == 1.0f) {
        burn_annotations(image, strokes_);
    } else {
        std::vector<AnnotationShape> scaled = strokes_;
        for (AnnotationShape& s : scaled) {
            s.width *= scale;
            for (AnnotationPoint& p : s.points) {
                p.x *= scale;
                p.y *= scale;
            }
        }
        burn_annotations(image, scaled);
    }
    return image;
}

std::string SketchDocument::save(const fs::path& png) const {
    std::error_code ec;
    fs::create_directories(png.parent_path(), ec);
    const ImageRgba8 image = render();
    std::string error;
    if (!write_png_rgba8(png, image.width, image.height, image.mips[0].data(), std::size_t{image.width} * 4, error)) {
        return error.empty() ? "Could not write the PNG." : error;
    }
    const std::string now = sketch_utc_now();
    Json strokes = Json::array();
    for (const AnnotationShape& s : strokes_) {
        Json pts = Json::array();
        for (const AnnotationPoint& p : s.points) {
            pts.push_back(std::round(p.x * 10.0f) / 10.0f);
            pts.push_back(std::round(p.y * 10.0f) / 10.0f);
        }
        strokes.push_back({{"color", s.color}, {"width", s.width}, {"points", std::move(pts)}});
    }
    Json j = {{"version", 1},
                    {"created", created.empty() ? now : created},
                    {"updated", now},
                    {"prompt", prompt},
                    {"settings",
                     {{"influence", settings.influence},
                      {"aspect", sketch_aspect_key(settings.aspect)},
                      {"resolution", settings.resolution},
                      {"style", sketch_style_key(settings.style)}}},
                    {"width", width_},
                    {"height", height_},
                    {"strokes", std::move(strokes)},
                    {"results", Json::array()}};
    for (const SketchResult& r : results) {
        j["results"].push_back({{"file", r.file},
                                {"prompt", r.prompt},
                                {"influence", r.settings.influence},
                                {"aspect", sketch_aspect_key(r.settings.aspect)},
                                {"resolution", r.settings.resolution},
                                {"style", sketch_style_key(r.settings.style)},
                                {"backend", r.backend},
                                {"created", r.created}});
    }
    const fs::path sidecar = sketch_sidecar(png);
    const fs::path tmp = sidecar.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return "Could not write " + sidecar.filename().string() + ".";
        out << j.dump(2) << '\n';
        if (!out) return "Could not write " + sidecar.filename().string() + ".";
    }
    fs::rename(tmp, sidecar, ec);
    if (ec) return "Could not write " + sidecar.filename().string() + ": " + ec.message();
    return {};
}

bool SketchDocument::load(const fs::path& sidecar) {
    std::ifstream in(sidecar);
    if (!in) return false;
    const Json j = Json::parse(in, nullptr, false);
    if (!j.is_object()) return false;
    SketchDocument d;
    d.prompt = j.value("prompt", std::string{});
    d.created = j.value("created", std::string{});
    if (j.contains("settings") && j["settings"].is_object()) {
        const Json& s = j["settings"];
        d.settings.influence = std::clamp(s.value("influence", 70), 0, 100);
        d.settings.resolution = s.value("resolution", 1024);
        if (std::find(std::begin(kSketchResolutions), std::end(kSketchResolutions), d.settings.resolution) == std::end(kSketchResolutions)) {
            d.settings.resolution = 1024;
        }
        d.settings.style = sketch_style_from_key(s.value("style", std::string{}));
        d.set_aspect(sketch_aspect_from_key(s.value("aspect", std::string{})));
    }
    if (j.contains("strokes") && j["strokes"].is_array()) {
        for (const Json& s : j["strokes"]) {
            if (!s.is_object() || !s.contains("points") || !s["points"].is_array()) continue;
            AnnotationShape shape;
            shape.color = s.value("color", 0xFF000000u);
            shape.width = std::clamp(s.value("width", 6.0f), 0.5f, 200.0f);
            const Json& pts = s["points"];
            for (std::size_t i = 0; i + 1 < pts.size(); i += 2) {
                if (!pts[i].is_number() || !pts[i + 1].is_number()) continue;
                shape.points.push_back({pts[i].get<float>(), pts[i + 1].get<float>()});
            }
            if (!shape.points.empty()) d.strokes_.push_back(std::move(shape));
        }
    }
    if (j.contains("results") && j["results"].is_array()) {
        for (const Json& r : j["results"]) {
            if (!r.is_object() || !r.contains("file") || !r["file"].is_string()) continue;
            SketchResult res;
            res.file = r["file"].get<std::string>();
            res.prompt = r.value("prompt", std::string{});
            res.settings.influence = std::clamp(r.value("influence", 70), 0, 100);
            res.settings.aspect = sketch_aspect_from_key(r.value("aspect", std::string{}));
            res.settings.resolution = r.value("resolution", 1024);
            res.settings.style = sketch_style_from_key(r.value("style", std::string{}));
            res.backend = r.value("backend", std::string{});
            res.created = r.value("created", std::string{});
            d.results.push_back(std::move(res));
        }
    }
    d.revision_ = revision_ + 1;
    *this = std::move(d);
    return true;
}

// ---- Files ---------------------------------------------------------------------------------------

std::string export_sketch_image(const fs::path& source_png, fs::path target, fs::path* written) {
    std::string ext = target.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext.empty()) {
        target += ".png";
        ext = ".png";
    }
    std::error_code ec;
    if (!fs::is_regular_file(source_png, ec)) return "The image to export is gone.";
    if (!target.parent_path().empty()) fs::create_directories(target.parent_path(), ec);
    if (ext == ".jpg" || ext == ".jpeg") {
        std::ifstream f(source_png, std::ios::binary);
        const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
        ImageRgba8 image;
        std::string error;
        if (bytes.empty() || !decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), image, error)) {
            return "Could not read the image to export.";
        }
        // JPEG has no alpha: flatten onto white.
        std::vector<std::uint8_t>& px = image.mips[0];
        for (std::size_t i = 0; i + 3 < px.size(); i += 4) {
            const unsigned a = px[i + 3];
            for (int c = 0; c < 3; ++c) px[i + c] = static_cast<std::uint8_t>((px[i + c] * a + 255u * (255u - a) + 127u) / 255u);
            px[i + 3] = 255;
        }
        if (!write_jpg_rgba8(target, image.width, image.height, px.data(), 92, error)) return "Could not write " + target.string() + ".";
    } else if (ext == ".png") {
        if (fs::equivalent(source_png, target, ec)) {
            if (written != nullptr) *written = target;
            return {};
        }
        fs::copy_file(source_png, target, fs::copy_options::overwrite_existing, ec);
        if (ec) return "Could not write " + target.string() + ": " + ec.message();
    } else {
        return "Export as .png or .jpg.";
    }
    if (written != nullptr) *written = target;
    return {};
}

fs::path sketch_sidecar(const fs::path& png) {
    fs::path p = png;
    p.replace_extension(".sketch.json");
    return p;
}

std::string find_row_sketch(const ReferenceRow& row, const fs::path& game_folder) {
    std::error_code ec;
    for (const std::string& rel : row.images) {
        if (fs::is_regular_file(game_folder / rel, ec) && fs::is_regular_file(sketch_sidecar(game_folder / rel), ec)) return rel;
    }
    return {};
}

std::string new_sketch_path(const ReferenceRow& row, std::size_t index, const fs::path& game_folder) {
    const std::string base = "assets/references/" + reference_slug(row, index) + "-sketch";
    std::error_code ec;
    std::string rel = base + ".png";
    for (int n = 2; fs::exists(game_folder / rel, ec) || fs::exists(sketch_sidecar(game_folder / rel), ec); ++n) {
        rel = base + "-" + std::to_string(n) + ".png";
    }
    return rel;
}

}  // namespace engine::editor
