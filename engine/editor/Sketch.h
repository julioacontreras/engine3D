#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "assets/Image.h"
#include "editor/ImageAnnotation.h"
#include "editor/ReferenceStore.h"

// The Sketch window's document (docs/sketch.md): freehand strokes on a white canvas, a prompt and
// the generation settings. A sketch is saved into the game's reference folder as a PNG (attached
// to a Reference row) plus a .sketch.json next to it, so it can be opened and edited again.
// No ImGui here: it is tested headless.
namespace engine::editor {

enum class SketchAspect : std::uint8_t { Square, Landscape, Portrait, Wide };  // 1:1, 4:3, 3:4, 16:9
inline constexpr SketchAspect kSketchAspects[] = {SketchAspect::Square, SketchAspect::Landscape, SketchAspect::Portrait,
                                                  SketchAspect::Wide};
const char* sketch_aspect_key(SketchAspect aspect);  // "1:1", "4:3", "3:4", "16:9"
SketchAspect sketch_aspect_from_key(const std::string& key);  // unknown = Square

enum class SketchStyle : std::uint8_t { None, Realistic, Stylized3D, LowPoly, PixelArt, Cartoon, ConceptArt };
inline constexpr SketchStyle kSketchStyles[] = {SketchStyle::None,     SketchStyle::Realistic, SketchStyle::Stylized3D,
                                                SketchStyle::LowPoly,  SketchStyle::PixelArt,  SketchStyle::Cartoon,
                                                SketchStyle::ConceptArt};
const char* sketch_style_key(SketchStyle style);    // "none", "realistic", "stylized3d", ...
const char* sketch_style_label(SketchStyle style);  // "None", "Realistic", "Stylized 3D", ...
SketchStyle sketch_style_from_key(const std::string& key);  // unknown = None

inline constexpr int kSketchResolutions[] = {512, 768, 1024, 1536};  // output long side, pixels

struct SketchSettings {
    int influence = 70;  // how much the sketch drives the result, percent
    SketchAspect aspect = SketchAspect::Square;
    int resolution = 1024;
    SketchStyle style = SketchStyle::None;
};

// The canvas is drawn at this long side; the output resolution is a generation setting.
inline constexpr std::uint32_t kSketchCanvasLongSide = 1024;
// Width and height for an aspect ratio at a long side.
void sketch_size(SketchAspect aspect, std::uint32_t long_side, std::uint32_t& width, std::uint32_t& height);

// The prompt sent to the AI: the user's prompt with the style appended (trimmed).
std::string sketch_prompt(const std::string& prompt, SketchStyle style);

// A generated image kept with the sketch (Phase 2): the file (game-relative) and what made it.
struct SketchResult {
    std::string file;
    std::string prompt;  // as sent (with the style)
    SketchSettings settings;
    std::string backend;
    std::string created;  // ISO 8601, UTC
};

std::string sketch_utc_now();

class SketchDocument {
public:
    SketchDocument();

    std::uint32_t width() const { return width_; }
    std::uint32_t height() const { return height_; }
    const std::vector<AnnotationShape>& strokes() const { return strokes_; }
    // Nothing drawn and no pasted image.
    bool empty() const { return strokes_.empty() && !background_; }
    // Changes whenever the strokes or the canvas size change (to know when a cached picture of
    // the canvas is stale).
    std::uint64_t revision() const { return revision_; }

    // Adds a finished stroke (canvas pixels); clears the redo history.
    void add_stroke(AnnotationShape stroke);
    void clear();  // strokes and pasted image; undoable

    // A pasted image under the strokes, fitted inside the canvas (not stretched), centred.
    // Replaces the previous one; undoable. Images larger than 2048 pixels are scaled down.
    void set_background(ImageRgba8 image);
    void remove_background();  // undoable
    const ImageRgba8* background() const { return background_.get(); }
    bool can_undo() const { return !undo_.empty(); }
    bool can_redo() const { return !redo_.empty(); }
    void undo();
    void redo();

    // Resizes the canvas to the aspect ratio, keeping the drawing centred (not stretched).
    void set_aspect(SketchAspect aspect);
    SketchAspect aspect() const { return settings.aspect; }

    // The canvas as an image: white, the pasted image, then the strokes painted in.
    ImageRgba8 render() const;
    // The same scaled so that its longer side is `long_side` (the generation's input).
    ImageRgba8 render(std::uint32_t long_side) const;

    // Writes <png> and <png>.sketch.json (see sketch_sidecar), and the pasted image as
    // <stem>.background.png beside them. Empty on success, else why not.
    std::string save(const std::filesystem::path& png) const;
    // Reads a .sketch.json written by save(). False if it is missing or broken.
    bool load(const std::filesystem::path& sidecar);

    std::string prompt;
    SketchSettings settings;
    std::string created;  // ISO 8601, UTC; set on the first save
    std::vector<SketchResult> results;  // generated images kept with the sketch, oldest first

private:
    // What undo and redo restore. The image is shared between the states that have it.
    struct State {
        std::vector<AnnotationShape> strokes;
        std::shared_ptr<const ImageRgba8> background;
    };
    void remember();  // pushes the current state onto the undo history
    State take_state();
    void restore(State state);

    std::uint32_t width_ = 0, height_ = 0;
    std::vector<AnnotationShape> strokes_;
    std::shared_ptr<const ImageRgba8> background_;
    std::vector<State> undo_, redo_;
    std::uint64_t revision_ = 0;
};

// The file a sketch's pasted image is kept in: <stem>.background.png next to the sketch PNG.
std::filesystem::path sketch_background_file(const std::filesystem::path& png);

// Copies a PNG (a sketch or a result) to `target` as PNG or, for a .jpg/.jpeg target, as JPEG
// (quality 92, on white where it was transparent). A target without an extension gets ".png".
// `written` gets the final path. Empty on success, else why not.
std::string export_sketch_image(const std::filesystem::path& source_png, std::filesystem::path target,
                                std::filesystem::path* written = nullptr);

// The file next to a sketch PNG with its strokes and settings: "a/b-sketch.png" -> "a/b-sketch.sketch.json".
std::filesystem::path sketch_sidecar(const std::filesystem::path& png);
// The row's sketch: the first of its images (game-relative) with a .sketch.json next to it; empty if none.
std::string find_row_sketch(const ReferenceRow& row, const std::filesystem::path& game_folder);
// Where a new sketch of the row goes: assets/references/<slug>-sketch.png, numbered if taken.
std::string new_sketch_path(const ReferenceRow& row, std::size_t index, const std::filesystem::path& game_folder);

}  // namespace engine::editor
