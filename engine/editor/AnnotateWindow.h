#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "editor/ImageAnnotation.h"

// The chat's drawing window: a modal over the editor showing an attached image, where the user
// draws pen strokes, arrows and boxes on it to show Claude Code what they mean. It edits a copy
// of the shapes; the chat burns them into a new image file when the user presses "Done".
namespace engine::editor {

class AnnotateWindow {
public:
    enum class Result { None, Done, Cancelled };

    // `texture`: the image as an ImTextureID (DebugOverlay::create_image), `width` x `height` pixels.
    void open(std::uint64_t texture, std::uint32_t width, std::uint32_t height, std::vector<AnnotationShape> shapes,
              std::string title);
    bool is_open() const { return open_ || opening_; }
    // Once per frame, inside the ImGui frame. Done: shapes() holds the drawing to save.
    Result draw();
    const std::vector<AnnotationShape>& shapes() const { return shapes_; }

private:
    void draw_toolbar(float width);
    void draw_canvas(float x, float y, float w, float h);

    bool opening_ = false;
    bool open_ = false;
    std::uint64_t texture_ = 0;
    std::uint32_t width_ = 0, height_ = 0;
    std::string title_;
    std::vector<AnnotationShape> shapes_;
    std::vector<AnnotationShape> redo_;
    bool drawing_ = false;
    AnnotationShape current_;
    AnnotationShape::Kind tool_ = AnnotationShape::Kind::Pen;
    int color_ = 0;
    int size_ = 1;
    Result pending_ = Result::None;
};

}  // namespace engine::editor
