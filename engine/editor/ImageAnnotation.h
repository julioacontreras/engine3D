#pragma once

#include <cstdint>
#include <vector>

#include "assets/Image.h"

// Drawings on an image attached to the chat (pen strokes, arrows, boxes) to point Claude Code
// at what to change. The shapes are kept in image pixels: the chat's drawing window shows them
// over the image at any zoom, and burn_annotations() paints them into the pixels when the
// drawing is saved. No ImGui here: it is tested headless.
namespace engine::editor {

struct AnnotationPoint {
    float x = 0.0f, y = 0.0f;  // image pixels, (0, 0) = top-left corner
};

struct AnnotationShape {
    enum class Kind : std::uint8_t { Pen, Arrow, Box };
    Kind kind = Kind::Pen;
    std::uint32_t color = 0xFF2626DCu;  // RGBA packed as ImGui's IM_COL32: 0xAABBGGRR
    float width = 4.0f;                 // line width, image pixels
    // Pen: the stroke's points. Arrow: tail and head. Box: two opposite corners.
    std::vector<AnnotationPoint> points;
};

struct AnnotationSegment {
    AnnotationPoint a, b;
};

// The straight segments a shape is drawn with (the screen and the pixels use the same ones).
// A single-point pen stroke gives one zero-length segment (a dot).
std::vector<AnnotationSegment> annotation_segments(const AnnotationShape& shape);

// Paints the shapes, in order, into mip 0 of `image` (round-capped lines, antialiased edges).
void burn_annotations(ImageRgba8& image, const std::vector<AnnotationShape>& shapes);

}  // namespace engine::editor
