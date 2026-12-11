#include <catch2/catch_test_macros.hpp>

#include "editor/ImageAnnotation.h"

using namespace engine;
using namespace engine::editor;

namespace {

ImageRgba8 white(std::uint32_t w, std::uint32_t h) {
    ImageRgba8 img;
    img.width = w;
    img.height = h;
    img.mips.emplace_back(static_cast<std::size_t>(w) * h * 4, std::uint8_t{255});
    return img;
}

const std::uint8_t* px(const ImageRgba8& img, int x, int y) { return &img.mips[0][(static_cast<std::size_t>(y) * img.width + x) * 4]; }

constexpr std::uint32_t kRed = 0xFF0000FFu;  // IM_COL32(255, 0, 0, 255)

}  // namespace

TEST_CASE("Annotation segments: arrow has a shaft and two barbs, box four sides", "[editor][annotation]") {
    AnnotationShape arrow;
    arrow.kind = AnnotationShape::Kind::Arrow;
    arrow.points = {{0, 0}, {100, 0}};
    const auto a = annotation_segments(arrow);
    REQUIRE(a.size() == 3);
    // Barbs start at the head and point back toward the tail, one on each side.
    CHECK(a[1].a.x == 100.0f);
    CHECK(a[1].b.x < 100.0f);
    CHECK(a[2].b.x < 100.0f);
    CHECK(a[1].b.y * a[2].b.y < 0.0f);

    AnnotationShape box;
    box.kind = AnnotationShape::Kind::Box;
    box.points = {{10, 10}, {30, 20}};
    CHECK(annotation_segments(box).size() == 4);

    AnnotationShape dot;
    dot.points = {{5, 5}};
    CHECK(annotation_segments(dot).size() == 1);
}

TEST_CASE("Burning annotations paints the stroke and leaves the rest", "[editor][annotation]") {
    ImageRgba8 img = white(64, 32);
    AnnotationShape line;
    line.color = kRed;
    line.width = 4.0f;
    line.points = {{8, 16}, {56, 16}};
    burn_annotations(img, {line});

    const std::uint8_t* on = px(img, 32, 16);
    CHECK(on[0] == 255);
    CHECK(on[1] == 0);
    CHECK(on[2] == 0);
    const std::uint8_t* off = px(img, 32, 4);
    CHECK(off[0] == 255);
    CHECK(off[1] == 255);
    CHECK(off[2] == 255);
    // The round cap reaches past the end point by about the radius, not much further.
    CHECK(px(img, 57, 16)[1] < 128);
    CHECK(px(img, 62, 16)[1] == 255);
}

TEST_CASE("Burning a shape partly outside the image clips it", "[editor][annotation]") {
    ImageRgba8 img = white(16, 16);
    AnnotationShape box;
    box.kind = AnnotationShape::Kind::Box;
    box.color = kRed;
    box.width = 2.0f;
    box.points = {{-20, -20}, {8, 8}};
    burn_annotations(img, {box});
    CHECK(px(img, 8, 4)[1] == 0);    // the right side, inside the image
    CHECK(px(img, 2, 2)[1] == 255);  // inside the box
}
