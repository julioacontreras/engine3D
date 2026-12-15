#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <iterator>
#include <span>
#include <vector>

#include "TempGameFolder.h"
#include "editor/ReferenceStore.h"
#include "editor/Sketch.h"

using namespace engine;
using namespace engine::editor;

namespace {

AnnotationShape stroke(float x0, float y0, float x1, float y1, float width = 10.0f) {
    AnnotationShape s;
    s.color = 0xFF000000u;  // opaque black (IM_COL32 packing)
    s.width = width;
    s.points = {{x0, y0}, {x1, y1}};
    return s;
}

const std::uint8_t* px(const ImageRgba8& img, std::uint32_t x, std::uint32_t y) {
    return &img.mips[0][(static_cast<std::size_t>(y) * img.width + x) * 4];
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

}  // namespace

TEST_CASE("Sketch: canvas sizes follow the aspect ratio", "[editor][sketch]") {
    std::uint32_t w = 0, h = 0;
    sketch_size(SketchAspect::Square, 1024, w, h);
    CHECK((w == 1024 && h == 1024));
    sketch_size(SketchAspect::Landscape, 1024, w, h);
    CHECK((w == 1024 && h == 768));
    sketch_size(SketchAspect::Portrait, 1024, w, h);
    CHECK((w == 768 && h == 1024));
    sketch_size(SketchAspect::Wide, 1024, w, h);
    CHECK((w == 1024 && h == 576));
    for (SketchAspect a : kSketchAspects) CHECK(sketch_aspect_from_key(sketch_aspect_key(a)) == a);
    for (SketchStyle s : kSketchStyles) CHECK(sketch_style_from_key(sketch_style_key(s)) == s);
    CHECK(sketch_aspect_from_key("bogus") == SketchAspect::Square);
    CHECK(sketch_style_from_key("bogus") == SketchStyle::None);
}

TEST_CASE("Sketch: the style is appended to the prompt", "[editor][sketch]") {
    CHECK(sketch_prompt("  a chest \n", SketchStyle::None) == "a chest");
    CHECK(sketch_prompt("a chest", SketchStyle::PixelArt) == "a chest. pixel art style");
    CHECK(sketch_prompt("", SketchStyle::PixelArt) == "pixel art style");
}

TEST_CASE("Sketch: undo, redo and clear", "[editor][sketch]") {
    SketchDocument doc;
    CHECK(doc.empty());
    CHECK_FALSE(doc.can_undo());
    doc.add_stroke(stroke(10, 10, 100, 100));
    doc.add_stroke(stroke(20, 20, 200, 200));
    REQUIRE(doc.strokes().size() == 2);
    doc.undo();
    CHECK(doc.strokes().size() == 1);
    CHECK(doc.can_redo());
    doc.redo();
    CHECK(doc.strokes().size() == 2);
    doc.clear();
    CHECK(doc.empty());
    doc.undo();  // clear is undoable
    CHECK(doc.strokes().size() == 2);
    doc.undo();
    doc.add_stroke(stroke(0, 0, 5, 5));  // a new stroke drops the redo history
    CHECK_FALSE(doc.can_redo());
    CHECK(doc.strokes().size() == 2);
}

TEST_CASE("Sketch: the revision changes with every edit of the drawing", "[editor][sketch]") {
    SketchDocument doc;
    std::uint64_t r = doc.revision();
    auto changed = [&] {
        const bool c = doc.revision() != r;
        r = doc.revision();
        return c;
    };
    doc.add_stroke(stroke(10, 10, 100, 100));
    CHECK(changed());
    doc.add_stroke(AnnotationShape{});  // no points: ignored
    CHECK_FALSE(changed());
    doc.undo();
    CHECK(changed());
    doc.redo();
    CHECK(changed());
    doc.clear();
    CHECK(changed());
    doc.set_aspect(SketchAspect::Wide);
    CHECK(changed());
    doc.set_aspect(SketchAspect::Wide);  // same size: nothing changes
    CHECK_FALSE(changed());
}

TEST_CASE("Sketch: changing the aspect keeps the drawing centred", "[editor][sketch]") {
    SketchDocument doc;
    doc.add_stroke(stroke(512, 512, 512, 512));
    doc.set_aspect(SketchAspect::Wide);  // 1024x1024 -> 1024x576
    CHECK(doc.width() == 1024);
    CHECK(doc.height() == 576);
    CHECK(doc.strokes()[0].points[0].x == 512.0f);
    CHECK(doc.strokes()[0].points[0].y == 288.0f);
    doc.undo();  // the history moved with it
    doc.redo();
    CHECK(doc.strokes()[0].points[0].y == 288.0f);
}

TEST_CASE("Sketch: render is white with the strokes painted", "[editor][sketch]") {
    SketchDocument doc;
    doc.add_stroke(stroke(100, 500, 900, 500, 20.0f));
    const ImageRgba8 img = doc.render();
    REQUIRE(img.width == 1024);
    REQUIRE(img.mips.size() == 1);
    CHECK(px(img, 10, 10)[0] == 255);
    CHECK(px(img, 500, 500)[0] < 20);
    CHECK(px(img, 500, 500)[3] == 255);
}

TEST_CASE("Sketch: save writes the PNG and the sidecar; load reads it back", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    SketchDocument doc;
    doc.prompt = "Fantasy treasure chest";
    doc.settings.influence = 40;
    doc.settings.resolution = 768;
    doc.settings.style = SketchStyle::LowPoly;
    doc.set_aspect(SketchAspect::Portrait);
    doc.add_stroke(stroke(100, 100, 300, 400, 8.0f));
    const auto png = folder.path() / "assets/references/chest-sketch.png";
    REQUIRE(doc.save(png).empty());
    CHECK(std::filesystem::is_regular_file(png));
    const auto sidecar = sketch_sidecar(png);
    CHECK(sidecar.filename() == "chest-sketch.sketch.json");
    REQUIRE(std::filesystem::is_regular_file(sidecar));

    ImageRgba8 decoded;
    std::string error;
    const std::vector<std::uint8_t> bytes = read_file(png);
    REQUIRE(decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), decoded, error));
    CHECK(decoded.width == 768);
    CHECK(decoded.height == 1024);

    SketchDocument back;
    REQUIRE(back.load(sidecar));
    CHECK(back.prompt == "Fantasy treasure chest");
    CHECK(back.settings.influence == 40);
    CHECK(back.settings.resolution == 768);
    CHECK(back.settings.style == SketchStyle::LowPoly);
    CHECK(back.aspect() == SketchAspect::Portrait);
    CHECK(back.width() == 768);
    REQUIRE(back.strokes().size() == 1);
    CHECK(back.strokes()[0].width == 8.0f);
    CHECK(back.strokes()[0].points[1].x == 300.0f);
    CHECK_FALSE(back.created.empty());
    CHECK_FALSE(back.can_undo());

    SketchDocument broken;
    folder.write("broken.sketch.json", "{not json");
    CHECK_FALSE(broken.load(folder.path() / "broken.sketch.json"));
    CHECK_FALSE(broken.load(folder.path() / "missing.sketch.json"));
}

TEST_CASE("Sketch: a row's sketch is found by its sidecar; removing it deletes both files", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    ReferenceStore store;
    store.load(folder.path());
    store.add_row();
    store.rows()[0].name = "Treasure Chest";
    CHECK(find_row_sketch(store.rows()[0], folder.path()).empty());

    const std::string rel = new_sketch_path(store.rows()[0], 0, folder.path());
    CHECK(rel == "assets/references/treasure-chest-sketch.png");
    SketchDocument doc;
    doc.add_stroke(stroke(1, 1, 50, 50));
    REQUIRE(doc.save(folder.path() / rel).empty());
    // Taken now: the next new sketch gets a number.
    CHECK(new_sketch_path(store.rows()[0], 0, folder.path()) == "assets/references/treasure-chest-sketch-2.png");

    store.rows()[0].images.push_back(rel);
    CHECK(find_row_sketch(store.rows()[0], folder.path()) == rel);

    store.remove_image(0, 0);
    CHECK_FALSE(std::filesystem::exists(folder.path() / rel));
    CHECK_FALSE(std::filesystem::exists(sketch_sidecar(folder.path() / rel)));
}

TEST_CASE("Sketch: render at the output resolution scales the strokes", "[editor][sketch]") {
    SketchDocument doc;
    doc.set_aspect(SketchAspect::Wide);
    doc.add_stroke(stroke(100, 288, 900, 288, 20.0f));
    const ImageRgba8 img = doc.render(512);
    REQUIRE(img.width == 512);
    REQUIRE(img.height == 288);
    CHECK(px(img, 250, 144)[0] < 20);  // the line, at half the coordinates
    CHECK(px(img, 250, 100)[0] == 255);
}

TEST_CASE("Sketch: kept results persist in the sidecar", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    SketchDocument doc;
    doc.add_stroke(stroke(1, 1, 50, 50));
    SketchResult r;
    r.file = "assets/references/chest-sketch-result-1.png";
    r.prompt = "a chest. pixel art style";
    r.settings.influence = 55;
    r.settings.style = SketchStyle::PixelArt;
    r.backend = "Stability AI";
    r.created = "2026-12-14T10:00:00Z";
    doc.results.push_back(r);
    const auto png = folder.path() / "chest-sketch.png";
    REQUIRE(doc.save(png).empty());
    SketchDocument back;
    REQUIRE(back.load(sketch_sidecar(png)));
    REQUIRE(back.results.size() == 1);
    CHECK(back.results[0].file == r.file);
    CHECK(back.results[0].prompt == r.prompt);
    CHECK(back.results[0].settings.influence == 55);
    CHECK(back.results[0].settings.style == SketchStyle::PixelArt);
    CHECK(back.results[0].backend == "Stability AI");
}

TEST_CASE("Sketch: export copies as PNG or converts to JPEG", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    SketchDocument doc;
    doc.add_stroke(stroke(100, 500, 900, 500, 20.0f));
    const auto png = folder.path() / "s.png";
    REQUIRE(doc.save(png).empty());

    std::filesystem::path written;
    REQUIRE(export_sketch_image(png, folder.path() / "out" / "copy", &written).empty());
    CHECK(written == folder.path() / "out" / "copy.png");  // no extension: PNG
    CHECK(read_file(written) == read_file(png));

    REQUIRE(export_sketch_image(png, folder.path() / "out" / "copy.JPG", &written).empty());
    const std::vector<std::uint8_t> jpg = read_file(written);
    REQUIRE(jpg.size() > 3);
    CHECK((jpg[0] == 0xFF && jpg[1] == 0xD8));  // JPEG signature
    ImageRgba8 decoded;
    std::string error;
    REQUIRE(decode_image_rgba8(std::as_bytes(std::span(jpg.data(), jpg.size())), decoded, error));
    CHECK(decoded.width == 1024);
    CHECK(px(decoded, 500, 500)[0] < 60);
    CHECK(px(decoded, 10, 10)[0] > 240);

    CHECK_FALSE(export_sketch_image(png, folder.path() / "x.gif").empty());
    CHECK_FALSE(export_sketch_image(folder.path() / "missing.png", folder.path() / "y.png").empty());
}

namespace {
ImageRgba8 solid(std::uint32_t w, std::uint32_t h, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    ImageRgba8 img;
    img.width = w;
    img.height = h;
    img.mips.emplace_back(static_cast<std::size_t>(w) * h * 4);
    for (std::size_t i = 0; i < img.mips[0].size(); i += 4) {
        img.mips[0][i] = r;
        img.mips[0][i + 1] = g;
        img.mips[0][i + 2] = b;
        img.mips[0][i + 3] = 255;
    }
    return img;
}
}  // namespace

TEST_CASE("Sketch: a pasted image is fitted under the strokes, centred", "[editor][sketch]") {
    SketchDocument doc;
    doc.set_aspect(SketchAspect::Square);
    doc.set_background(solid(200, 100, 255, 0, 0));  // twice as wide as tall: a band across the middle
    CHECK_FALSE(doc.empty());
    doc.add_stroke(stroke(400, 512, 600, 512, 20.0f));
    const ImageRgba8 img = doc.render();
    const std::uint32_t w = img.width, h = img.height;
    CHECK(px(img, w / 2, h / 2)[0] < 40);                // the stroke (black) on top
    CHECK(px(img, w / 4, h / 2)[0] > 240);               // the image: red
    CHECK(px(img, w / 4, h / 2)[1] < 15);
    CHECK(px(img, w / 4, h / 10)[1] > 240);              // above the band: white canvas
    CHECK(px(img, w / 4, h - h / 10)[1] > 240);          // below it too
}

TEST_CASE("Sketch: pasting, removing and clearing the image are undoable", "[editor][sketch]") {
    SketchDocument doc;
    doc.set_background(solid(64, 64, 0, 255, 0));
    REQUIRE(doc.background() != nullptr);
    doc.add_stroke(stroke(10, 10, 50, 50));
    doc.clear();
    CHECK(doc.empty());
    CHECK(doc.background() == nullptr);
    doc.undo();
    CHECK(doc.background() != nullptr);
    CHECK(doc.strokes().size() == 1);
    doc.remove_background();
    CHECK(doc.background() == nullptr);
    doc.undo();
    CHECK(doc.background() != nullptr);
    doc.undo();  // the stroke
    doc.undo();  // the paste
    CHECK(doc.background() == nullptr);
    CHECK(doc.empty());
    doc.redo();
    CHECK(doc.background() != nullptr);
    doc.set_background(solid(5000, 100, 0, 0, 255));  // large: scaled down
    CHECK(doc.background()->width == 2048);
}

TEST_CASE("Sketch: the pasted image is saved beside the sketch and loaded back", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    const auto png = folder.path() / "assets" / "references" / "thing-sketch.png";
    SketchDocument doc;
    doc.set_background(solid(80, 40, 0, 0, 255));
    REQUIRE(doc.save(png).empty());
    const auto bg = sketch_background_file(png);
    CHECK(bg.filename() == "thing-sketch.background.png");
    REQUIRE(std::filesystem::is_regular_file(bg));
    SketchDocument back;
    REQUIRE(back.load(sketch_sidecar(png)));
    REQUIRE(back.background() != nullptr);
    CHECK(back.background()->width == 80);
    CHECK(back.background()->height == 40);
    back.remove_background();
    REQUIRE(back.save(png).empty());
    CHECK_FALSE(std::filesystem::exists(bg));  // removed with the image
}
