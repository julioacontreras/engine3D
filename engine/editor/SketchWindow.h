#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "editor/ImageBackend.h"
#include "editor/Sketch.h"
#include "editor/UiImages.h"

// The Sketch window (docs/sketch.md), opened by "Draw..." on a row of the Elements tab: a modal
// over the editor with a freehand canvas, the prompt, the generation settings and the results.
// It edits a SketchDocument and runs generations (GenerationJob: curl on a thread, so the frame
// loop never waits). Generated images are written to a work folder; the ones marked "Keep" are
// copied into the game by the Elements tab when the user presses "Save".
namespace engine::editor {

class SketchWindow {
public:
    enum class Result { None, Saved, Cancelled };

    // A generated image of this session.
    struct Generated {
        std::filesystem::path file;  // in the work folder
        std::uint64_t texture = 0;
        std::uint32_t width = 0, height = 0;
        std::string prompt;  // as sent
        SketchSettings settings;
        std::string backend;
        std::string created;
        bool kept = false;
    };

    SketchWindow() = default;
    ~SketchWindow();
    SketchWindow(const SketchWindow&) = delete;
    SketchWindow& operator=(const SketchWindow&) = delete;

    // `images`: to show results (none: results are only listed). `work_dir`: where requests and
    // results go (<game>/.editor/sketch). `backends`: the image generators offered, the default
    // first (none: no generation). The choice is kept across sessions of the window.
    void set_services(UiImages images, std::filesystem::path work_dir, std::vector<std::shared_ptr<ImageBackend>> backends);

    // Starts a session: forgets the previous one's results (and deletes their work files).
    void open(SketchDocument document, std::string title);
    // Opens again on the same document and results, with an error under the buttons (a failed save).
    void reopen_with_error(std::string error);
    bool is_open() const { return open_ || opening_; }
    // Presses "Generate", with "Compare" on (development: ENGINE_EDITOR_SKETCH_GENERATE).
    void start_generation() {
        generate();
        compare_ = true;
    }
    // Once per frame, inside the ImGui frame (outside any other window). Saved: document() and
    // generated() (the kept ones) hold what to save.
    Result draw();
    const SketchDocument& document() const { return doc_; }
    const std::vector<Generated>& generated() const { return generated_; }

private:
    void draw_toolbar();
    void draw_canvas(float x, float y, float w, float h);
    void draw_result_image(float x, float y, float w, float h, const Generated& g);
    void draw_sidebar(float x, float y, float w, float h);
    void draw_results(float w, float h);
    void generate();
    void poll_job();
    void forget_results();
    // "Export": the save dialog for `source` (a PNG); the chosen file is written on a later frame.
    void start_export(std::filesystem::path source, const std::string& suggested_name);
    void poll_export();
    void close();
    // The finished strokes as one image, made again when the document changes: drawing every
    // stroke as shapes each frame runs out of UI vertices after a few strokes.
    void update_canvas_texture();
    void release_canvas_texture();
    // Adds a finished stroke to the document and, when the canvas image is up to date, paints
    // just that stroke into it (painting every stroke again takes too long on a full sketch).
    void commit_stroke(AnnotationShape stroke);
    // Cmd/Ctrl+V or "Paste image": the clipboard's image (or a copied image file) goes under the
    // strokes. False, with error_ set, when there is none or it cannot be read.
    bool paste_image();

    UiImages images_;
    std::filesystem::path work_dir_;
    std::vector<std::shared_ptr<ImageBackend>> backends_;
    std::shared_ptr<ImageBackend> backend_;  // the chosen one
    std::string job_backend_;                // the name of the one running the job

    bool opening_ = false;
    bool open_ = false;
    SketchDocument doc_;
    std::string title_;
    std::string error_;
    bool drawing_ = false;
    AnnotationShape current_;
    ImageRgba8 canvas_image_;  // the document rendered, white with the strokes
    std::uint64_t canvas_texture_ = 0;
    std::uint64_t canvas_revision_ = 0;
    bool canvas_stale_ = true;
    int color_ = 0;
    float brush_ = 6.0f;  // canvas pixels
    Result pending_ = Result::None;

    GenerationJob job_;
    double job_started_ = 0.0;
    std::vector<Generated> generated_;
    std::size_t shown_ = 0;
    bool compare_ = false;
    int request_counter_ = 0;

    // The save dialog answers on another thread: its path is handed over here.
    struct ExportState {
        std::mutex mutex;
        bool answered = false;
        std::string chosen;  // empty = cancelled
    };
    std::shared_ptr<ExportState> export_;
    std::filesystem::path export_source_;
    std::filesystem::path export_dir_;  // the last folder exported to (the dialog starts there)
    std::string notice_;                // "Exported to ..." under the buttons
};

}  // namespace engine::editor
