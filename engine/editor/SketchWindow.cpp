#include "editor/SketchWindow.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iterator>
#include <span>
#include <utility>

#include <imgui.h>

#include "editor/EditorUi.h"
#include "platform/Platform.h"

namespace engine::editor {
namespace {

constexpr const char* kPopup = "Sketch##sketch_window";
constexpr float kToolbarHeight = 44.0f;
constexpr float kSidebarWidth = 340.0f;

constexpr ImU32 kColors[] = {
    IM_COL32(0, 0, 0, 255),       IM_COL32(82, 82, 91, 255),   IM_COL32(161, 161, 170, 255), IM_COL32(239, 68, 68, 255),
    IM_COL32(249, 115, 22, 255),  IM_COL32(250, 204, 21, 255), IM_COL32(34, 197, 94, 255),   IM_COL32(59, 130, 246, 255),
    IM_COL32(168, 85, 247, 255),  IM_COL32(146, 64, 14, 255),  IM_COL32(255, 255, 255, 255),
};
constexpr const char* kColorNames[] = {"Black", "Dark gray", "Gray",   "Red",   "Orange",
                                       "Yellow", "Green",    "Blue",   "Purple", "Brown",
                                       "White (erases on the white canvas)"};

void separator() {
    ImGui::SameLine(0.0f, 10.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x, p.y + 6.0f), ImVec2(p.x, p.y + 24.0f), ui::theme().border, 1.0f);
    ImGui::Dummy(ImVec2(1.0f, 30.0f));
    ImGui::SameLine(0.0f, 10.0f);
}

// A dark rounded button with a white label; returns true when clicked.
bool primary_button(const char* id, const char* label, float width, bool enabled) {
    const ui::Theme& t = ui::theme();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(width, 30.0f));
    ImGui::EndDisabled();
    const bool hov = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImU32 bg = !enabled ? t.send_idle : (hov ? IM_COL32(63, 63, 70, 255) : t.send_active);
    dl->AddRectFilled(p, ImVec2(p.x + width, p.y + 30.0f), bg, 15.0f);
    ui::push_font(ui::semibold(), 14.0f);
    const ImVec2 ts = ImGui::CalcTextSize(label);
    dl->AddText(ImVec2(p.x + (width - ts.x) * 0.5f, p.y + (30.0f - ts.y) * 0.5f), IM_COL32(255, 255, 255, 255), label);
    ui::pop_font();
    return clicked && enabled;
}

void section_label(const char* text) {
    ui::push_font(ui::semibold(), 13.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, ui::theme().muted);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
    ui::pop_font();
}

// Draws a pen stroke on screen: `origin` + canvas pixels * `scale`. One polyline with round ends
// (a few vertices per point; burn_annotations() paints the round-capped segments into the
// canvas image once the stroke is finished).
void draw_stroke(ImDrawList* dl, const AnnotationShape& s, ImVec2 origin, float scale) {
    if (s.points.empty()) return;
    const float w = std::max(s.width * scale, 1.0f);
    std::vector<ImVec2> pts;
    pts.reserve(s.points.size());
    for (const AnnotationPoint& p : s.points) pts.emplace_back(origin.x + p.x * scale, origin.y + p.y * scale);
    if (pts.size() > 1) dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), s.color, ImDrawFlags_None, w);
    dl->AddCircleFilled(pts.front(), w * 0.5f, s.color, 12);
    if (pts.size() > 1) dl->AddCircleFilled(pts.back(), w * 0.5f, s.color, 12);
}

bool load_png(const std::filesystem::path& path, ImageRgba8& image) {
    std::ifstream f(path, std::ios::binary);
    const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
    std::string error;
    return !bytes.empty() && decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), image, error) &&
           image.width <= 8192 && image.height <= 8192;
}

int resize_callback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* s = static_cast<std::string*>(data->UserData);
        s->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = s->data();
    }
    return 0;
}

}  // namespace

SketchWindow::~SketchWindow() {
    job_.cancel();
    forget_results();
    release_canvas_texture();
}

void SketchWindow::release_canvas_texture() {
    if (canvas_texture_ != 0 && images_.destroy) images_.destroy(canvas_texture_);
    canvas_texture_ = 0;
    canvas_stale_ = true;
}

void SketchWindow::update_canvas_texture() {
    if (!images_.create || (!canvas_stale_ && canvas_revision_ == doc_.revision())) return;
    release_canvas_texture();
    canvas_image_ = doc_.render();
    if (!doc_.empty()) canvas_texture_ = images_.create(canvas_image_.width, canvas_image_.height, canvas_image_.mips[0].data());
    canvas_revision_ = doc_.revision();
    canvas_stale_ = false;
}

void SketchWindow::commit_stroke(AnnotationShape stroke) {
    const bool current = images_.create && !canvas_stale_ && canvas_revision_ == doc_.revision() &&
                         canvas_image_.width == doc_.width() && canvas_image_.height == doc_.height();
    const std::uint64_t before = doc_.revision();
    doc_.add_stroke(std::move(stroke));
    if (!current || doc_.revision() == before) return;  // else update_canvas_texture() renders it all
    burn_annotations(canvas_image_, {doc_.strokes().back()});
    if (canvas_texture_ != 0 && images_.destroy) images_.destroy(canvas_texture_);
    canvas_texture_ = images_.create(canvas_image_.width, canvas_image_.height, canvas_image_.mips[0].data());
    canvas_revision_ = doc_.revision();
}

bool SketchWindow::paste_image() {
    const Platform::ClipboardAttachment clip = Platform::clipboard_attachment();
    ImageRgba8 image;
    std::string error;
    bool ok = false;
    if (!clip.image.empty()) {
        ok = decode_image_rgba8(std::as_bytes(std::span(clip.image.data(), clip.image.size())), image, error);
    } else {
        for (const std::string& f : clip.files) {
            if (load_png(f, image)) {  // any image format the engine decodes
                ok = true;
                break;
            }
        }
    }
    if (!ok) {
        error_ = clip.empty() ? "There is no image on the clipboard. Copy an image (or a screenshot) and paste again."
                              : "The clipboard's image could not be read.";
        return false;
    }
    error_.clear();
    doc_.set_background(std::move(image));
    return true;
}

void SketchWindow::set_services(UiImages images, std::filesystem::path work_dir, std::vector<std::shared_ptr<ImageBackend>> backends) {
    images_ = std::move(images);
    work_dir_ = std::move(work_dir);
    // Keep the user's choice when the same generators come again.
    const std::string chosen = backend_ ? backend_->name() : std::string{};
    backends_ = std::move(backends);
    backend_ = backends_.empty() ? nullptr : backends_.front();
    for (const auto& b : backends_) {
        if (b->name() == chosen) backend_ = b;
    }
}

void SketchWindow::open(SketchDocument document, std::string title) {
    job_.cancel();
    forget_results();
    doc_ = std::move(document);
    canvas_stale_ = true;
    title_ = std::move(title);
    error_.clear();
    notice_.clear();
    drawing_ = false;
    compare_ = false;
    opening_ = true;
    pending_ = Result::None;
}

void SketchWindow::reopen_with_error(std::string error) {
    error_ = std::move(error);
    drawing_ = false;
    opening_ = true;
    pending_ = Result::None;
}

void SketchWindow::forget_results() {
    std::error_code ec;
    for (const Generated& g : generated_) {
        if (g.texture != 0 && images_.destroy) images_.destroy(g.texture);
        std::filesystem::remove(g.file, ec);  // the kept ones were copied into the game on Save
    }
    generated_.clear();
    shown_ = 0;
}

void SketchWindow::generate() {
    error_.clear();
    if (!backend_ || work_dir_.empty()) {
        error_ = "Image generation is not available here.";
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(work_dir_, ec);
    const ImageRgba8 sketch = doc_.render(static_cast<std::uint32_t>(doc_.settings.resolution));
    const std::filesystem::path input = work_dir_ / "input.png";
    std::string err;
    if (!write_png_rgba8(input, sketch.width, sketch.height, sketch.mips[0].data(), std::size_t{sketch.width} * 4, err)) {
        error_ = "Could not write the sketch for the request: " + err;
        return;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "result-%lld-%d.png", static_cast<long long>(std::time(nullptr)), ++request_counter_);
    SketchRequest req;
    req.sketch_png = input;
    req.output = work_dir_ / name;
    req.prompt = sketch_prompt(doc_.prompt, doc_.settings.style);
    req.influence = static_cast<float>(doc_.settings.influence) / 100.0f;
    req.width = sketch.width;
    req.height = sketch.height;
    job_backend_ = backend_->name();
    if (!job_.start(backend_, req)) {
        error_ = job_.error();
        return;
    }
    job_started_ = ImGui::GetTime();
}

void SketchWindow::poll_job() {
    const GenerationJob::State before = job_.state();
    const GenerationJob::State state = job_.poll();
    if (before != GenerationJob::State::Running || state == GenerationJob::State::Running) return;
    if (state == GenerationJob::State::Failed) {
        error_ = job_.error();
        return;
    }
    if (state != GenerationJob::State::Done) return;
    Generated g;
    g.file = job_.request().output;
    g.prompt = job_.request().prompt;
    g.settings = doc_.settings;
    g.backend = job_backend_;
    g.created = sketch_utc_now();
    ImageRgba8 image;
    if (!load_png(g.file, image)) {
        error_ = "The service sent something that is not an image.";
        std::error_code ec;
        std::filesystem::remove(g.file, ec);
        return;
    }
    g.width = image.width;
    g.height = image.height;
    if (images_.create) g.texture = images_.create(image.width, image.height, image.mips[0].data());
    generated_.push_back(std::move(g));
    shown_ = generated_.size() - 1;
}

void SketchWindow::start_export(std::filesystem::path source, const std::string& suggested_name) {
    error_.clear();
    notice_.clear();
    auto state = std::make_shared<ExportState>();
    export_ = state;
    export_source_ = std::move(source);
    const std::filesystem::path start = export_dir_.empty() ? std::filesystem::path{} : export_dir_ / suggested_name;
    std::weak_ptr<ExportState> weak = state;
    Platform::show_save_image_dialog(
        [weak](std::string path) {
            if (auto s = weak.lock()) {
                std::lock_guard lock(s->mutex);
                s->chosen = std::move(path);
                s->answered = true;
            }
        },
        start.string());
}

void SketchWindow::poll_export() {
    if (!export_) return;
    std::string chosen;
    {
        std::lock_guard lock(export_->mutex);
        if (!export_->answered) return;
        chosen = export_->chosen;
    }
    export_.reset();
    if (chosen.empty()) return;  // cancelled
    std::filesystem::path written;
    if (std::string err = export_sketch_image(export_source_, chosen, &written); !err.empty()) {
        error_ = err;
        return;
    }
    export_dir_ = written.parent_path();
    notice_ = "Exported to " + written.string();
}

void SketchWindow::close() {
    job_.cancel();
    drawing_ = false;
    open_ = false;
    release_canvas_texture();
    ImGui::CloseCurrentPopup();
}

SketchWindow::Result SketchWindow::draw() {
    if (opening_) {
        ImGui::OpenPopup(kPopup);
        opening_ = false;
        open_ = true;
    }
    if (!open_) return Result::None;
    poll_job();
    poll_export();
    const ImGuiIO& io = ImGui::GetIO();
    const float margin = 40.0f;
    ImGui::SetNextWindowPos(ImVec2(margin, margin));
    ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x - 2.0f * margin, io.DisplaySize.y - 2.0f * margin));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f, 12.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 16.0f);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, ui::theme().panel);
    const bool visible = ImGui::BeginPopupModal(kPopup, nullptr,
                                                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (!visible) {
        open_ = false;
        job_.cancel();
        return Result::Cancelled;
    }
    pending_ = Result::None;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    draw_toolbar();
    const float body_y = origin.y + kToolbarHeight + 6.0f;
    const float body_h = avail.y - kToolbarHeight - 6.0f;
    const float canvas_w = avail.x - kSidebarWidth - 16.0f;
    const Generated* compared = compare_ && shown_ < generated_.size() ? &generated_[shown_] : nullptr;
    if (compared != nullptr) {
        // Compare: the sketch and the result side by side.
        const float half = (canvas_w - 12.0f) * 0.5f;
        draw_canvas(origin.x, body_y, half, body_h);
        draw_result_image(origin.x + half + 12.0f, body_y, half, body_h, *compared);
    } else {
        draw_canvas(origin.x, body_y, canvas_w, body_h);
    }
    draw_sidebar(origin.x + canvas_w + 16.0f, body_y, kSidebarWidth, body_h);

    // Keys (not while typing the prompt): undo / redo, Cmd/Ctrl+S saves, Escape cancels.
    // Not while a combo list is open either (the modal is not the focused window then).
    if (!io.WantTextInput && !ImGui::IsAnyItemActive() && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) {
        const bool mod = io.KeyCtrl || io.KeySuper;
        if (mod && ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
            if (io.KeyShift) {
                doc_.redo();
            } else {
                doc_.undo();
            }
        }
        if (mod && ImGui::IsKeyPressed(ImGuiKey_Y, false)) doc_.redo();
        if (mod && ImGui::IsKeyPressed(ImGuiKey_V, false)) paste_image();
        if (mod && ImGui::IsKeyPressed(ImGuiKey_S, false)) pending_ = Result::Saved;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) pending_ = Result::Cancelled;
    }

    const Result r = pending_;
    if (r != Result::None) close();
    ImGui::EndPopup();
    return r;
}

void SketchWindow::draw_toolbar() {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float x0 = ImGui::GetCursorScreenPos().x;
    const float y0 = ImGui::GetCursorScreenPos().y;
    ImGui::SetCursorScreenPos(ImVec2(x0, y0 + 7.0f));
    ImGui::BeginGroup();

    // Colours: round swatches, the chosen one ringed.
    for (int i = 0; i < static_cast<int>(std::size(kColors)); ++i) {
        ImGui::PushID(i);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##color", ImVec2(28.0f, 30.0f))) color_ = i;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kColorNames[i]);
        const ImVec2 center(p.x + 14.0f, p.y + 15.0f);
        if (i == color_) dl->AddCircle(center, 12.5f, t.text, 24, 2.0f);
        dl->AddCircleFilled(center, 9.0f, kColors[i], 24);
        dl->AddCircle(center, 9.0f, IM_COL32(0, 0, 0, 40), 24, 1.0f);
        ImGui::PopID();
        ImGui::SameLine(0.0f, 1.0f);
    }
    separator();

    // Brush size, in canvas pixels.
    ui::push_font(ui::regular(), 14.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8.0f, 7.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 15.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, 12.0f);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, t.bubble);
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, t.selected);
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, t.selected);
    ImGui::PushStyleColor(ImGuiCol_SliderGrab, t.send_active);
    ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, t.send_active);
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);
    ImGui::SetNextItemWidth(150.0f);
    ImGui::SliderFloat("##brush", &brush_, 1.0f, 48.0f, "Brush %.0f px", ImGuiSliderFlags_AlwaysClamp);
    ImGui::PopStyleColor(6);
    ImGui::PopStyleVar(3);
    ui::pop_font();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Brush size, in pixels of the %ux%u canvas", doc_.width(), doc_.height());
    separator();

    if (ui::pill("Undo", false, doc_.can_undo())) doc_.undo();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Undo (Cmd/Ctrl+Z)");
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Redo", false, doc_.can_redo())) doc_.redo();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Redo (Cmd/Ctrl+Shift+Z)");
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Clear", false, !doc_.empty())) doc_.clear();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Erase the whole drawing and the pasted image (can be undone)");
    separator();
    if (doc_.background() == nullptr) {
        if (ui::pill("Paste image", false, true)) paste_image();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Put the clipboard's image under the drawing (Cmd/Ctrl+V)");
    } else {
        if (ui::pill("Remove image", false, true)) doc_.remove_background();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Take the pasted image away (can be undone). Cmd/Ctrl+V replaces it");
    }
    separator();
    if (ui::pill("Export...", false, !doc_.empty() && !export_ && !work_dir_.empty())) {
        // The sketch at the output resolution, written to the work folder, then exported from there.
        std::error_code ec;
        std::filesystem::create_directories(work_dir_, ec);
        const std::filesystem::path tmp = work_dir_ / "export-sketch.png";
        const ImageRgba8 image = doc_.render(static_cast<std::uint32_t>(doc_.settings.resolution));
        std::string err;
        if (write_png_rgba8(tmp, image.width, image.height, image.mips[0].data(), std::size_t{image.width} * 4, err)) {
            start_export(tmp, "sketch.png");
        } else {
            error_ = "Could not export the sketch: " + err;
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Save the sketch anywhere, as PNG or JPG");
    ImGui::EndGroup();

    // Right side: the title, Cancel and Save.
    const float save_w = 76.0f, cancel_w = 84.0f;
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    ui::push_font(ui::regular(), 13.0f);
    const float name_w = ImGui::CalcTextSize(title_.c_str()).x;
    const float name_x = right - save_w - cancel_w - 16.0f - name_w;
    if (name_x > ImGui::GetItemRectMax().x + 16.0f) dl->AddText(ImVec2(name_x, y0 + 15.0f), t.faint, title_.c_str());
    ui::pop_font();
    ImGui::SetCursorScreenPos(ImVec2(right - save_w - cancel_w - 6.0f, y0 + 7.0f));
    if (ui::pill("Cancel", false)) pending_ = Result::Cancelled;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Close without saving (Escape)");
    ImGui::SetCursorScreenPos(ImVec2(right - save_w, y0 + 7.0f));
    if (primary_button("##save", "Save", save_w, true)) pending_ = Result::Saved;
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Save the sketch as a reference image of this row (Cmd/Ctrl+S)");
    }
    ImGui::SetCursorScreenPos(ImVec2(x0, y0 + kToolbarHeight));
}

void SketchWindow::draw_canvas(float x, float y, float w, float h) {
    if (w < 10.0f || h < 10.0f) return;
    const float cw = static_cast<float>(doc_.width()), ch = static_cast<float>(doc_.height());
    // The canvas fits the area with a margin, centred.
    const float scale = std::min((w - 32.0f) / cw, (h - 32.0f) / ch);
    if (scale <= 0.0f) return;
    const float iw = cw * scale, ih = ch * scale;
    const ImVec2 origin(std::floor(x + (w - iw) * 0.5f), std::floor(y + (h - ih) * 0.5f));
    const ImVec2 end(origin.x + iw, origin.y + ih);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), ui::theme().bubble, 12.0f);
    dl->AddRectFilled(origin, end, IM_COL32(255, 255, 255, 255));
    dl->AddRect(ImVec2(origin.x - 0.5f, origin.y - 0.5f), ImVec2(end.x + 0.5f, end.y + 0.5f), IM_COL32(0, 0, 0, 30));

    // Mouse: press, drag and release draws one stroke (the whole area takes the clicks, so a
    // stroke may start just outside the canvas; points are clamped onto it).
    ImGui::SetCursorScreenPos(ImVec2(x, y));
    ImGui::InvisibleButton("##sketch_canvas", ImVec2(w, h));
    const ImVec2 m = ImGui::GetIO().MousePos;
    const AnnotationPoint pt{std::clamp((m.x - origin.x) / scale, 0.0f, cw), std::clamp((m.y - origin.y) / scale, 0.0f, ch)};
    const bool hovered = ImGui::IsItemHovered();
    if (ImGui::IsItemActivated()) {
        drawing_ = true;
        current_ = AnnotationShape{};
        current_.kind = AnnotationShape::Kind::Pen;
        current_.color = kColors[color_];
        current_.width = brush_;
        current_.points = {pt};
    }
    if (drawing_ && ImGui::IsItemActive()) {
        const AnnotationPoint& last = current_.points.back();
        const float dx = (pt.x - last.x) * scale, dy = (pt.y - last.y) * scale;
        if (dx * dx + dy * dy >= 2.25f) current_.points.push_back(pt);  // 1.5 points apart
    }
    if (drawing_ && ImGui::IsItemDeactivated()) {
        drawing_ = false;
        commit_stroke(std::move(current_));
        current_ = AnnotationShape{};
    }

    dl->PushClipRect(origin, end, true);
    update_canvas_texture();
    if (canvas_texture_ != 0) {
        dl->AddImage(ImTextureRef(static_cast<ImTextureID>(canvas_texture_)), origin, end);
    } else if (!images_.create) {
        for (const AnnotationShape& s : doc_.strokes()) draw_stroke(dl, s, origin, scale);
    }
    if (drawing_) draw_stroke(dl, current_, origin, scale);
    // The brush under the mouse: its size and colour.
    if (hovered || drawing_) {
        const ImVec2 c(origin.x + pt.x * scale, origin.y + pt.y * scale);
        const float r = std::max(brush_ * scale * 0.5f, 1.5f);
        dl->AddCircle(c, r + 1.0f, IM_COL32(255, 255, 255, 200), 24, 1.0f);
        dl->AddCircle(c, r, IM_COL32(0, 0, 0, 160), 24, 1.0f);
    }
    dl->PopClipRect();
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_None);

    if (doc_.empty() && !drawing_) {
        const char* hint = "Draw a rough concept, or paste an image (Cmd/Ctrl+V) to draw over";
        ui::push_font(ui::regular(), 13.0f);
        const ImVec2 ts = ImGui::CalcTextSize(hint);
        const ImVec2 p(origin.x + (iw - ts.x) * 0.5f, end.y - ts.y - 16.0f);
        dl->AddRectFilled(ImVec2(p.x - 12.0f, p.y - 6.0f), ImVec2(p.x + ts.x + 12.0f, p.y + ts.y + 6.0f), IM_COL32(24, 24, 27, 200),
                          12.0f);
        dl->AddText(p, IM_COL32(255, 255, 255, 255), hint);
        ui::pop_font();
    }
}

void SketchWindow::draw_result_image(float x, float y, float w, float h, const Generated& g) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), ui::theme().bubble, 12.0f);
    if (g.texture == 0 || g.width == 0 || g.height == 0) return;
    const float scale = std::min((w - 32.0f) / static_cast<float>(g.width), (h - 32.0f) / static_cast<float>(g.height));
    if (scale <= 0.0f) return;
    const float iw = static_cast<float>(g.width) * scale, ih = static_cast<float>(g.height) * scale;
    const ImVec2 mn(std::floor(x + (w - iw) * 0.5f), std::floor(y + (h - ih) * 0.5f));
    dl->AddImage(ImTextureRef(static_cast<ImTextureID>(g.texture)), mn, ImVec2(mn.x + iw, mn.y + ih));
}

void SketchWindow::draw_results(float w, float h) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool running = job_.state() == GenerationJob::State::Running;
    const bool has = shown_ < generated_.size();
    const float bar = has ? 38.0f : 0.0f;  // the buttons under the image
    const float ih = std::max(h - bar, 120.0f);
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + ih), t.bubble, 12.0f);
    if (has) {
        const Generated& g = generated_[shown_];
        if (g.texture != 0) {
            const float scale = std::min((w - 16.0f) / static_cast<float>(g.width), (ih - 16.0f) / static_cast<float>(g.height));
            const float iw = static_cast<float>(g.width) * scale, ihh = static_cast<float>(g.height) * scale;
            const ImVec2 mn(std::floor(p.x + (w - iw) * 0.5f), std::floor(p.y + (ih - ihh) * 0.5f));
            dl->AddImageRounded(ImTextureRef(static_cast<ImTextureID>(g.texture)), mn, ImVec2(mn.x + iw, mn.y + ihh), ImVec2(0, 0),
                                ImVec2(1, 1), IM_COL32_WHITE, 6.0f);
        } else {
            const std::string name = g.file.filename().string();
            dl->AddText(ImVec2(p.x + 12.0f, p.y + 12.0f), t.muted, name.c_str());
        }
    }
    if (running || !has) {
        // A note in the middle: progress, or what will appear here.
        char note[128];
        if (running) {
            const GenerationProgress pr = job_.progress();
            const int secs = static_cast<int>(ImGui::GetTime() - job_started_);
            if (pr.stage == "sampling" && pr.total > 0) {
                std::snprintf(note, sizeof(note), "Generating with %s... step %d of %d, %d s", job_backend_.c_str(),
                              std::min(pr.completed + 1, pr.total), pr.total, secs);
            } else if (pr.stage == "vae_decode") {
                std::snprintf(note, sizeof(note), "Generating with %s... finishing, %d s", job_backend_.c_str(), secs);
            } else {
                std::snprintf(note, sizeof(note), "Generating with %s... %d s", job_backend_.c_str(), secs);
            }
        } else {
            std::snprintf(note, sizeof(note), "The generated image will appear here");
        }
        const ImVec2 ts = ImGui::CalcTextSize(note);
        const ImVec2 c(p.x + w * 0.5f, p.y + ih * 0.5f);
        if (has) dl->AddRectFilled(ImVec2(c.x - ts.x * 0.5f - 12.0f, c.y - 14.0f), ImVec2(c.x + ts.x * 0.5f + 12.0f, c.y + 14.0f),
                                   IM_COL32(24, 24, 27, 200), 14.0f);
        if (running) {
            // A small spinner above the text.
            const float a = static_cast<float>(ImGui::GetTime()) * 6.0f;
            dl->PathArcTo(ImVec2(c.x, c.y - 30.0f), 9.0f, a, a + 4.2f, 20);
            dl->PathStroke(t.muted, 0, 2.0f);
        } else {
            ui::draw_icon(dl, ui::Icon::Image, ImVec2(c.x, c.y - 22.0f), 22.0f, t.faint, 1.4f);
        }
        dl->AddText(ImVec2(c.x - ts.x * 0.5f, c.y - ts.y * 0.5f), has ? IM_COL32(255, 255, 255, 255) : t.muted, note);
    }
    ImGui::Dummy(ImVec2(w, ih));
    if (!has) return;

    // Under the image: browse the session's results, keep one, compare with the sketch.
    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + ih + 6.0f));
    if (ui::pill("<", false, shown_ > 0)) --shown_;
    ImGui::SameLine(0.0f, 2.0f);
    char pos[32];
    std::snprintf(pos, sizeof(pos), "%zu/%zu", shown_ + 1, generated_.size());
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 6.0f);
    ImGui::TextUnformatted(pos);
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - 6.0f);
    if (ui::pill(">", false, shown_ + 1 < generated_.size())) ++shown_;
    ImGui::SameLine(0.0f, 8.0f);
    Generated& g = generated_[shown_];
    if (ui::pill(g.kept ? "Kept" : "Keep", g.kept)) g.kept = !g.kept;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Kept results are added to the reference row when you save");
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Compare", compare_)) compare_ = !compare_;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show the sketch and this result side by side");
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Export", false, !export_)) start_export(g.file, "result.png");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Save this result anywhere, as PNG or JPG");
}

void SketchWindow::draw_sidebar(float x, float y, float w, float h) {
    const ui::Theme& t = ui::theme();
    ImGui::SetCursorScreenPos(ImVec2(x, y));
    ImGui::BeginChild("##sketch_sidebar", ImVec2(w, h), 0, ImGuiWindowFlags_NoBackground);
    ui::push_font(ui::regular(), 14.0f);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, t.code_bg);
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, t.selected);
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, t.selected);
    ImGui::PushStyleColor(ImGuiCol_SliderGrab, t.send_active);
    ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, t.send_active);
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8.0f, 6.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 8.0f));

    section_label("Prompt");
    ImGui::InputTextMultiline("##sketch_prompt", doc_.prompt.data(), doc_.prompt.capacity() + 1, ImVec2(-FLT_MIN, 120.0f),
                              ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_WordWrap, resize_callback, &doc_.prompt);
    if (doc_.prompt.empty() && !ImGui::IsItemActive()) {
        const ImVec2 mn = ImGui::GetItemRectMin();
        ImGui::GetWindowDrawList()->AddText(ImVec2(mn.x + 8.0f, mn.y + 6.0f), t.faint, "Material, style, lighting...");
    }
    ImGui::Dummy(ImVec2(1.0f, 4.0f));

    section_label("Sketch influence");
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::SliderInt("##influence", &doc_.settings.influence, 0, 100, "%d%%", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("How closely the result follows the sketch's lines");

    section_label("Aspect ratio");
    for (SketchAspect a : kSketchAspects) {
        if (ui::pill(sketch_aspect_key(a), doc_.aspect() == a) && doc_.aspect() != a) doc_.set_aspect(a);
        ImGui::SameLine(0.0f, 4.0f);
    }
    ImGui::NewLine();

    section_label("Resolution");
    ImGui::SetNextItemWidth(-FLT_MIN);
    const std::string res_label = std::to_string(doc_.settings.resolution) + " px";
    if (ImGui::BeginCombo("##resolution", res_label.c_str())) {
        for (int r : kSketchResolutions) {
            const std::string label = std::to_string(r) + " px";
            if (ImGui::Selectable(label.c_str(), r == doc_.settings.resolution)) doc_.settings.resolution = r;
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The generated image's longer side");

    if (backends_.size() > 1) {
        section_label("Generator");
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::BeginDisabled(job_.state() == GenerationJob::State::Running);
        if (ImGui::BeginCombo("##generator", backend_ ? backend_->name().c_str() : "")) {
            for (const auto& b : backends_) {
                if (ImGui::Selectable(b->name().c_str(), b == backend_)) {
                    backend_ = b;
                    error_.clear();
                }
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Built-in (local): free, runs inside the editor, nothing to start.\n"
                              "ComfyUI (local): free, runs on this computer (start it with: comfy launch --background).\n"
                              "Stability AI: hosted, paid credits, needs an API key.");
        }
    }

    section_label("Style");
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##style", sketch_style_label(doc_.settings.style))) {
        for (SketchStyle s : kSketchStyles) {
            if (ImGui::Selectable(sketch_style_label(s), s == doc_.settings.style)) doc_.settings.style = s;
        }
        ImGui::EndCombo();
    }
    ImGui::Dummy(ImVec2(1.0f, 4.0f));

    const bool running = job_.state() == GenerationJob::State::Running;
    const std::string problem = !backend_ ? "Image generation is not available here." : backend_->setup_problem();
    const bool has_prompt = doc_.prompt.find_first_not_of(" \t\r\n") != std::string::npos;
    if (running) {
        if (primary_button("##cancel_gen", "Cancel generation", ImGui::GetContentRegionAvail().x, true)) job_.cancel();
    } else {
        const bool can = problem.empty() && !doc_.empty() && has_prompt;
        if (primary_button("##generate", generated_.empty() ? "Generate" : "Regenerate", ImGui::GetContentRegionAvail().x, can)) generate();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (!problem.empty()) {
                ImGui::SetTooltip("%s", problem.c_str());
            } else if (doc_.empty()) {
                ImGui::SetTooltip("Draw something first");
            } else if (!has_prompt) {
                ImGui::SetTooltip("Describe the result in the prompt first");
            } else {
                ImGui::SetTooltip("Send the sketch and the prompt to %s", backend_->name().c_str());
            }
        }
    }
    if (!running && backend_ && backend_->model_loaded()) {
        // The built-in generator keeps its model in memory (about 8 GB) between images.
        if (ui::pill("Unload model", false)) backend_->unload_model();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Free the memory the image model uses; the next image loads it again");
    }
    if (!problem.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.muted);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(problem.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    }
    if (!notice_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.ok);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(notice_.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    }
    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(error_.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    }
    ImGui::Dummy(ImVec2(1.0f, 4.0f));

    std::size_t kept = 0;
    for (const Generated& g : generated_) kept += g.kept ? 1 : 0;
    if (kept > 0) {
        char label[64];
        std::snprintf(label, sizeof(label), "Result (%zu kept: added to the row on Save)", kept);
        section_label(label);
    } else {
        section_label("Result");
    }
    draw_results(ImGui::GetContentRegionAvail().x, std::max(ImGui::GetContentRegionAvail().y - 4.0f, 200.0f));

    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(6);
    ui::pop_font();
    ImGui::EndChild();
}

}  // namespace engine::editor
