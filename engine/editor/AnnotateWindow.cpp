#include "editor/AnnotateWindow.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <imgui.h>

#include "editor/EditorUi.h"

namespace engine::editor {
namespace {

constexpr const char* kPopup = "Draw on the image##annotate";
constexpr float kToolbarHeight = 44.0f;

constexpr ImU32 kColors[] = {
    IM_COL32(239, 68, 68, 255),  IM_COL32(249, 115, 22, 255), IM_COL32(250, 204, 21, 255), IM_COL32(34, 197, 94, 255),
    IM_COL32(59, 130, 246, 255), IM_COL32(24, 24, 27, 255),   IM_COL32(255, 255, 255, 255),
};
constexpr const char* kColorNames[] = {"Red", "Orange", "Yellow", "Green", "Blue", "Black", "White"};
constexpr float kSizes[] = {2.5f, 5.0f, 9.0f};  // line widths on screen, points
constexpr const char* kSizeNames[] = {"Thin", "Medium", "Thick"};

// A rounded toggle button with a text label; returns true when clicked.
bool pill(const char* label, bool selected, bool enabled = true) {
    const ui::Theme& t = ui::theme();
    ui::push_font(ui::regular(), 14.0f);
    const ImVec2 ts = ImGui::CalcTextSize(label, nullptr, true);
    const ImVec2 size(ts.x + 24.0f, 30.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    const bool clicked = ImGui::InvisibleButton(label, size);
    ImGui::EndDisabled();
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (selected) {
        dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), t.send_active, 15.0f);
    } else if (hovered && enabled) {
        dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), t.hover, 15.0f);
    }
    const ImU32 col = selected ? IM_COL32(255, 255, 255, 255) : (enabled ? t.text : t.faint);
    dl->AddText(ImVec2(p.x + 12.0f, p.y + (size.y - ts.y) * 0.5f), col, label);
    ui::pop_font();
    return clicked && enabled;
}

void separator() {
    ImGui::SameLine(0.0f, 10.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x, p.y + 6.0f), ImVec2(p.x, p.y + 24.0f), ui::theme().border, 1.0f);
    ImGui::Dummy(ImVec2(1.0f, 30.0f));
    ImGui::SameLine(0.0f, 10.0f);
}

// Draws a shape on screen: `origin` + image pixels * `scale`.
void draw_shape(ImDrawList* dl, const AnnotationShape& s, ImVec2 origin, float scale) {
    const float w = std::max(s.width * scale, 1.0f);
    for (const AnnotationSegment& seg : annotation_segments(s)) {
        const ImVec2 a(origin.x + seg.a.x * scale, origin.y + seg.a.y * scale);
        const ImVec2 b(origin.x + seg.b.x * scale, origin.y + seg.b.y * scale);
        if (a.x != b.x || a.y != b.y) dl->AddLine(a, b, s.color, w);
        // Round caps and joints, as burn_annotations() paints them.
        dl->AddCircleFilled(a, w * 0.5f, s.color, 12);
        dl->AddCircleFilled(b, w * 0.5f, s.color, 12);
    }
}

}  // namespace

void AnnotateWindow::open(std::uint64_t texture, std::uint32_t width, std::uint32_t height, std::vector<AnnotationShape> shapes,
                          std::string title) {
    texture_ = texture;
    width_ = width;
    height_ = height;
    shapes_ = std::move(shapes);
    redo_.clear();
    title_ = std::move(title);
    drawing_ = false;
    opening_ = true;
    pending_ = Result::None;
}

AnnotateWindow::Result AnnotateWindow::draw() {
    if (opening_) {
        ImGui::OpenPopup(kPopup);
        opening_ = false;
        open_ = true;
    }
    if (!open_) return Result::None;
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
        return Result::Cancelled;
    }
    pending_ = Result::None;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    draw_toolbar(avail.x);
    const ImVec2 c = ImGui::GetCursorScreenPos();
    draw_canvas(c.x, c.y + 6.0f, avail.x, avail.y - kToolbarHeight - 6.0f);

    // Keys: undo / redo, Escape cancels, Enter keeps the drawing.
    const bool mod = io.KeyCtrl || io.KeySuper;
    if (mod && ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
        if (io.KeyShift) {
            if (!redo_.empty()) {
                shapes_.push_back(std::move(redo_.back()));
                redo_.pop_back();
            }
        } else if (!shapes_.empty()) {
            redo_.push_back(std::move(shapes_.back()));
            shapes_.pop_back();
        }
    }
    if (mod && ImGui::IsKeyPressed(ImGuiKey_Y, false) && !redo_.empty()) {
        shapes_.push_back(std::move(redo_.back()));
        redo_.pop_back();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) pending_ = Result::Cancelled;
    if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) pending_ = Result::Done;

    const Result r = pending_;
    if (r != Result::None) {
        drawing_ = false;
        open_ = false;
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
    return r;
}

void AnnotateWindow::draw_toolbar(float width) {
    const ui::Theme& t = ui::theme();
    const float y0 = ImGui::GetCursorScreenPos().y;
    ImGui::SetCursorScreenPos(ImVec2(ImGui::GetCursorScreenPos().x, y0 + 7.0f));
    ImGui::BeginGroup();
    if (pill("Pen", tool_ == AnnotationShape::Kind::Pen)) tool_ = AnnotationShape::Kind::Pen;
    ImGui::SameLine(0.0f, 4.0f);
    if (pill("Arrow", tool_ == AnnotationShape::Kind::Arrow)) tool_ = AnnotationShape::Kind::Arrow;
    ImGui::SameLine(0.0f, 4.0f);
    if (pill("Box", tool_ == AnnotationShape::Kind::Box)) tool_ = AnnotationShape::Kind::Box;
    separator();

    // Colours: round swatches, the chosen one ringed.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < static_cast<int>(std::size(kColors)); ++i) {
        ImGui::PushID(i);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##color", ImVec2(30.0f, 30.0f))) color_ = i;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kColorNames[i]);
        const ImVec2 center(p.x + 15.0f, p.y + 15.0f);
        if (i == color_) dl->AddCircle(center, 13.0f, t.text, 24, 2.0f);
        dl->AddCircleFilled(center, 9.5f, kColors[i], 24);
        dl->AddCircle(center, 9.5f, IM_COL32(0, 0, 0, 40), 24, 1.0f);
        ImGui::PopID();
        ImGui::SameLine(0.0f, 2.0f);
    }
    separator();

    // Line widths: dots of the width.
    for (int i = 0; i < static_cast<int>(std::size(kSizes)); ++i) {
        ImGui::PushID(100 + i);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##size", ImVec2(30.0f, 30.0f))) size_ = i;
        const bool hov = ImGui::IsItemHovered();
        if (hov) ImGui::SetTooltip("%s", kSizeNames[i]);
        if (i == size_) {
            dl->AddRectFilled(p, ImVec2(p.x + 30.0f, p.y + 30.0f), t.selected, 15.0f);
        } else if (hov) {
            dl->AddRectFilled(p, ImVec2(p.x + 30.0f, p.y + 30.0f), t.hover, 15.0f);
        }
        dl->AddCircleFilled(ImVec2(p.x + 15.0f, p.y + 15.0f), kSizes[i] * 0.5f + 0.5f, t.text, 16);
        ImGui::PopID();
        ImGui::SameLine(0.0f, 2.0f);
    }
    separator();

    if (pill("Undo", false, !shapes_.empty())) {
        redo_.push_back(std::move(shapes_.back()));
        shapes_.pop_back();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Undo (Cmd/Ctrl+Z)");
    ImGui::SameLine(0.0f, 4.0f);
    if (pill("Clear", false, !shapes_.empty())) {
        redo_.clear();
        for (auto it = shapes_.rbegin(); it != shapes_.rend(); ++it) redo_.push_back(std::move(*it));
        shapes_.clear();
    }
    ImGui::EndGroup();

    // Right side: the image's name, Cancel and Done.
    const float done_w = 76.0f, cancel_w = 84.0f;
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    ui::push_font(ui::regular(), 13.0f);
    const float name_w = ImGui::CalcTextSize(title_.c_str()).x;
    const float name_x = right - done_w - cancel_w - 16.0f - name_w;
    if (name_x > ImGui::GetItemRectMax().x + 16.0f) {
        dl->AddText(ImVec2(name_x, y0 + 15.0f), t.faint, title_.c_str());
    }
    ui::pop_font();
    ImGui::SetCursorScreenPos(ImVec2(right - done_w - cancel_w - 6.0f, y0 + 7.0f));
    if (pill("Cancel", false)) pending_ = Result::Cancelled;
    ImGui::SetCursorScreenPos(ImVec2(right - done_w, y0 + 7.0f));
    {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("##done", ImVec2(done_w, 30.0f))) pending_ = Result::Done;
        const bool hov = ImGui::IsItemHovered();
        dl->AddRectFilled(p, ImVec2(p.x + done_w, p.y + 30.0f), hov ? IM_COL32(63, 63, 70, 255) : t.send_active, 15.0f);
        ui::push_font(ui::semibold(), 14.0f);
        const ImVec2 ts = ImGui::CalcTextSize("Done");
        dl->AddText(ImVec2(p.x + (done_w - ts.x) * 0.5f, p.y + (30.0f - ts.y) * 0.5f), IM_COL32(255, 255, 255, 255), "Done");
        ui::pop_font();
        if (hov) ImGui::SetTooltip("Attach the image with the drawing (Enter)");
    }
    ImGui::SetCursorScreenPos(ImVec2(ImGui::GetWindowPos().x + ImGui::GetStyle().WindowPadding.x, y0 + kToolbarHeight));
    (void)width;
}

void AnnotateWindow::draw_canvas(float x, float y, float w, float h) {
    if (w < 10.0f || h < 10.0f || width_ == 0 || height_ == 0) return;
    // The image fits the area (at most twice its size), centred.
    const float scale = std::min({w / static_cast<float>(width_), h / static_cast<float>(height_), 2.0f});
    const float iw = static_cast<float>(width_) * scale, ih = static_cast<float>(height_) * scale;
    const ImVec2 origin(std::floor(x + (w - iw) * 0.5f), std::floor(y + (h - ih) * 0.5f));
    const ImVec2 end(origin.x + iw, origin.y + ih);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), ui::theme().bubble, 12.0f);
    dl->AddImage(ImTextureRef(static_cast<ImTextureID>(texture_)), origin, end);
    dl->AddRect(ImVec2(origin.x - 0.5f, origin.y - 0.5f), ImVec2(end.x + 0.5f, end.y + 0.5f), IM_COL32(0, 0, 0, 30));

    // Mouse: press, drag and release draws one shape (the whole area takes the clicks, so
    // strokes may start just outside the image; points are clamped onto it).
    ImGui::SetCursorScreenPos(ImVec2(x, y));
    ImGui::InvisibleButton("##canvas", ImVec2(w, h));
    const ImVec2 m = ImGui::GetIO().MousePos;
    const AnnotationPoint pt{std::clamp((m.x - origin.x) / scale, 0.0f, static_cast<float>(width_)),
                             std::clamp((m.y - origin.y) / scale, 0.0f, static_cast<float>(height_))};
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (ImGui::IsItemActivated()) {
        drawing_ = true;
        current_ = AnnotationShape{};
        current_.kind = tool_;
        current_.color = kColors[color_];
        current_.width = kSizes[size_] / scale;
        current_.points = {pt};
        if (tool_ != AnnotationShape::Kind::Pen) current_.points.push_back(pt);
    }
    if (drawing_ && ImGui::IsItemActive()) {
        if (current_.kind == AnnotationShape::Kind::Pen) {
            const AnnotationPoint& last = current_.points.back();
            const float dx = (pt.x - last.x) * scale, dy = (pt.y - last.y) * scale;
            if (dx * dx + dy * dy >= 2.25f) current_.points.push_back(pt);  // 1.5 points apart
        } else {
            current_.points.back() = pt;
        }
    }
    if (drawing_ && ImGui::IsItemDeactivated()) {
        drawing_ = false;
        const AnnotationPoint a = current_.points.front(), b = current_.points.back();
        const float len = std::hypot(b.x - a.x, b.y - a.y) * scale;
        // A click without a drag makes a dot with the pen; an arrow or a box needs some length.
        if (current_.kind == AnnotationShape::Kind::Pen || len >= 4.0f) {
            shapes_.push_back(std::move(current_));
            redo_.clear();
        }
    }

    dl->PushClipRect(origin, end, true);
    for (const AnnotationShape& s : shapes_) draw_shape(dl, s, origin, scale);
    if (drawing_) draw_shape(dl, current_, origin, scale);
    dl->PopClipRect();

    if (shapes_.empty() && !drawing_) {
        const char* hint = "Draw on the image to show what you mean";
        ui::push_font(ui::regular(), 13.0f);
        const ImVec2 ts = ImGui::CalcTextSize(hint);
        const ImVec2 p(origin.x + (iw - ts.x) * 0.5f, end.y - ts.y - 16.0f);
        dl->AddRectFilled(ImVec2(p.x - 12.0f, p.y - 6.0f), ImVec2(p.x + ts.x + 12.0f, p.y + ts.y + 6.0f), IM_COL32(24, 24, 27, 200),
                          12.0f);
        dl->AddText(p, IM_COL32(255, 255, 255, 255), hint);
        ui::pop_font();
    }
}

}  // namespace engine::editor
