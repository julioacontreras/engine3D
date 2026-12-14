#include "core/GameConfig.h"
#include "editor/StartPage.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "editor/EditorUi.h"

namespace engine::editor {
namespace fs = std::filesystem;

namespace {

constexpr float kColumnWidth = 640.0f;
constexpr float kRowHeight = 64.0f;

float text_width(const std::string& text, float size, bool bold = false) {
    ui::push_font(bold ? ui::semibold() : ui::regular(), size);
    const float w = ImGui::CalcTextSize(text.c_str()).x;
    ui::pop_font();
    return w;
}

void draw_text(ImDrawList* dl, ImVec2 pos, ImU32 col, const std::string& text, float size, bool bold = false) {
    ui::push_font(bold ? ui::semibold() : ui::regular(), size);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), pos, col, text.c_str());
    ui::pop_font();
}

// Shortens `text` with an ellipsis to fit `width`.
std::string fit_text(const std::string& text, float size, float width, bool bold = false) {
    if (text_width(text, size, bold) <= width) return text;
    std::string s = text;
    while (!s.empty() && text_width(s + "...", size, bold) > width) {
        std::size_t n = s.size() - 1;
        while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
        s.resize(n);
    }
    return s + "...";
}

// "~/Documents/..." for folders in the home folder.
std::string display_path(const fs::path& p) {
    std::string s = p.string();
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        const std::string h = home;
        if (s.size() > h.size() && s.compare(0, h.size(), h) == 0 && s[h.size()] == '/') s = "~" + s.substr(h.size());
    }
    return s;
}

std::int64_t epoch_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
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

StartPage::StartPage(fs::path root) : root_(std::move(root)) {}

void StartPage::refresh(double now) {
    // The list follows the disk (projects made or deleted elsewhere) without scanning every frame.
    if (listed_at_ >= 0.0 && now - listed_at_ < 2.0) return;
    listed_at_ = now;
    projects_ = list_projects(root_);
}

std::optional<fs::path> StartPage::create() {
    error_.clear();
    fs::path folder = create_project(root_, name_, &error_);
    if (folder.empty()) return std::nullopt;
    name_.clear();
    return folder;
}

std::optional<fs::path> StartPage::create_or_open(const std::string& name) {
    const std::string folder_name = project_folder_name(name);
    std::error_code ec;
    if (!folder_name.empty() && fs::is_regular_file(manifest_path(root_ / folder_name), ec)) return root_ / folder_name;
    name_ = name;
    return create();
}

std::optional<fs::path> StartPage::draw(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    refresh(now);
    std::optional<fs::path> chosen;

    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::ColorConvertU32ToFloat4(t.background));
    ImGui::Begin("##start_page", nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    const float col_w = std::min(kColumnWidth, size.x - 64.0f);
    const float x = pos.x + (size.x - col_w) * 0.5f;
    float y = pos.y + std::max(48.0f, size.y * 0.12f);

    // Title.
    draw_text(dl, ImVec2(x, y), t.text, "Projects", 30.0f, true);
    y += 44.0f;
    draw_text(dl, ImVec2(x, y), t.muted, "Name a new simulation to start it, or open one you made before.", 15.0f);
    y += 40.0f;

    // New project: name field and Create button.
    {
        constexpr float kCardPad = 20.0f;
        const float card_h = 124.0f + (error_.empty() ? 0.0f : 26.0f);
        dl->AddRectFilled(ImVec2(x, y), ImVec2(x + col_w, y + card_h), t.panel, 16.0f);
        dl->AddRect(ImVec2(x, y), ImVec2(x + col_w, y + card_h), t.border, 16.0f);
        draw_text(dl, ImVec2(x + kCardPad, y + kCardPad), t.text, "New project", 15.0f, true);

        const float field_y = y + kCardPad + 32.0f;
        const float button_w = 112.0f;
        const float field_h = 44.0f;
        const float field_w = col_w - 2.0f * kCardPad - button_w - 10.0f;

        ImGui::SetCursorScreenPos(ImVec2(x + kCardPad, field_y));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(14.0f, (field_h - 16.0f) * 0.5f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
        ImGui::PushStyleColor(ImGuiCol_FrameBg, ImGui::ColorConvertU32ToFloat4(t.panel));
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImGui::ColorConvertU32ToFloat4(t.panel));
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImGui::ColorConvertU32ToFloat4(t.panel));
        ImGui::PushStyleColor(ImGuiCol_Border, ImGui::ColorConvertU32ToFloat4(t.border));
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(t.text));
        ImGui::PushStyleColor(ImGuiCol_TextDisabled, ImGui::ColorConvertU32ToFloat4(t.faint));
        ui::push_font(ui::regular(), 16.0f);
        ImGui::SetNextItemWidth(field_w);
        if (focus_input_) {
            ImGui::SetKeyboardFocusHere();
            focus_input_ = false;
        }
        const bool entered = ImGui::InputTextWithHint("##project_name", "My simulation", name_.data(), name_.capacity() + 1,
                                                      ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue,
                                                      resize_callback, &name_);
        if (ImGui::IsItemEdited()) error_.clear();
        ui::pop_font();
        ImGui::PopStyleColor(6);
        ImGui::PopStyleVar(3);

        const bool can_create = !project_folder_name(name_).empty();
        const ImVec2 b0(x + col_w - kCardPad - button_w, field_y);
        const ImVec2 b1(b0.x + button_w, b0.y + field_h);
        ImGui::SetCursorScreenPos(b0);
        const bool clicked = ImGui::InvisibleButton("##create", ImVec2(button_w, field_h));
        const bool hovered = ImGui::IsItemHovered();
        ImU32 bg = can_create ? t.send_active : t.send_idle;
        if (can_create && hovered) bg = IM_COL32(63, 63, 70, 255);
        dl->AddRectFilled(b0, b1, bg, 10.0f);
        const std::string label = "Create";
        draw_text(dl, ImVec2(b0.x + (button_w - text_width(label, 15.0f, true)) * 0.5f, b0.y + (field_h - 18.0f) * 0.5f),
                  IM_COL32(255, 255, 255, 255), label, 15.0f, true);
        if ((clicked || entered) && can_create) {
            chosen = create();
            if (!chosen) focus_input_ = true;
        } else if (entered) {
            focus_input_ = true;
        }

        float info_y = field_y + field_h + 12.0f;
        if (!error_.empty()) {
            draw_text(dl, ImVec2(x + kCardPad, info_y), t.error_text, fit_text(error_, 13.0f, col_w - 2.0f * kCardPad), 13.0f);
            info_y += 26.0f;
        }
        const std::string folder_name = project_folder_name(name_);
        const std::string where = "Saved in " + display_path(folder_name.empty() ? root_ : root_ / folder_name);
        draw_text(dl, ImVec2(x + kCardPad, info_y), t.faint, fit_text(where, 13.0f, col_w - 2.0f * kCardPad), 13.0f);
        y += card_h + 32.0f;
    }

    // Projects made before.
    {
        const std::string heading = "Recent projects";
        draw_text(dl, ImVec2(x, y), t.text, heading, 15.0f, true);
        if (!projects_.empty()) {
            const std::string count = std::to_string(projects_.size());
            draw_text(dl, ImVec2(x + text_width(heading, 15.0f, true) + 8.0f, y), t.faint, count, 15.0f);
        }
        y += 30.0f;
        const float bottom = pos.y + size.y - 32.0f;
        if (projects_.empty()) {
            const float h = 84.0f;
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + col_w, y + h), t.panel, 16.0f);
            dl->AddRect(ImVec2(x, y), ImVec2(x + col_w, y + h), t.border, 16.0f);
            const std::string empty = "No projects yet. Name one above to start.";
            draw_text(dl, ImVec2(x + (col_w - text_width(empty, 14.0f)) * 0.5f, y + (h - 17.0f) * 0.5f), t.muted, empty, 14.0f);
        } else {
            const float list_h = std::max(kRowHeight, std::min(bottom - y, kRowHeight * static_cast<float>(projects_.size()) + 8.0f));
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + col_w, y + list_h), t.panel, 16.0f);
            dl->AddRect(ImVec2(x, y), ImVec2(x + col_w, y + list_h), t.border, 16.0f);
            ImGui::SetCursorScreenPos(ImVec2(x, y + 4.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
            ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32(0, 0, 0, 0));
            ImGui::BeginChild("##projects", ImVec2(col_w, list_h - 8.0f), ImGuiChildFlags_None, ImGuiWindowFlags_NoSavedSettings);
            ImDrawList* ldl = ImGui::GetWindowDrawList();
            const std::int64_t now_s = epoch_seconds();
            for (std::size_t i = 0; i < projects_.size(); ++i) {
                const ProjectInfo& p = projects_[i];
                const ImVec2 r0 = ImGui::GetCursorScreenPos();
                const float w = ImGui::GetContentRegionAvail().x;
                const ImVec2 a(r0.x + 6.0f, r0.y + 2.0f), b(r0.x + w - 6.0f, r0.y + kRowHeight - 2.0f);
                if (confirm_delete_ == static_cast<int>(i)) {
                    // "Delete?" in place of the row.
                    const bool in_root = project_in_root(root_, p.folder);
                    ldl->AddRectFilled(a, b, t.error_bg, 12.0f);
                    const std::string q = in_root ? "Delete \"" + p.name + "\" and all its files?" : "Remove \"" + p.name + "\" from the list?";
                    const std::string sub = in_root ? "This cannot be undone." : "Its files stay where they are.";
                    const float bw = 84.0f, bh = 32.0f;
                    const float bx = b.x - 12.0f - bw * 2.0f - 8.0f;
                    draw_text(ldl, ImVec2(a.x + 16.0f, r0.y + 13.0f), t.error_text, fit_text(q, 15.0f, bx - a.x - 28.0f, true), 15.0f, true);
                    draw_text(ldl, ImVec2(a.x + 16.0f, r0.y + 34.0f), t.muted, sub, 13.0f);
                    ImGui::PushID(static_cast<int>(i));
                    ImGui::SetCursorScreenPos(ImVec2(bx, r0.y + (kRowHeight - bh) * 0.5f));
                    const bool del = ImGui::InvisibleButton("##del", ImVec2(bw, bh));
                    const bool del_hover = ImGui::IsItemHovered();
                    ImGui::SameLine(0.0f, 8.0f);
                    const bool cancel = ImGui::InvisibleButton("##cancel", ImVec2(bw, bh));
                    const bool cancel_hover = ImGui::IsItemHovered();
                    ImGui::PopID();
                    const float by = r0.y + (kRowHeight - bh) * 0.5f;
                    ldl->AddRectFilled(ImVec2(bx, by), ImVec2(bx + bw, by + bh), del_hover ? IM_COL32(185, 28, 28, 255) : t.error_text, 16.0f);
                    draw_text(ldl, ImVec2(bx + (bw - text_width(in_root ? "Delete" : "Remove", 14.0f, true)) * 0.5f, by + 7.0f),
                              IM_COL32(255, 255, 255, 255), in_root ? "Delete" : "Remove", 14.0f, true);
                    ldl->AddRectFilled(ImVec2(bx + bw + 8.0f, by), ImVec2(bx + 2.0f * bw + 8.0f, by + bh), cancel_hover ? t.hover : t.panel, 16.0f);
                    ldl->AddRect(ImVec2(bx + bw + 8.0f, by), ImVec2(bx + 2.0f * bw + 8.0f, by + bh), t.border, 16.0f);
                    draw_text(ldl, ImVec2(bx + bw + 8.0f + (bw - text_width("Cancel", 14.0f, true)) * 0.5f, by + 7.0f), t.text, "Cancel", 14.0f, true);
                    // Leave the cursor below the row with an item: a cursor set at the end of a window with
                    // nothing submitted after it trips an ImGui assertion (the crash on the last row).
                    ImGui::SetCursorScreenPos(r0);
                    ImGui::Dummy(ImVec2(w, kRowHeight));
                    if (del) {
                        std::string why;
                        if (!delete_project(root_, p.folder, &why)) error_ = why;
                        confirm_delete_ = -1;
                        listed_at_ = -1.0;
                        projects_ = list_projects(root_);
                        break;  // the list changed
                    }
                    if (cancel) confirm_delete_ = -1;
                    if (i + 1 < projects_.size()) {
                        ldl->AddLine(ImVec2(a.x + 62.0f, r0.y + kRowHeight - 0.5f), ImVec2(b.x - 16.0f, r0.y + kRowHeight - 0.5f), t.border);
                    }
                    continue;
                }
                ImGui::PushID(static_cast<int>(i));
                // The trash button goes first: of two overlapping items ImGui gives the hover to the first
                // one submitted, so a click on the trash does not also open the project.
                const float tb = 30.0f;
                const ImVec2 t0(b.x - 12.0f - tb, r0.y + (kRowHeight - tb) * 0.5f);
                ImGui::SetCursorScreenPos(t0);
                if (ImGui::InvisibleButton("##trash", ImVec2(tb, tb))) confirm_delete_ = static_cast<int>(i);
                const bool trash_hover = ImGui::IsItemHovered();
                ImGui::SetCursorScreenPos(r0);
                if (ImGui::InvisibleButton("##row", ImVec2(w, kRowHeight)) && confirm_delete_ != static_cast<int>(i)) chosen = p.folder;
                const bool hovered = ImGui::IsItemHovered() || trash_hover;
                ImGui::PopID();
                if (hovered) {
                    ldl->AddRectFilled(a, b, t.hover, 12.0f);
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                }
                ldl->AddRectFilled(ImVec2(a.x + 12.0f, r0.y + 14.0f), ImVec2(a.x + 48.0f, r0.y + 50.0f), t.bubble, 10.0f);
                ui::draw_icon(ldl, ui::Icon::Game, ImVec2(a.x + 30.0f, r0.y + 32.0f), 18.0f, t.muted, 1.5f);
                const std::string when = p.opened > 0 ? ui::time_ago(now_s - p.opened) : "";
                const float when_w = text_width(when, 13.0f);
                const float text_x = a.x + 62.0f;
                const float text_w = b.x - 16.0f - 40.0f - when_w - 16.0f - text_x;
                draw_text(ldl, ImVec2(text_x, r0.y + 13.0f), t.text, fit_text(p.name, 15.0f, text_w, true), 15.0f, true);
                draw_text(ldl, ImVec2(text_x, r0.y + 34.0f), t.muted, fit_text(display_path(p.folder), 13.0f, text_w), 13.0f);
                draw_text(ldl, ImVec2(b.x - 16.0f - 40.0f - when_w, r0.y + 23.0f), t.faint, when, 13.0f);
                if (hovered) {
                    if (trash_hover) ldl->AddRectFilled(t0, ImVec2(t0.x + tb, t0.y + tb), t.border, 8.0f);
                    ui::draw_icon(ldl, ui::Icon::Trash, ImVec2(t0.x + tb * 0.5f, t0.y + tb * 0.5f), 16.0f, trash_hover ? t.error_text : t.muted, 1.4f);
                }
                if (i + 1 < projects_.size()) {
                    ldl->AddLine(ImVec2(text_x, r0.y + kRowHeight - 0.5f), ImVec2(b.x - 16.0f, r0.y + kRowHeight - 0.5f), t.border);
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleColor();
            ImGui::PopStyleVar(2);
        }
    }

    ImGui::End();
    if (chosen) listed_at_ = -1.0;
    return chosen;
}

}  // namespace engine::editor
