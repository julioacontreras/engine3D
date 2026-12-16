#include "editor/GamePanel.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <span>
#include <sstream>

#include "assets/EffectFile.h"
#include "editor/EditorUi.h"
#include "editor/MarkdownView.h"
#include "editor/ParticleEditing.h"
#include "platform/Platform.h"
#include "rendering/ParticleLibrary.h"

namespace engine::editor {
namespace fs = std::filesystem;
namespace {

constexpr float kTabBarHeight = 58.0f;
constexpr float kPreviewHeader = 44.0f;  // the bar above the reference preview: its name and "Close"

bool is_text_extension(const std::string& ext) {
    static const char* kText[] = {".json", ".lua", ".md", ".txt", ".slang", ".toml", ".yml", ".yaml", ".csv", ".glsl", ".metal"};
    return std::any_of(std::begin(kText), std::end(kText), [&](const char* e) { return ext == e; });
}

void draw_label(ImDrawList* dl, ImVec2 pos, ImU32 col, const std::string& text, float size, bool bold = false) {
    ui::push_font(bold ? ui::semibold() : ui::regular(), size);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), pos, col, text.c_str());
    ui::pop_font();
}

float label_width(const std::string& text, float size, bool bold = false) {
    ui::push_font(bold ? ui::semibold() : ui::regular(), size);
    const float w = ImGui::CalcTextSize(text.c_str()).x;
    ui::pop_font();
    return w;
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

// ---- Tabs --------------------------------------------------------------------------------------

void GamePanel::draw_tabs(ImVec2 pos, float width, ToolPanelFlags& tools) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    struct TabInfo {
        Tab tab;
        const char* label;
        ui::Icon icon;
    };
    static constexpr TabInfo kTabs[] = {{Tab::Game, "Simulation", ui::Icon::Game},
                                        {Tab::Scene, "Scene", ui::Icon::Cube},
                                        {Tab::Design, "Design", ui::Icon::Document},
                                        {Tab::Code, "Code", ui::Icon::Code},
                                        {Tab::Reference, "Elements", ui::Icon::Image},
                                        {Tab::Particles, "Particles", ui::Icon::Sparkle}};
    float x = pos.x + 12.0f;
    const float y = pos.y + 10.0f, h = 38.0f;
    for (const TabInfo& ti : kTabs) {
        const float w = label_width(ti.label, 15.0f, true) + 56.0f;
        ImGui::SetCursorScreenPos(ImVec2(x, y));
        ImGui::PushID(ti.label);
        ImGui::InvisibleButton("##tab", ImVec2(w, h));
        const bool hovered = ImGui::IsItemHovered();
        if (ImGui::IsItemClicked()) tab_ = ti.tab;
        ImGui::PopID();
        const bool selected = tab_ == ti.tab;
        if (selected) {
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), t.selected, 12.0f);
        } else if (hovered) {
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), t.hover, 12.0f);
        }
        const ImU32 col = selected ? t.text : t.muted;
        ui::draw_icon(dl, ti.icon, ImVec2(x + 22.0f, y + h * 0.5f), 18.0f, col, 1.5f);
        draw_label(dl, ImVec2(x + 40.0f, y + 9.0f), col, ti.label, 15.0f, true);
        x += w + 6.0f;
    }

    // Panels menu on the right.
    ImGui::SetCursorScreenPos(ImVec2(pos.x + width - 12.0f - 38.0f, y));
    if (ui::icon_button("##view", ui::Icon::Menu, 38.0f, 18.0f, t.muted, 12.0f)) ImGui::OpenPopup("##view_popup");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Panels");
    ImGui::SetNextWindowPos(ImVec2(pos.x + width - 12.0f, y + h + 4.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    if (ImGui::BeginPopup("##view_popup")) {
        ui::push_font(ui::semibold(), 13.0f);
        ImGui::TextDisabled("Panels");
        ui::pop_font();
        ImGui::Checkbox("Scene hierarchy", &tools.hierarchy);
        ImGui::Checkbox("Inspector", &tools.inspector);
        ImGui::Checkbox("Console", &tools.console);
        ImGui::Checkbox("Performance", &tools.performance);
        ImGui::Checkbox("Debug views", &tools.debug);
        ImGui::Separator();
        if (ImGui::MenuItem("Projects...")) tools.open_projects = true;
        ImGui::EndPopup();
    }
}

GamePanel::Result GamePanel::draw(ImVec2 pos, ImVec2 size, double now, ToolPanelFlags& tools) {
    const ui::Theme& t = ui::theme();
    Result result;
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                             ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::SetNextWindowPos(pos);
    // In the Scene tab this window covers only the tab bar: the scene editor's window is below it
    // in ImGui's order (both are NoBringToFrontOnFocus, created at the back), and would get no clicks.
    ImGui::SetNextWindowSize(tab_ == Tab::Scene ? ImVec2(size.x, kTabBarHeight + 1.0f) : size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("##game_panel", nullptr, flags);
    ImGui::PopStyleVar();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 end(pos.x + size.x, pos.y + size.y);
    if (tab_ == Tab::Game && empty_scene_) {
        // An empty project: a blank canvas until the scene has something in it.
        dl->AddRectFilled(pos, end, t.panel, 16.0f);
        const std::string title = "Empty project";
        const std::string hint = "Describe your simulation in the chat; it appears here as Claude builds it.";
        const float cy = pos.y + kTabBarHeight + (size.y - kTabBarHeight) * 0.5f;
        draw_label(dl, ImVec2(pos.x + (size.x - label_width(title, 18.0f, true)) * 0.5f, cy - 26.0f), t.text, title, 18.0f, true);
        draw_label(dl, ImVec2(pos.x + (size.x - label_width(hint, 14.0f)) * 0.5f, cy + 4.0f), t.muted, hint, 14.0f);
    } else if (tab_ == Tab::Game) {
        // The header is painted; the game shows through below it, with rounded bottom corners.
        dl->AddRectFilled(pos, ImVec2(end.x, pos.y + kTabBarHeight + 1.0f), t.panel, 16.0f, ImDrawFlags_RoundCornersTop);
        result.game_visible = true;
        result.game_pos = ImVec2(pos.x, pos.y + kTabBarHeight);
        result.game_size = ImVec2(size.x, size.y - kTabBarHeight);
        ui::corner_masks(dl, result.game_pos, ImVec2(end.x, end.y), 16.0f, t.background, false, true);
    } else if (tab_ == Tab::Scene) {
        // The header is painted here; the scene editor draws the rest (and the game shows through its view).
        dl->AddRectFilled(pos, ImVec2(end.x, pos.y + kTabBarHeight + 1.0f), t.panel, 16.0f, ImDrawFlags_RoundCornersTop);
        result.scene_tab = true;
        result.content_pos = ImVec2(pos.x, pos.y + kTabBarHeight);
        result.content_size = ImVec2(size.x, size.y - kTabBarHeight);
    } else if (preview_open_ && tab_ == preview_tab_) {
        // The panel around the preview area; the game shows through the area itself.
        ImVec2 pmn, pmx;
        preview_rect(pos, size, pmn, pmx);
        dl->AddRectFilled(pos, ImVec2(end.x, pmn.y), t.panel, 16.0f, ImDrawFlags_RoundCornersTop);
        dl->AddRectFilled(ImVec2(pos.x, pmn.y), ImVec2(pmn.x, end.y), t.panel, 16.0f, ImDrawFlags_RoundCornersBottomLeft);
        dl->AddRectFilled(ImVec2(pmx.x, pmn.y), end, t.panel, 16.0f, ImDrawFlags_RoundCornersBottomRight);
        dl->AddRectFilled(ImVec2(pmn.x, pmx.y), ImVec2(pmx.x, end.y), t.panel);
        ui::corner_masks(dl, pmn, pmx, 12.0f, t.panel, true, true);
        result.game_visible = true;
        result.game_pos = pmn;
        result.game_size = ImVec2(pmx.x - pmn.x, pmx.y - pmn.y);
    } else {
        dl->AddRectFilled(pos, end, t.panel, 16.0f);
    }
    draw_tabs(pos, size.x, tools);
    if (preview_open_ && tab_ != preview_tab_) {
        // Leaving the tab closes the preview: the game goes back to its own scene.
        preview_open_ = false;
        pending_end_ = true;
    }
    if (tab_ == Tab::Design) draw_design(ImVec2(pos.x, pos.y + kTabBarHeight), ImVec2(size.x, size.y - kTabBarHeight), now);
    if (tab_ == Tab::Code) draw_code(ImVec2(pos.x, pos.y + kTabBarHeight), ImVec2(size.x, size.y - kTabBarHeight), now);
    if (tab_ == Tab::Reference) {
        const float h = draw_preview(pos, size, now);
        draw_references(ImVec2(pos.x, pos.y + kTabBarHeight), ImVec2(size.x, h), now);
    }
    if (tab_ == Tab::Particles) draw_particles(pos, size, now, result);
    ImGui::End();
    if (sketch_.draw() == SketchWindow::Result::Saved) finish_sketch(now);
    draw_image_viewer();
    // The particle editor saves (and follows its file on disk) whichever tab is shown.
    if (!particles_.update(now).saved_as.empty()) effects_checked_ = -10.0;
    if (!pending_view_.empty()) {
        result.view_scene = std::move(pending_view_);
        pending_view_.clear();
    } else if (pending_end_) {
        result.end_preview = true;
    }
    pending_end_ = false;
    return result;
}

// ---- Design --------------------------------------------------------------------------------------

void GamePanel::refresh_design(double now) {
    if (now - design_checked_ < 0.5) return;
    design_checked_ = now;
    const fs::path folder = controller_.game_folder();
    std::error_code ec;
    fs::path found;
    for (const char* name : {"design.md", "DESIGN.md", "docs/design.md", "Design.md", "GDD.md"}) {
        if (fs::is_regular_file(folder / name, ec)) {
            found = folder / name;
            break;
        }
    }
    design_exists_ = !found.empty();
    if (!design_exists_) {
        design_file_.clear();
        design_blocks_.clear();
        if (!design_dirty_ && !design_active_) design_text_.clear();
        return;
    }
    const fs::file_time_type time = fs::last_write_time(found, ec);
    if (found == design_file_ && time == design_time_) return;
    design_file_ = found;
    design_time_ = time;
    std::ifstream in(found);
    std::stringstream ss;
    ss << in.rdbuf();
    design_blocks_ = parse_markdown(ss.str());
    // Changes on disk (Claude writing) replace the textarea's text unless the user is typing in it.
    if (!design_dirty_ && !design_active_) design_text_ = ss.str();
}

void GamePanel::save_design(double now) {
    if (!design_dirty_) return;
    const fs::path path = design_file_.empty() ? controller_.game_folder() / "design.md" : design_file_;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return;  // stays dirty: retried on the next save
    out << design_text_;
    out.close();
    std::error_code ec;
    design_dirty_ = false;
    design_file_ = path;
    design_time_ = fs::last_write_time(path, ec);
    design_exists_ = true;
    design_blocks_ = parse_markdown(design_text_);
    design_checked_ = now;
}

void GamePanel::draw_design(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    refresh_design(now);
    ImDrawList* panel_dl = ImGui::GetWindowDrawList();

    // Preview | Markdown switch, top right.
    constexpr float kBarHeight = 44.0f;
    {
        static constexpr const char* kModes[] = {"Preview", "Markdown"};
        float w[2];
        for (int i = 0; i < 2; ++i) w[i] = label_width(kModes[i], 13.0f, true) + 24.0f;
        const float h = 30.0f;
        float x = pos.x + size.x - 16.0f - (w[0] + w[1] + 4.0f);
        const float y = pos.y + 4.0f;
        panel_dl->AddRectFilled(ImVec2(x - 2.0f, y - 2.0f), ImVec2(x + w[0] + w[1] + 6.0f, y + h + 2.0f), t.bubble, 10.0f);
        for (int i = 0; i < 2; ++i) {
            const bool selected = (i == 1) == (design_editing_ || !design_exists_);
            ImGui::SetCursorScreenPos(ImVec2(x, y));
            ImGui::PushID(kModes[i]);
            ImGui::InvisibleButton("##design_mode", ImVec2(w[i], h));
            const bool hovered = ImGui::IsItemHovered();
            if (ImGui::IsItemClicked() && !selected) {
                design_editing_ = i == 1;
            }
            ImGui::PopID();
            if (selected) {
                panel_dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w[i], y + h), t.panel, 8.0f);
            } else if (hovered) {
                panel_dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w[i], y + h), t.hover, 8.0f);
            }
            draw_label(panel_dl, ImVec2(x + 12.0f, y + 7.0f), selected ? t.text : t.muted, kModes[i], 13.0f, true);
            x += w[i] + 4.0f;
        }
        if ((design_editing_ || !design_exists_) && design_dirty_) {
            const std::string note = "Unsaved";
            draw_label(panel_dl, ImVec2(pos.x + size.x - 16.0f - (w[0] + w[1] + 4.0f) - label_width(note, 13.0f) - 14.0f, y + 7.0f),
                       t.faint, note, 13.0f);
        }
    }
    pos.y += kBarHeight;
    size.y -= kBarHeight;

    // With no design file yet the tab opens on the textarea, so there is somewhere to write it.
    const bool editing = design_editing_ || !design_exists_;
    if (editing) {
        // Plain markdown: the raw text of the design file. "Create" (or "Save") writes it to disk.
        const float width = std::min(size.x - 48.0f, 860.0f);
        const ImVec2 at(pos.x + (size.x - width) * 0.5f, pos.y);
        constexpr float kButtonRow = 56.0f;
        const ImVec2 box(width, size.y - 16.0f - kButtonRow);
        panel_dl->AddRectFilled(at, ImVec2(at.x + box.x, at.y + box.y), t.code_bg, 12.0f);
        ImGui::SetCursorScreenPos(ImVec2(at.x + 6.0f, at.y + 6.0f));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_Text, t.text);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.0f, 10.0f));
        ui::push_font(ui::regular(), 15.0f);
        if (ImGui::InputTextMultiline("##design_md", design_text_.data(), design_text_.capacity() + 1,
                                      ImVec2(box.x - 12.0f, box.y - 12.0f),
                                      ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_AllowTabInput |
                                          ImGuiInputTextFlags_WordWrap,
                                      resize_callback, &design_text_)) {
            design_dirty_ = true;
        }
        design_active_ = ImGui::IsItemActive();
        if (design_text_.empty() && !design_active_) {
            panel_dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(at.x + 18.0f, at.y + 16.0f), t.faint,
                              "Paste or write the design document in plain markdown");
        }
        ui::pop_font();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);

        // Buttons: Create (Save once the file exists), and asking Claude when there is nothing yet.
        float bx = at.x;
        const float by = at.y + box.y + 12.0f, bh = 34.0f;
        auto button = [&](const char* id, const std::string& label, bool enabled, bool primary) {
            const float bw = label_width(label, 14.0f, true) + 32.0f;
            ImGui::SetCursorScreenPos(ImVec2(bx, by));
            ImGui::InvisibleButton(id, ImVec2(bw, bh));
            const bool hovered = enabled && ImGui::IsItemHovered();
            const bool clicked = enabled && ImGui::IsItemClicked();
            ImU32 bg = primary ? (hovered ? t.send_active : IM_COL32(60, 60, 66, 255)) : (hovered ? t.selected : t.bubble);
            if (!enabled) bg = primary ? t.send_idle : t.bubble;
            const ImU32 fg = primary ? IM_COL32(255, 255, 255, 255) : (enabled ? t.text : t.faint);
            panel_dl->AddRectFilled(ImVec2(bx, by), ImVec2(bx + bw, by + bh), bg, 17.0f);
            draw_label(panel_dl, ImVec2(bx + 16.0f, by + 8.0f), fg, label, 14.0f, true);
            bx += bw + 8.0f;
            return clicked;
        };
        const bool has_text = design_text_.find_first_not_of(" \t\r\n") != std::string::npos;
        if (!design_exists_) {
            if (button("##create_design", "Create", has_text, true)) {
                design_dirty_ = true;
                save_design(now);
                if (design_exists_) design_editing_ = false;  // show the created document
            }
            const bool can_ask = controller_.claude_available() && !controller_.chat().running();
            if (button("##write_design", "Ask Claude to write it", can_ask, false)) {
                controller_.send("Write design.md for this simulation: what it is, how it plays, what exists now and what could come next. "
                                 "Keep it short and plain.",
                                 {}, now);
            }
        } else {
            if (button("##save_design", "Save", design_dirty_, true)) save_design(now);
            if (button("##revert_design", "Discard changes", design_dirty_, false)) {
                design_dirty_ = false;
                design_time_ = {};  // reload from disk on the next refresh
                design_checked_ = -10.0;
            }
        }
        return;
    }
    design_active_ = false;

    ImGui::SetCursorScreenPos(pos);
    ImGui::BeginChild("##design", size, 0, ImGuiWindowFlags_NoBackground);
    const float width = std::min(size.x - 80.0f, 760.0f);
    const ImVec2 origin(ImGui::GetCursorScreenPos().x + std::max((size.x - width) * 0.5f, 24.0f), ImGui::GetCursorScreenPos().y + 8.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    MarkdownStyle style = default_markdown_style();
    style.size = 16.0f;
    const float used = layout_markdown(design_blocks_, origin, width, style, true, nullptr, dl->GetClipRectMin().y - 50.0f,
                                       dl->GetClipRectMax().y + 50.0f);
    ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + used + 24.0f));
    ImGui::Dummy(ImVec2(1.0f, 1.0f));
    ImGui::EndChild();
}

// ---- Code -----------------------------------------------------------------------------------------

void GamePanel::refresh_tree(double now) {
    if (now - tree_checked_ < 1.0) return;
    tree_checked_ = now;
    const fs::path root = controller_.game_folder();
    tree_.clear();
    std::size_t budget = 600;
    std::error_code ec;
    // Depth-first: folders first, then files, each sorted by name.
    struct Walker {
        std::vector<TreeEntry>& out;
        const fs::path& root;
        const std::set<std::string>& collapsed;
        std::size_t& budget;
        std::size_t hidden_binary = 0;
        void walk(const fs::path& dir, int depth) {
            std::vector<fs::directory_entry> dirs, files;
            std::error_code ec2;
            for (const fs::directory_entry& e : fs::directory_iterator(dir, ec2)) {
                const std::string name = e.path().filename().string();
                if (name.empty() || name[0] == '.') continue;
                (e.is_directory(ec2) ? dirs : files).push_back(e);
            }
            // The game's own files come first at the top level; heavy asset folders last.
            auto rank = [&](const fs::directory_entry& e) {
                if (depth != 0) return 0;
                static const char* kFirst[] = {"scripts", "scenes", "effects", "animations", "main.json", "design.md", "CLAUDE.md"};
                const std::string n = e.path().filename().string();
                for (int i = 0; i < 7; ++i) {
                    if (n == kFirst[i]) return i;
                }
                return n == "assets" || n == "baked" ? 100 : 50;
            };
            auto by_name = [&](const fs::directory_entry& a, const fs::directory_entry& b) {
                const int ra = rank(a), rb = rank(b);
                return ra != rb ? ra < rb : a.path().filename() < b.path().filename();
            };
            std::sort(dirs.begin(), dirs.end(), by_name);
            std::sort(files.begin(), files.end(), by_name);
            for (const fs::directory_entry& e : dirs) {
                if (budget == 0) return;
                --budget;
                TreeEntry te;
                te.rel = e.path().lexically_relative(root).generic_string();
                te.name = e.path().filename().string();
                te.depth = depth;
                te.dir = true;
                out.push_back(te);
                if (!collapsed.contains(te.rel) && depth < 5) walk(e.path(), depth + 1);
            }
            for (const fs::directory_entry& e : files) {
                if (budget == 0) return;
                --budget;
                TreeEntry te;
                te.rel = e.path().lexically_relative(root).generic_string();
                te.name = e.path().filename().string();
                te.depth = depth;
                std::string ext = e.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                te.text = is_text_extension(ext);
                if (!te.text) {
                    ++hidden_binary;
                    continue;  // images, models, audio, baked data: not listed
                }
                out.push_back(te);
            }
        }
    };
    // Heavy asset folders start collapsed.
    if (!tree_initialised_) {
        tree_initialised_ = true;
        for (const char* d : {"assets", "baked"}) collapsed_.insert(d);
    }
    Walker{tree_, root, collapsed_, budget}.walk(root, 0);
    (void)ec;
}

void GamePanel::refresh_file(double now) {
    if (selected_.empty() || now - file_checked_ < 0.4) return;
    file_checked_ = now;
    const fs::path file = controller_.game_folder() / selected_;
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) {
        file_lines_.clear();
        file_note_ = "This file no longer exists.";
        return;
    }
    const fs::file_time_type time = fs::last_write_time(file, ec);
    if (time == file_time_ && !file_lines_.empty()) return;
    file_time_ = time;
    file_note_.clear();
    if (fs::file_size(file, ec) > 600 * 1024) {
        file_lines_.clear();
        file_note_ = "This file is too large to show here.";
        return;
    }
    std::ifstream in(file);
    file_lines_.clear();
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        for (std::size_t p; (p = line.find('\t')) != std::string::npos;) line.replace(p, 1, "    ");
        file_lines_.push_back(line);
    }
}

void GamePanel::draw_code(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    refresh_tree(now);
    refresh_file(now);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float tree_w = std::min(260.0f, size.x * 0.35f);
    dl->AddLine(ImVec2(pos.x + tree_w, pos.y), ImVec2(pos.x + tree_w, pos.y + size.y - 12.0f), t.border, 1.0f);

    // Tree.
    ImGui::SetCursorScreenPos(ImVec2(pos.x + 8.0f, pos.y));
    ImGui::BeginChild("##tree", ImVec2(tree_w - 12.0f, size.y - 8.0f), 0, ImGuiWindowFlags_NoBackground);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    float y = 0.0f;
    const float row = 28.0f;
    std::string toggle;
    for (std::size_t i = 0; i < tree_.size(); ++i) {
        const TreeEntry& e = tree_[i];
        const float indent = 8.0f + static_cast<float>(e.depth) * 16.0f;
        ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + y));
        ImGui::PushID(static_cast<int>(i));
        ImGui::InvisibleButton("##row", ImVec2(tree_w - 20.0f, row));
        const bool hovered = ImGui::IsItemHovered();
        const bool clicked = ImGui::IsItemClicked();
        ImGui::PopID();
        const bool selected = !e.dir && e.rel == selected_;
        if (selected) {
            dl->AddRectFilled(ImVec2(origin.x, origin.y + y), ImVec2(origin.x + tree_w - 20.0f, origin.y + y + row), t.selected, 8.0f);
        } else if (hovered) {
            dl->AddRectFilled(ImVec2(origin.x, origin.y + y), ImVec2(origin.x + tree_w - 20.0f, origin.y + y + row), t.hover, 8.0f);
        }
        const ImVec2 icon_at(origin.x + indent + 8.0f, origin.y + y + row * 0.5f);
        const bool collapsed = collapsed_.contains(e.rel);
        if (e.dir) {
            ui::draw_icon(dl, collapsed ? ui::Icon::ChevronRight : ui::Icon::ChevronDown, ImVec2(icon_at.x - 1.0f, icon_at.y), 10.0f, t.muted, 1.4f);
            ui::draw_icon(dl, ui::Icon::Folder, ImVec2(icon_at.x + 18.0f, icon_at.y), 14.0f, t.muted, 1.3f);
        } else {
            ui::draw_icon(dl, ui::Icon::File, ImVec2(icon_at.x + 18.0f, icon_at.y), 13.0f, e.text ? t.muted : t.faint, 1.3f);
        }
        draw_label(dl, ImVec2(origin.x + indent + 34.0f, origin.y + y + 5.0f), e.text || e.dir ? t.text : t.faint, e.name, 14.0f);
        if (clicked) {
            if (e.dir) {
                toggle = e.rel;
            } else if (e.text) {
                selected_ = e.rel;
                file_widest_ = 0.0f;
                file_lines_.clear();
                file_checked_ = -10.0;
            }
        }
        y += row;
    }
    ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + y + 8.0f));
    ImGui::Dummy(ImVec2(1.0f, 1.0f));
    ImGui::EndChild();
    if (!toggle.empty()) {
        if (!collapsed_.erase(toggle)) collapsed_.insert(toggle);
        tree_checked_ = -10.0;
    }

    // File viewer.
    const ImVec2 vpos(pos.x + tree_w + 8.0f, pos.y);
    const ImVec2 vsize(size.x - tree_w - 16.0f, size.y - 8.0f);
    ImGui::SetCursorScreenPos(vpos);
    ImGui::BeginChild("##file", vsize, 0, ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_HorizontalScrollbar);
    if (selected_.empty()) {
        draw_label(dl, ImVec2(vpos.x + 16.0f, vpos.y + 8.0f), t.muted, "Pick a file on the left. It updates while Claude Code edits it.", 14.0f);
    } else if (!file_note_.empty()) {
        draw_label(dl, ImVec2(vpos.x + 16.0f, vpos.y + 8.0f), t.muted, file_note_, 14.0f);
    } else {
        ui::push_font(ui::regular(), 13.0f);
        const float lh = std::round(13.0f * 1.6f);
        const float gutter = 44.0f;
        const ImVec2 start = ImGui::GetCursorScreenPos();
        const int count = static_cast<int>(file_lines_.size());
        const int first = std::max(0, static_cast<int>(ImGui::GetScrollY() / lh) - 1);
        const int last = std::min(count, first + static_cast<int>(vsize.y / lh) + 4);
        for (int i = first; i < last; ++i) {
            const std::string& line = file_lines_[static_cast<std::size_t>(i)];
            const float ly = start.y + static_cast<float>(i) * lh;
            const std::string num = std::to_string(i + 1);
            dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(start.x + gutter - 10.0f - ImGui::CalcTextSize(num.c_str()).x, ly), t.faint, num.c_str());
            dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(start.x + gutter + 6.0f, ly), t.text, line.c_str());
            file_widest_ = std::max(file_widest_, ImGui::CalcTextSize(line.c_str()).x);
        }
        ImGui::SetCursorScreenPos(ImVec2(start.x, start.y + static_cast<float>(count) * lh + 12.0f));
        ImGui::Dummy(ImVec2(gutter + file_widest_ + 24.0f, 1.0f));
        ui::pop_font();
    }
    ImGui::EndChild();
}

void GamePanel::open_code_file(const std::string& rel) {
    tab_ = Tab::Code;
    selected_ = rel;
    file_widest_ = 0.0f;
    file_lines_.clear();
    file_checked_ = -10.0;
    // Unfold the folders on the way to it.
    for (fs::path p = fs::path(rel).parent_path(); !p.empty(); p = p.parent_path()) collapsed_.erase(p.generic_string());
    tree_checked_ = -10.0;
}

// ---- Reference ------------------------------------------------------------------------------------

void GamePanel::refresh_references(double now) {
    std::error_code ec;
    if (!refs_loaded_) {
        refs_loaded_ = true;
        refs_.load(controller_.game_folder());
        refs_time_ = fs::last_write_time(refs_.file(), ec);
        refs_checked_ = now;
    }
    // Files picked in the system dialog: copied in on the UI thread.
    {
        std::lock_guard<std::mutex> lock(uploads_->mutex);
        for (auto& [row, paths] : uploads_->items) {
            for (const std::string& p : paths) {
                const std::string err = refs_.add_image(row, p);
                if (!err.empty()) refs_error_ = fs::path(p).filename().string() + ": " + err;
                else refs_dirty_ = true;
            }
        }
        uploads_->items.clear();
    }
    if (refs_dirty_ && now - refs_edited_ > 0.6) {
        if (refs_.save()) {
            refs_dirty_ = false;
            refs_time_ = fs::last_write_time(refs_.file(), ec);
        } else {
            refs_error_ = "Could not save assets.json.";
            refs_edited_ = now;  // retried later
        }
    }
    // Which preview scenes exist (Claude writes them after "Create").
    if (now - refs_built_checked_ > 0.5 || refs_built_.size() != refs_.rows().size()) {
        refs_built_checked_ = now;
        refs_built_.assign(refs_.rows().size(), 0);
        for (std::size_t i = 0; i < refs_.rows().size(); ++i) {
            refs_built_[i] = fs::is_regular_file(refs_.game_folder() / reference_preview_scene(refs_.rows()[i], i), ec) ? 1 : 0;
        }
    }
    // Changes made on disk (by Claude) are picked up while nothing is waiting to be saved.
    if (!refs_dirty_ && now - refs_checked_ > 1.0 && !ImGui::IsAnyItemActive()) {
        refs_checked_ = now;
        const fs::file_time_type time = fs::last_write_time(refs_.file(), ec);
        if (!ec && time != refs_time_) {
            refs_time_ = time;
            refs_.load(controller_.game_folder());
        }
    }
}

void GamePanel::preview_rect(ImVec2 pos, ImVec2 size, ImVec2& mn, ImVec2& mx) const {
    const float content = size.y - kTabBarHeight;
    // Elements: about half the tab, leaving the table at least 140 points. Particles: a smaller
    // viewer, leaving the editor at least 300.
    const bool particles = tab_ == Tab::Particles;
    float h = std::max(content * (particles ? 0.4f : 0.55f), std::min(240.0f, content * 0.6f));
    h = std::max(std::min(h, content - kPreviewHeader - (particles ? 300.0f : 140.0f)), 80.0f);
    mx = ImVec2(pos.x + size.x - 16.0f, pos.y + size.y - 16.0f);
    mn = ImVec2(pos.x + 16.0f, mx.y - h);
}

float GamePanel::draw_preview(ImVec2 pos, ImVec2 size, double now) {
    const float content = size.y - kTabBarHeight;
    if (!preview_open_ || preview_tab_ != tab_) return content;
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 pmn, pmx;
    preview_rect(pos, size, pmn, pmx);
    draw_preview_header(ImVec2(pos.x, pmn.y - kPreviewHeader), size.x, now);
    if (preview_open_) {
        // Until the preview scene runs, the old one would show: cover it with a note.
        const bool shown = session_scene_ == preview_scene_ && !session_loading_;
        if (!shown) {
            std::string note = "Loading " + preview_scene_ + "...";
            if (!session_loading_ && now - preview_requested_ > 1.0) note = "Could not open " + preview_scene_ + " (see the console).";
            dl->AddRectFilled(pmn, pmx, t.code_bg, 12.0f);
            draw_label(dl, ImVec2(pmn.x + (pmx.x - pmn.x - label_width(note, 14.0f)) * 0.5f, (pmn.y + pmx.y) * 0.5f - 9.0f),
                       t.muted, note, 14.0f);
        }
    }
    return pmn.y - kPreviewHeader - (pos.y + kTabBarHeight);
}

void GamePanel::open_preview(const std::string& scene, const std::string& name, double now) {
    preview_open_ = true;
    preview_tab_ = tab_;
    preview_scene_ = scene;
    preview_name_ = name;
    preview_requested_ = now;
    pending_view_ = scene;  // asked again even when shown, to reload it
}

void GamePanel::draw_preview_header(ImVec2 pos, float width, double now) {
    (void)now;
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddLine(ImVec2(pos.x + 16.0f, pos.y + 2.0f), ImVec2(pos.x + width - 16.0f, pos.y + 2.0f), t.border, 1.0f);
    const std::string kind = tab_ == Tab::Particles ? "Viewer" : "Preview";
    const std::string title = preview_name_.empty() ? kind : kind + ": " + preview_name_;
    draw_label(dl, ImVec2(pos.x + 24.0f, pos.y + 13.0f), t.text, title, 14.0f, true);
    draw_label(dl, ImVec2(pos.x + 24.0f + label_width(title, 14.0f, true) + 12.0f, pos.y + 13.0f), t.faint, preview_scene_, 13.0f);
    const std::string label = "Close";
    const float bw = label_width(label, 13.0f, true) + 28.0f, bh = 28.0f;
    const ImVec2 b(pos.x + width - 24.0f - bw, pos.y + 8.0f);
    ImGui::SetCursorScreenPos(b);
    ImGui::InvisibleButton("##close_preview", ImVec2(bw, bh));
    const bool hovered = ImGui::IsItemHovered();
    if (ImGui::IsItemClicked()) {
        preview_open_ = false;
        pending_end_ = true;
        if (tab_ == Tab::Particles) particles_preview_wanted_ = false;
    }
    if (hovered) ImGui::SetTooltip("Back to the simulation's own scene");
    dl->AddRectFilled(b, ImVec2(b.x + bw, b.y + bh), hovered ? t.selected : t.bubble, 14.0f);
    draw_label(dl, ImVec2(b.x + 14.0f, b.y + 6.0f), t.text, label, 13.0f, true);
}

void GamePanel::draw_references(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    refresh_references(now);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    auto& rows = refs_.rows();
    if (requested_sketch_ < rows.size()) {
        open_sketch(requested_sketch_);
        if (requested_generate_) sketch_.start_generation();
        requested_sketch_ = static_cast<std::size_t>(-1);
    }
    auto edited = [&] {
        refs_dirty_ = true;
        refs_edited_ = now;
    };

    // Header: the count and "Add row".
    const float x0 = pos.x + 24.0f;
    std::size_t resolved = 0;
    for (const ReferenceRow& r : rows) resolved += r.resolved ? 1 : 0;
    const std::string count = std::to_string(rows.size()) + (rows.size() == 1 ? " reference" : " references") + ", " +
                              std::to_string(resolved) + " resolved";
    draw_label(dl, ImVec2(x0, pos.y + 10.0f), t.muted, count, 13.0f);
    {
        const std::string label = "Add row";
        const float bw = label_width(label, 14.0f, true) + 44.0f, bh = 32.0f;
        const ImVec2 b(pos.x + size.x - 24.0f - bw, pos.y + 2.0f);
        ImGui::SetCursorScreenPos(b);
        ImGui::InvisibleButton("##add_ref_row", ImVec2(bw, bh));
        const bool hovered = ImGui::IsItemHovered();
        if (ImGui::IsItemClicked()) {
            refs_.add_row();
            edited();
        }
        dl->AddRectFilled(b, ImVec2(b.x + bw, b.y + bh), hovered ? t.send_active : IM_COL32(60, 60, 66, 255), 16.0f);
        ui::draw_icon(dl, ui::Icon::Plus, ImVec2(b.x + 18.0f, b.y + bh * 0.5f), 12.0f, IM_COL32(255, 255, 255, 255), 1.6f);
        draw_label(dl, ImVec2(b.x + 30.0f, b.y + 7.0f), IM_COL32(255, 255, 255, 255), label, 14.0f, true);
    }
    if (!refs_error_.empty()) {
        draw_label(dl, ImVec2(x0 + label_width(count, 13.0f) + 16.0f, pos.y + 10.0f), t.error_text, refs_error_, 13.0f);
    }
    constexpr float kHeader = 44.0f;
    pos.y += kHeader;
    size.y -= kHeader;

    ImGui::SetCursorScreenPos(ImVec2(pos.x + 16.0f, pos.y));
    ImGui::BeginChild("##references", ImVec2(size.x - 32.0f, size.y - 12.0f), 0, ImGuiWindowFlags_NoBackground);
    if (rows.empty()) {
        ImDrawList* cdl = ImGui::GetWindowDrawList();
        const ImVec2 at = ImGui::GetCursorScreenPos();
        draw_label(cdl, ImVec2(at.x + 8.0f, at.y + 12.0f), t.muted,
                   "No references yet. \"Add row\" starts one: a type, a name, the prompt, and images to upload.", 14.0f);
        ImGui::EndChild();
        return;
    }

    ui::push_font(ui::regular(), 14.0f);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, t.code_bg);
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);
    ImGui::PushStyleColor(ImGuiCol_TableHeaderBg, t.bubble);
    ImGui::PushStyleColor(ImGuiCol_TableBorderLight, t.border);
    ImGui::PushStyleColor(ImGuiCol_TableBorderStrong, t.border);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8.0f, 6.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(8.0f, 8.0f));
    const ImGuiTableFlags table_flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_Resizable |
                                        ImGuiTableFlags_SizingStretchProp;
    std::size_t remove_row = rows.size();
    if (ImGui::BeginTable("##ref_table", 6, table_flags)) {
        ImGui::TableSetupColumn("Resolved", ImGuiTableColumnFlags_WidthFixed, 72.0f);
        ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, 120.0f);
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("Prompt", ImGuiTableColumnFlags_WidthStretch, 2.2f);
        ImGui::TableSetupColumn("Reference images", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("##actions", ImGuiTableColumnFlags_WidthFixed, 112.0f);
        ImGui::TableHeadersRow();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            ReferenceRow& row = rows[i];
            ImGui::PushID(static_cast<int>(i));
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex(0);
            if (ImGui::Checkbox("##resolved", &row.resolved)) edited();

            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::BeginCombo("##type", reference_type_label(row.type))) {
                for (ReferenceType type : kReferenceTypes) {
                    const bool selected = row.type == type;
                    if (ImGui::Selectable(reference_type_label(type), selected) && !selected) {
                        row.type = type;
                        edited();
                    }
                    if (selected) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }

            ImGui::TableSetColumnIndex(2);
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::InputTextWithHint("##name", "Name", row.name.data(), row.name.capacity() + 1, ImGuiInputTextFlags_CallbackResize,
                                         resize_callback, &row.name)) {
                edited();
            }

            ImGui::TableSetColumnIndex(3);
            if (ImGui::InputTextMultiline("##prompt", row.prompt.data(), row.prompt.capacity() + 1, ImVec2(-FLT_MIN, 84.0f),
                                          ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_WordWrap, resize_callback,
                                          &row.prompt)) {
                edited();
            }
            if (row.prompt.empty() && !ImGui::IsItemActive()) {
                const ImVec2 m = ImGui::GetItemRectMin();
                ImGui::GetWindowDrawList()->AddText(ImVec2(m.x + 8.0f, m.y + 6.0f), t.faint, "Prompt");
            }

            ImGui::TableSetColumnIndex(4);
            std::size_t remove_image = row.images.size();
            for (std::size_t k = 0; k < row.images.size(); ++k) {
                ImGui::PushID(static_cast<int>(k));
                const std::string name = fs::path(row.images[k]).filename().string();
                // The name is a link: a click shows the image.
                ImGui::PushStyleColor(ImGuiCol_Text, t.accent);
                ImGui::TextUnformatted(name.c_str());
                ImGui::PopStyleColor();
                if (ImGui::IsItemHovered()) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
                    ImGui::GetWindowDrawList()->AddLine(ImVec2(a.x, b.y), b, t.accent, 1.0f);
                    ImGui::SetTooltip("%s\nClick to view", row.images[k].c_str());
                }
                if (ImGui::IsItemClicked()) open_image_viewer(row.images[k]);
                ImGui::SameLine();
                if (ui::icon_button("##rm_img", ui::Icon::Close, 20.0f, 10.0f, t.muted, 10.0f)) remove_image = k;
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Remove this image");
                ImGui::PopID();
            }
            if (remove_image < row.images.size()) {
                refs_.remove_image(i, remove_image);
                edited();
            }
            if (ImGui::SmallButton("Upload...")) {
                std::weak_ptr<PendingUploads> weak = uploads_;
                Platform::show_open_image_dialog([weak, i](std::vector<std::string> paths) {
                    if (paths.empty()) return;
                    if (auto p = weak.lock()) {
                        std::lock_guard<std::mutex> lock(p->mutex);
                        p->items.emplace_back(i, std::move(paths));
                    }
                });
            }
            ImGui::SameLine();
            const bool has_sketch = !find_row_sketch(row, controller_.game_folder()).empty();
            if (ImGui::SmallButton("Draw...")) open_sketch(i);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(has_sketch ? "Edit this row's sketch" : "Draw a sketch: it is added to the row as a reference image");
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Path...")) {
                refs_path_row_ = i;
                refs_path_.clear();
                ImGui::OpenPopup("##ref_path");
            }
            if (ImGui::BeginPopup("##ref_path")) {
                ImGui::TextUnformatted("Add an image by its path");
                ImGui::SetNextItemWidth(320.0f);
                if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
                const bool go = ImGui::InputTextWithHint("##p", "/path/to/image.png", refs_path_.data(), refs_path_.capacity() + 1,
                                                         ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue,
                                                         resize_callback, &refs_path_);
                if (go || ImGui::Button("Add")) {
                    std::string p = refs_path_;
                    while (!p.empty() && (p.back() == ' ' || p.back() == '\n')) p.pop_back();
                    if (p.size() >= 2 && (p.front() == '\'' || p.front() == '"') && p.back() == p.front()) p = p.substr(1, p.size() - 2);
                    const std::string err = refs_.add_image(refs_path_row_, p);
                    if (err.empty()) {
                        edited();
                        refs_error_.clear();
                        ImGui::CloseCurrentPopup();
                    } else {
                        refs_error_ = err;
                    }
                }
                ImGui::EndPopup();
            }

            ImGui::TableSetColumnIndex(5);
            const bool built = i < refs_built_.size() && refs_built_[i] != 0;
            const std::string scene = reference_preview_scene(row, i);
            const bool viewing = preview_open_ && preview_scene_ == scene;
            ImGui::BeginDisabled(!built);
            if (ImGui::SmallButton(viewing ? "Viewing" : "View")) open_preview(scene, row.name, now);
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip(built ? "Play %s in the preview below" : "Nothing to view yet: %s does not exist (\"Create\" makes it)",
                                  scene.c_str());
            }
            const bool can_build = controller_.claude_available() && !controller_.chat().running() &&
                                   row.prompt.find_first_not_of(" \t\r\n") != std::string::npos;
            ImGui::BeginDisabled(!can_build);
            if (ImGui::SmallButton(built ? "Update" : "Create")) {
                std::vector<std::string> attachments;
                for (const std::string& rel : row.images) attachments.push_back((controller_.game_folder() / rel).string());
                controller_.send(reference_build_prompt(row, i, built), attachments, now);
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip(built ? "Ask Claude to update the asset and its preview scene from the prompt and images"
                                        : "Ask Claude to make the asset and a scene showing it alone, from the prompt and images");
            }
            if (ImGui::SmallButton("Delete")) remove_row = i;
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(5);
    ui::pop_font();
    if (remove_row < rows.size()) {
        refs_.remove_row(remove_row);
        edited();
    }
    ImGui::EndChild();
}

// ---- Particles tab --------------------------------------------------------------------------------

void GamePanel::draw_particles(ImVec2 pos, ImVec2 size, double now, Result& result) {
    const ui::Theme& t = ui::theme();
    // The viewer plays the edited effect once its file exists (a new effect: after its first save).
    if (particles_preview_wanted_ && particles_.is_open() && particles_.exists_on_disk() &&
        !(preview_open_ && preview_tab_ == Tab::Particles)) {
        show_effect_preview(now);
    }
    const float height = draw_preview(pos, size, now);
    const ImVec2 top(pos.x, pos.y + kTabBarHeight);
    constexpr float kListWidth = 230.0f;
    draw_effect_list(top, ImVec2(kListWidth, height), now);
    const float x = top.x + kListWidth + 8.0f, y = top.y + 8.0f;
    const float w = size.x - kListWidth - 24.0f, h = height - 16.0f;
    if (!particles_.is_open()) {
        const std::string hint = "Choose an effect on the left, or \"New\" to make one.";
        draw_label(ImGui::GetWindowDrawList(), ImVec2(x + 16.0f, y + 16.0f), t.muted, hint, 14.0f);
        return;
    }
    ui::push_font(ui::regular(), 14.0f);
    const ParticleEditorWindow::Result pr = particles_.draw(now, x, y, w, h);
    ui::pop_font();
    if (pr.restart) result.restart_effect = particles_.reference();
    if (!pr.saved_as.empty()) {
        // "Save as" (or a new effect's first save): the list and the viewer follow the new file.
        effects_checked_ = -10.0;
        particles_preview_wanted_ = true;
        show_effect_preview(now);
    }
}

void GamePanel::draw_effect_list(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const fs::path folder = controller_.game_folder();
    if (now - effects_checked_ > 1.0 && !ImGui::IsAnyItemActive()) {
        effects_checked_ = now;
        effect_files_ = list_effect_files(folder);
    }
    draw_label(dl, ImVec2(pos.x + 24.0f, pos.y + 10.0f), t.muted,
               std::to_string(effect_files_.size()) + (effect_files_.size() == 1 ? " effect" : " effects"), 13.0f);
    {
        const std::string label = "New";
        const float bw = label_width(label, 14.0f, true) + 44.0f, bh = 32.0f;
        const ImVec2 b(pos.x + size.x - 8.0f - bw, pos.y + 2.0f);
        ImGui::SetCursorScreenPos(b);
        ImGui::InvisibleButton("##new_effect_button", ImVec2(bw, bh));
        const bool hovered = ImGui::IsItemHovered();
        if (ImGui::IsItemClicked()) {
            new_effect_name_.clear();
            ImGui::OpenPopup("##new_effect");
        }
        if (hovered) ImGui::SetTooltip("A new effect file in effects/ (from a template)");
        dl->AddRectFilled(b, ImVec2(b.x + bw, b.y + bh), hovered ? t.send_active : IM_COL32(60, 60, 66, 255), 16.0f);
        ui::draw_icon(dl, ui::Icon::Plus, ImVec2(b.x + 18.0f, b.y + bh * 0.5f), 12.0f, IM_COL32(255, 255, 255, 255), 1.6f);
        draw_label(dl, ImVec2(b.x + 30.0f, b.y + 7.0f), IM_COL32(255, 255, 255, 255), label, 14.0f, true);
    }
    ui::push_font(ui::regular(), 14.0f);
    if (ImGui::BeginPopup("##new_effect")) {
        ImGui::TextUnformatted("Name of the new effect:");
        ImGui::SetNextItemWidth(260.0f);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::InputTextWithHint("##new_effect_name", "campfire", new_effect_name_.data(), new_effect_name_.capacity() + 1,
                                 ImGuiInputTextFlags_CallbackResize, resize_callback, &new_effect_name_);
        const std::string path = new_effect_path(new_effect_name_);
        std::error_code ec;
        const bool exists = fs::exists(folder / path, ec);
        ImGui::TextDisabled("%s", path.c_str());
        if (exists) ImGui::TextColored(ImVec4(0.7f, 0.43f, 0.0f, 1.0f), "That file exists: \"Open\" edits it.");
        const bool named = new_effect_name_.find_first_not_of(" \t") != std::string::npos;
        ImGui::BeginDisabled(!named);
        if (ImGui::Button(exists ? "Open" : "Create")) {
            select_effect(exists ? path : std::string(), path, now);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    constexpr float kHeader = 44.0f;
    ImGui::SetCursorScreenPos(ImVec2(pos.x + 16.0f, pos.y + kHeader));
    ImGui::BeginChild("##effect_list", ImVec2(size.x - 16.0f, size.y - kHeader - 12.0f), ImGuiChildFlags_Borders);
    const std::string& current = particles_.is_open() ? particles_.reference() : std::string();
    if (effect_files_.empty()) ImGui::TextDisabled("No files in effects/ yet.");
    for (const std::string& file : effect_files_) {
        const std::string label = file.starts_with("effects/") ? file.substr(8) : file;
        if (ImGui::Selectable(label.c_str(), current == file) && current != file) select_effect(file, file, now);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", file.c_str());
    }
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, t.muted);
    ImGui::TextUnformatted("Built-in (read-only)");
    ImGui::PopStyleColor();
    for (std::string_view name : fx::builtin_effect_names()) {
        const std::string ref = std::string(fx::kBuiltinPrefix) + std::string(name);
        if (ImGui::Selectable(std::string(name).c_str(), current == ref) && current != ref) select_effect(ref, std::string(), now);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s: \"Save as\" in the editor makes an editable copy", ref.c_str());
    }
    if (particles_.is_open() && particles_.exists_on_disk() && !(preview_open_ && preview_tab_ == Tab::Particles)) {
        ImGui::Spacing();
        if (ImGui::SmallButton("Show viewer")) {
            particles_preview_wanted_ = true;
            show_effect_preview(now);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Play the effect below the editor");
    }
    if (!particles_error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
        ImGui::TextWrapped("%s", particles_error_.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::EndChild();
    ui::pop_font();
}

void GamePanel::open_effect_editor(const std::string& reference, double now) {
    tab_ = Tab::Particles;
    select_effect(reference, std::string(), now);
}

void GamePanel::select_effect(const std::string& reference, const std::string& new_path, double now) {
    std::string path = new_path;
    if (path.empty() && fx::is_builtin_reference(reference)) {
        path = "effects/" + reference.substr(fx::kBuiltinPrefix.size()) + ".json";
    }
    particles_.open(controller_.game_folder(), reference, path);
    particles_error_.clear();
    particles_preview_wanted_ = true;
    if (particles_.exists_on_disk()) {
        show_effect_preview(now);
    } else if (preview_open_ && preview_tab_ == Tab::Particles) {
        // A new effect: the viewer opens once its file is written (the next frames).
        preview_open_ = false;
        pending_end_ = true;
    }
}

void GamePanel::show_effect_preview(double now) {
    const std::string& reference = particles_.reference();
    if (reference.empty()) return;
    const fs::path folder = controller_.game_folder();
    const std::string scene = effect_preview_scene(reference);
    const std::string name = fx::is_builtin_reference(reference) ? reference.substr(fx::kBuiltinPrefix.size())
                                                                  : fs::path(reference).stem().string();
    // A scene with only the effect (sky, sun, a camera on it), rewritten when it differs.
    const std::string text = preview_scene_text(reference, name);
    std::string on_disk;
    {
        std::ifstream in(folder / scene, std::ios::binary);
        if (in) on_disk.assign(std::istreambuf_iterator<char>(in), {});
    }
    if (on_disk != text) {
        if (std::string e = write_file_atomic(folder / scene, text); !e.empty()) {
            particles_error_ = "Could not write the viewer's scene: " + e;
            return;
        }
    }
    open_preview(scene, name, now);
}

// ---- Sketch -------------------------------------------------------------------------------------

void GamePanel::open_sketch(std::size_t row) {
    auto& rows = refs_.rows();
    if (row >= rows.size()) return;
    const fs::path folder = controller_.game_folder();
    SketchDocument doc;
    sketch_file_ = find_row_sketch(rows[row], folder);
    if (sketch_file_.empty() || !doc.load(sketch_sidecar(folder / sketch_file_))) {
        sketch_file_ = new_sketch_path(rows[row], row, folder);
        doc = SketchDocument{};
        doc.prompt = rows[row].prompt;
    }
    sketch_row_ = row;
    sketch_row_name_ = rows[row].name;
    sketch_.set_services(images_, folder / ".editor" / "sketch", image_backends_);
    const std::string title = rows[row].name.empty() ? "Reference " + std::to_string(row + 1) : rows[row].name;
    sketch_.open(std::move(doc), title);
}

void GamePanel::finish_sketch(double now) {
    auto& rows = refs_.rows();
    // assets.json may have been reloaded while the window was open: find the row again.
    std::size_t row = sketch_row_;
    if (row >= rows.size() || rows[row].name != sketch_row_name_) {
        row = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].name == sketch_row_name_) {
                row = i;
                break;
            }
        }
    }
    if (row >= rows.size()) {
        sketch_.reopen_with_error("The reference row is gone (assets.json changed). Cancel to discard the sketch.");
        return;
    }
    const fs::path folder = controller_.game_folder();
    SketchDocument doc = sketch_.document();
    if (std::string error = doc.save(folder / sketch_file_); !error.empty()) {
        sketch_.reopen_with_error("Could not save the sketch: " + error);
        return;
    }
    ReferenceRow& r = rows[row];
    if (std::find(r.images.begin(), r.images.end(), sketch_file_) == r.images.end()) r.images.push_back(sketch_file_);
    if (doc.prompt.find_first_not_of(" \t\r\n") != std::string::npos) r.prompt = doc.prompt;

    // The kept results: copied next to the sketch, attached to the row, listed in its .sketch.json.
    const fs::path sketch_rel(sketch_file_);
    std::string failed;
    bool added = false;
    for (const SketchWindow::Generated& g : sketch_.generated()) {
        if (!g.kept) continue;
        std::error_code ec;
        fs::path rel;
        for (int n = 1;; ++n) {
            rel = sketch_rel.parent_path() / (sketch_rel.stem().string() + "-result-" + std::to_string(n) + ".png");
            if (!fs::exists(folder / rel, ec)) break;
        }
        fs::copy_file(g.file, folder / rel, ec);
        if (ec) {
            failed = "Could not copy a result: " + ec.message();
            continue;
        }
        const std::string rel_s = rel.generic_string();
        r.images.push_back(rel_s);
        doc.results.push_back({rel_s, g.prompt, g.settings, g.backend, g.created});
        added = true;
    }
    if (added) {
        if (std::string error = doc.save(folder / sketch_file_); !error.empty()) failed = "Could not update the sketch's history: " + error;
    }
    refs_error_ = failed;
    refs_dirty_ = true;
    refs_edited_ = now - 1.0;  // saved on the next frame
}

// ---- Image viewer -------------------------------------------------------------------------------

GamePanel::~GamePanel() { close_image_viewer(); }

void GamePanel::close_image_viewer() {
    if (viewer_texture_ != 0 && images_.destroy) images_.destroy(viewer_texture_);
    viewer_texture_ = 0;
    viewer_width_ = viewer_height_ = 0;
    viewer_file_.clear();
    viewer_error_.clear();
}

void GamePanel::open_image_viewer(const std::string& rel) {
    close_image_viewer();
    viewer_file_ = rel;
    viewer_opening_ = true;
    const fs::path file = controller_.game_folder() / rel;
    std::ifstream f(file, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), {});
    ImageRgba8 image;
    std::string error;
    if (bytes.empty()) {
        viewer_error_ = "The file is missing: " + rel;
    } else if (!decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), image, error) || image.width > 16384 ||
               image.height > 16384) {
        viewer_error_ = "The image could not be read" + (error.empty() ? std::string(".") : ": " + error);
    } else if (!images_.create) {
        viewer_error_ = "Images cannot be shown here.";
    } else {
        viewer_texture_ = images_.create(image.width, image.height, image.mips[0].data());
        viewer_width_ = image.width;
        viewer_height_ = image.height;
    }
}

void GamePanel::draw_image_viewer() {
    static constexpr const char* kPopup = "##image_viewer";
    if (viewer_opening_) {
        ImGui::OpenPopup(kPopup);
        viewer_opening_ = false;
    }
    if (viewer_file_.empty()) return;
    const ui::Theme& t = ui::theme();
    const ImGuiIO& io = ImGui::GetIO();
    const float margin = 40.0f;
    ImGui::SetNextWindowPos(ImVec2(margin, margin));
    ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x - 2.0f * margin, io.DisplaySize.y - 2.0f * margin));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f, 12.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 16.0f);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, t.panel);
    const bool visible = ImGui::BeginPopupModal(kPopup, nullptr,
                                                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (!visible) {
        close_image_viewer();
        return;
    }
    bool close = false;
    // Title row: the file, its size, "Open" (the system's viewer) and "Close".
    ui::push_font(ui::semibold(), 15.0f);
    ImGui::TextUnformatted(fs::path(viewer_file_).filename().string().c_str());
    ui::pop_font();
    if (viewer_texture_ != 0) {
        ImGui::SameLine();
        ImGui::TextDisabled("%u x %u", viewer_width_, viewer_height_);
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%s", viewer_file_.c_str());
    const float buttons_w = 150.0f;
    ImGui::SameLine(ImGui::GetContentRegionMax().x - buttons_w);
    if (ui::pill("Open", false, viewer_texture_ != 0)) {
        Platform::open_file((controller_.game_folder() / viewer_file_).string());
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Open it in the system's image viewer");
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Close", false, true)) close = true;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Close (Escape)");

    // The image, fitted inside the rest of the window (never enlarged past 2x), centred.
    const ImVec2 area_pos = ImGui::GetCursorScreenPos();
    const ImVec2 area = ImGui::GetContentRegionAvail();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(area_pos, ImVec2(area_pos.x + area.x, area_pos.y + area.y), t.bubble, 12.0f);
    if (viewer_texture_ != 0 && area.x > 32.0f && area.y > 32.0f) {
        const float scale = std::min({(area.x - 32.0f) / static_cast<float>(viewer_width_), (area.y - 32.0f) / static_cast<float>(viewer_height_), 2.0f});
        const float w = std::floor(viewer_width_ * scale), h = std::floor(viewer_height_ * scale);
        const ImVec2 mn(std::floor(area_pos.x + (area.x - w) * 0.5f), std::floor(area_pos.y + (area.y - h) * 0.5f));
        dl->AddImage(ImTextureRef(static_cast<ImTextureID>(viewer_texture_)), mn, ImVec2(mn.x + w, mn.y + h));
    } else if (!viewer_error_.empty()) {
        const ImVec2 ts = ImGui::CalcTextSize(viewer_error_.c_str());
        dl->AddText(ImVec2(area_pos.x + (area.x - ts.x) * 0.5f, area_pos.y + (area.y - ts.y) * 0.5f), t.error_text, viewer_error_.c_str());
    }
    // A click on the image area, or Escape, closes it too.
    ImGui::InvisibleButton("##viewer_area", ImVec2(std::max(area.x, 1.0f), std::max(area.y, 1.0f)));
    if (ImGui::IsItemClicked()) close = true;
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) close = true;
    if (close) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        close_image_viewer();
        return;
    }
    ImGui::EndPopup();
}

}  // namespace engine::editor
