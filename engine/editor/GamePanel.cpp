#include "editor/GamePanel.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "editor/EditorUi.h"
#include "editor/MarkdownView.h"

namespace engine::editor {
namespace fs = std::filesystem;
namespace {

constexpr float kTabBarHeight = 58.0f;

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
    static constexpr TabInfo kTabs[] = {{Tab::Game, "Game", ui::Icon::Game},
                                        {Tab::Design, "Design", ui::Icon::Document},
                                        {Tab::Code, "Code", ui::Icon::Code}};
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
    ImGui::SetNextWindowSize(size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("##game_panel", nullptr, flags);
    ImGui::PopStyleVar();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 end(pos.x + size.x, pos.y + size.y);
    if (tab_ == Tab::Game && empty_scene_) {
        // An empty project: a blank canvas until the scene has something in it.
        dl->AddRectFilled(pos, end, t.panel, 16.0f);
        const std::string title = "Empty project";
        const std::string hint = "Describe your game in the chat; it appears here as Claude builds it.";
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
    } else {
        dl->AddRectFilled(pos, end, t.panel, 16.0f);
    }
    draw_tabs(pos, size.x, tools);
    if (tab_ == Tab::Design) draw_design(ImVec2(pos.x, pos.y + kTabBarHeight), ImVec2(size.x, size.y - kTabBarHeight), now);
    if (tab_ == Tab::Code) draw_code(ImVec2(pos.x, pos.y + kTabBarHeight), ImVec2(size.x, size.y - kTabBarHeight), now);
    ImGui::End();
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
}

void GamePanel::draw_design(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    refresh_design(now);
    ImGui::SetCursorScreenPos(pos);
    ImGui::BeginChild("##design", size, 0, ImGuiWindowFlags_NoBackground);
    const float width = std::min(size.x - 80.0f, 760.0f);
    const ImVec2 origin(ImGui::GetCursorScreenPos().x + std::max((size.x - width) * 0.5f, 24.0f), ImGui::GetCursorScreenPos().y + 24.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float used = 0.0f;
    if (design_exists_) {
        MarkdownStyle style = default_markdown_style();
        style.size = 16.0f;
        used = layout_markdown(design_blocks_, origin, width, style, true, nullptr, dl->GetClipRectMin().y - 50.0f,
                               dl->GetClipRectMax().y + 50.0f);
    } else {
        const std::vector<MdBlock> blocks = parse_markdown(
            "## No design document yet\n\nThe Design tab shows `design.md` from the game folder: what the game is, how it plays, "
            "what is done and what comes next. Ask Claude to write it and keep it up to date.");
        used = layout_markdown(blocks, origin, width, default_markdown_style(), true);
        const std::string label = "Ask Claude to write the design document";
        const float bw = label_width(label, 14.0f, true) + 32.0f;
        ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + used + 16.0f));
        ImGui::InvisibleButton("##write_design", ImVec2(bw, 34.0f));
        const bool hovered = ImGui::IsItemHovered();
        if (ImGui::IsItemClicked() && controller_.claude_available() && !controller_.chat().running()) {
            controller_.send("Write design.md for this game: what it is, how it plays, what exists now and what could come next. "
                             "Keep it short and plain.",
                             {}, now);
        }
        dl->AddRectFilled(ImVec2(origin.x, origin.y + used + 16.0f), ImVec2(origin.x + bw, origin.y + used + 50.0f),
                          hovered ? t.send_active : IM_COL32(60, 60, 66, 255), 17.0f);
        draw_label(dl, ImVec2(origin.x + 16.0f, origin.y + used + 16.0f + 8.0f), IM_COL32(255, 255, 255, 255), label, 14.0f, true);
        used += 60.0f;
    }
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
                static const char* kFirst[] = {"scripts", "scenes", "effects", "animations", "game.json", "design.md", "CLAUDE.md"};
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

}  // namespace engine::editor
