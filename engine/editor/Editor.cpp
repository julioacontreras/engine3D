#include "editor/Editor.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <optional>

#include <imgui.h>
#include <imgui_internal.h>

#include "core/Application.h"
#include "core/Log.h"
#include "ecs/Components.h"
#include "editor/ChatController.h"
#include "editor/ChatPanel.h"
#include "editor/EditorUi.h"
#include "editor/GamePanel.h"
#include "editor/SceneEditorWindow.h"
#include "editor/StartPage.h"
#include "editor/ToolPanels.h"
#include "platform/FileSystem.h"
#include "platform/Platform.h"
#include "rendering/Renderer.h"
#include "runtime/GameSession.h"
#include "scene/Scene.h"

#ifndef ENGINE_EDITOR_SOURCE_ROOT
#define ENGINE_EDITOR_SOURCE_ROOT ""
#endif

namespace engine::editor {
namespace {

double now_seconds() {
    using Clock = std::chrono::steady_clock;
    static const Clock::time_point start = Clock::now();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

class EditorImpl final : public EditorHooks {
public:
    explicit EditorImpl(EditorOptions options) : options_(std::move(options)) {}

    void attach(Application& app) override {
        app_ = &app;
        ui::init_fonts();
        ui::apply_style();
        if (Renderer* r = app.renderer()) {
            const ui::Theme& t = ui::theme();
            const ImVec4 bg = ImGui::ColorConvertU32ToFloat4(t.background);
            r->set_background(bg.x, bg.y, bg.z);
            r->set_test_triangle(false);  // an empty project shows nothing, not the renderer's test triangle
        }
        if (app.game_folder().empty()) {
            // No project yet: the start page, alone in the window.
            start_ = std::make_unique<StartPage>(projects_root());
            if (const char* o = std::getenv("ENGINE_EDITOR_OPEN_PROJECT"); o != nullptr && *o != '\0') open_name_ = o;
            if (Renderer* r = app.renderer()) r->set_game_hidden(true);
            return;
        }
        ChatControllerConfig cfg;
        cfg.game_folder = app.game_folder();
        cfg.claude_path = options_.claude_path;
        // Development overrides (docs/editor.md): another program in place of `claude`, and a request sent at start.
        if (const char* c = std::getenv("ENGINE_EDITOR_CLAUDE"); c != nullptr && *c != '\0') cfg.claude_path = c;
        if (const char* a = std::getenv("ENGINE_EDITOR_AUTOSEND"); a != nullptr) autosend_ = a;
        if (const char* s = std::getenv("ENGINE_EDITOR_STOP_AFTER"); s != nullptr && *s != '\0') stop_after_ = std::atof(s);
        if (const char* t = std::getenv("ENGINE_EDITOR_TAB"); t != nullptr) initial_tab_ = t;
        const std::filesystem::path root = options_.engine_root.empty() ? std::filesystem::path(ENGINE_EDITOR_SOURCE_ROOT)
                                                                        : options_.engine_root;
        cfg.docs = find_engine_docs(root);
        if (!cfg.docs.found()) ENGINE_LOG_WARN("Editor: the engine documents were not found; Claude Code gets no pointers to them");
        controller_ = std::make_unique<ChatController>();
        controller_->init(cfg);
        if (!controller_->claude_available()) {
            ENGINE_LOG_WARN("Editor: Claude Code (`claude`) was not found; the chat shows how to install it");
        } else {
            ENGINE_LOG_INFO("Editor: Claude Code at {} (permission mode: {})", controller_->claude_path().string(), cfg.permission_mode);
        }
        if (controller_->wrote_claude_md()) ENGINE_LOG_INFO("Editor: wrote CLAUDE.md into the simulation folder");
        chat_ = std::make_unique<ChatPanel>(*controller_);
        if (Renderer* r = app.renderer()) {
            chat_->set_ui_images({[r](std::uint32_t w, std::uint32_t h, const std::uint8_t* rgba) { return r->create_ui_image(w, h, rgba); },
                                  [r](std::uint64_t id) { r->destroy_ui_image(id); }});
        }
        game_ = std::make_unique<GamePanel>(*controller_, *chat_);
        if (Renderer* r = app.renderer()) {
            game_->set_ui_images({[r](std::uint32_t w, std::uint32_t h, const std::uint8_t* rgba) { return r->create_ui_image(w, h, rgba); },
                                  [r](std::uint64_t id) { r->destroy_ui_image(id); }});
        }
        if (initial_tab_ == "design") game_->set_tab(GamePanel::Tab::Design);
        if (initial_tab_ == "code") game_->set_tab(GamePanel::Tab::Code);
        if (initial_tab_ == "reference") game_->set_tab(GamePanel::Tab::Reference);
        if (initial_tab_ == "scene") game_->set_tab(GamePanel::Tab::Scene);
        if (const char* k = std::getenv("ENGINE_EDITOR_SKETCH"); k != nullptr && *k != '\0') {
            const char* g = std::getenv("ENGINE_EDITOR_SKETCH_GENERATE");
            game_->set_tab(GamePanel::Tab::Reference);  // its rows are read when the tab is drawn
            game_->request_sketch(static_cast<std::size_t>(std::max(std::atoi(k), 1) - 1), g != nullptr && *g == '1');
        }
        tools_ = std::make_unique<ToolPanels>(app, *controller_);
        scene_ = std::make_unique<SceneEditorWindow>(app, *controller_);
        ChatController* c = controller_.get();
        log::set_callback([c](log::Level level, std::string_view text) { c->on_log(level, text); });
        chat_->focus_input();
        // engine > Home: back to the start page (the list of projects).
        Platform::add_app_menu_item("Home", [this] { home_requested_ = true; });
    }

    void detach() override {
        Platform::remove_app_menu_item("Home");
        log::set_callback({});
        start_.reset();
        if (scene_) scene_->draw(false, {}, {}, now_seconds());  // leaves the tab: resumes the game
        scene_.reset();
        tools_.reset();
        game_.reset();
        chat_.reset();
        controller_.reset();  // ends the Claude Code process
        app_ = nullptr;
    }

    bool quit_requested() const override { return leaving_; }

    void build_ui() override {
        if (app_ == nullptr) return;
        if (start_) {
            draw_start_page();
            return;
        }
        if (!controller_) return;
        if (home_requested_) {
            home_requested_ = false;
            open_project({});
            return;
        }
        const double now = now_seconds();
        controller_->update(now);
        if (!autosend_.empty() && ++frames_ == 20) {
            controller_->send(autosend_, {}, now);
            autosend_.clear();
            sent_at_ = now;
        }
        if (stop_after_ > 0.0 && sent_at_ >= 0.0 && now - sent_at_ >= stop_after_) {
            controller_->stop(now);
            stop_after_ = 0.0;
        }
        ImGuiIO& io = ImGui::GetIO();
        const float W = io.DisplaySize.x, H = io.DisplaySize.y;
        constexpr float kMargin = 8.0f;
        const float chat_w = std::clamp(W * 0.25f, 320.0f, 460.0f);
        const ImVec2 chat_pos(kMargin, kMargin);
        const ImVec2 chat_size(chat_w, H - 2.0f * kMargin);
        const ImVec2 game_pos(kMargin * 2.0f + chat_w, kMargin);
        const ImVec2 game_size(W - game_pos.x - kMargin, H - 2.0f * kMargin);

        GameSession* session = app_->session();
        if (session) {
            game_->set_empty_scene(session->scene().entity_count() == 0);
            game_->set_session_state(session->scene_path(), session->loading());
        }
        chat_->draw(chat_pos, chat_size, now);
        const GamePanel::Result g = game_->draw(game_pos, game_size, now, tool_flags_);
        if (session) {
            // Reference previews run in the game's session: the game's own scene comes back when the preview closes.
            if (!g.view_scene.empty()) {
                if (!previewing_) return_scene_ = session->scene_path();
                previewing_ = true;
                ENGINE_LOG_INFO("Editor: previewing {}", g.view_scene);
                session->request_scene(g.view_scene);
            } else if (g.end_preview && previewing_) {
                previewing_ = false;
                if (!return_scene_.empty()) session->request_scene(return_scene_);
            }
        }
        const SceneEditorWindow::Result sr = scene_->draw(g.scene_tab, g.content_pos, g.content_size, now);
        if (!sr.open_code.empty()) game_->open_code_file(sr.open_code);
        if (sr.back_to_game) game_->set_tab(GamePanel::Tab::Game);
        tools_->draw(tool_flags_, game_pos, game_size);
        if (std::string effect = tools_->take_effect_request(); !effect.empty()) game_->open_effect_editor(effect, now);
        if (session && !g.restart_effect.empty()) restart_effect(*session, g.restart_effect);
        shortcuts();
        if (tool_flags_.open_projects) {
            tool_flags_.open_projects = false;
            open_project({});  // back to the start page
        }

        // Where the game is drawn. The other tabs hide it; it keeps running underneath at a minimal size.
        Renderer* r = app_->renderer();
        if (sr.viewport) {
            // The Scene tab's view: the game is drawn there, but it does not get the input.
            if (r) {
                r->set_game_hidden(false);
                r->set_game_viewport(sr.viewport_pos.x, sr.viewport_pos.y, sr.viewport_size.x, sr.viewport_size.y);
            }
        } else if (g.game_visible) {
            if (r) {
                r->set_game_hidden(false);
                r->set_game_viewport(g.game_pos.x, g.game_pos.y, g.game_size.x, g.game_size.y);
            }
            game_origin_ = {g.game_pos.x, g.game_pos.y};
        } else {
            if (r) {
                r->set_game_hidden(true);
                r->set_game_viewport(g.game_pos.x, g.game_pos.y, 16.0f, 16.0f);
            }
        }
        update_focus(g, io);
        draw_focus_hint(g, io);
    }

    bool game_focused() const override { return game_focus_; }
    Vec2f game_origin() const override { return game_origin_; }

private:
    // The particle editor's "Restart": every instance of the effect in the running scene plays again.
    static void restart_effect(GameSession& session, const std::string& reference) {
        const std::string want = std::filesystem::path(reference).lexically_normal().generic_string();
        for (auto [e, p] : session.scene().registry().view<Particles>().each()) {
            if (std::filesystem::path(p.effect).lexically_normal().generic_string() != want) continue;
            p.playing = true;
            ++p.play_generation;
            p.age = 0.0f;
            p.idle_time = 0.0f;
        }
    }

    void draw_start_page() {
        ImGuiIO& io = ImGui::GetIO();
        if (Renderer* r = app_->renderer()) {
            r->set_game_hidden(true);
            r->set_game_viewport(0.0f, 0.0f, 16.0f, 16.0f);
        }
        std::optional<std::filesystem::path> chosen =
            start_->draw(ImVec2(0.0f, 0.0f), io.DisplaySize, now_seconds());
        if (!open_name_.empty() && ++frames_ == 20) {
            chosen = start_->create_or_open(open_name_);
            if (!chosen) ENGINE_LOG_WARN("Editor: could not open the project {}", open_name_);
            open_name_.clear();
        }
        if (chosen) open_project(*chosen);
    }

    // Hands the folder to the caller and closes this run of the editor (the caller starts the next one).
    void open_project(const std::filesystem::path& folder) {
        if (leaving_) return;
        if (!options_.open_project) {
            ENGINE_LOG_WARN("Editor: cannot switch projects here");
            return;
        }
        ENGINE_LOG_INFO("Editor: opening {}", folder.empty() ? std::string("the start page") : folder.string());
        options_.open_project(folder);
        leaving_ = true;
    }

    void shortcuts() {
        const Input& in = app_->input();
        const bool chord = in.key_down(Key::LeftShift) && (in.key_down(Key::LeftSuper) || in.key_down(Key::LeftCtrl) ||
                                                           in.key_down(Key::RightSuper) || in.key_down(Key::RightCtrl));
        if (!chord) return;
        if (in.key_pressed(Key::H)) tool_flags_.hierarchy = !tool_flags_.hierarchy;
        if (in.key_pressed(Key::I)) tool_flags_.inspector = !tool_flags_.inspector;
        if (in.key_pressed(Key::C)) tool_flags_.console = !tool_flags_.console;
        if (in.key_pressed(Key::P)) tool_flags_.performance = !tool_flags_.performance;
        if (in.key_pressed(Key::D)) tool_flags_.debug = !tool_flags_.debug;
        if (in.key_pressed(Key::E) && game_) {
            // Between the game and the Scene tab, even while the game has the keyboard and mouse.
            const bool to_scene = game_->tab() != GamePanel::Tab::Scene;
            game_->set_tab(to_scene ? GamePanel::Tab::Scene : GamePanel::Tab::Game);
            game_focus_ = false;
            app_->window().set_relative_mouse_mode(false);
        }
    }

    // The game gets the keyboard and mouse after a click on it, until the user clicks anywhere else
    // (or presses Escape).
    void update_focus(const GamePanel::Result& g, ImGuiIO& io) {
        const ImVec2 m = io.MousePos;
        const bool inside = g.game_visible && m.x >= g.game_pos.x && m.y >= g.game_pos.y && m.x < g.game_pos.x + g.game_size.x &&
                            m.y < g.game_pos.y + g.game_size.y;
        mouse_in_game_ = inside && !other_window_hovered();
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::IsMouseClicked(ImGuiMouseButton_Right)) game_focus_ = mouse_in_game_;
        if (!g.game_visible || chat_->input_active()) game_focus_ = false;
        if (game_focus_ && app_->input().key_pressed(Key::Escape)) {
            game_focus_ = false;
            app_->window().set_relative_mouse_mode(false);
            app_->window().raise();  // leaving mouse capture must not leave the window behind others
        }
    }

    // The mouse is over a window other than the two panels: a tool window or a popup floating over them.
    static bool other_window_hovered() {
        const ImGuiWindow* w = ImGui::GetCurrentContext()->HoveredWindow;
        if (w == nullptr) return false;
        const std::string_view name = w->Name;
        return name.find("##game_panel") == std::string_view::npos && name.find("##chat_panel") == std::string_view::npos;
    }

    void draw_focus_hint(const GamePanel::Result& g, ImGuiIO& io) {
        (void)io;
        if (!g.game_visible || !controller_) return;
        const ui::Theme& t = ui::theme();
        const char* text = game_focus_ ? "Esc to return to the chat" : "Click the simulation to play";
        ImDrawList* dl = ImGui::GetForegroundDrawList();
        ui::push_font(ui::regular(), 13.0f);
        const ImVec2 sz = ImGui::CalcTextSize(text);
        const float pad = 12.0f;
        const ImVec2 p(g.game_pos.x + (g.game_size.x - sz.x) * 0.5f - pad, g.game_pos.y + g.game_size.y - sz.y - 2.0f * pad - 14.0f);
        const bool show = game_focus_ || mouse_in_game_;
        if (game_focus_ && !was_focused_) focus_hint_until_ = now_seconds() + 3.0;
        was_focused_ = game_focus_;
        if (show) {
            dl->AddRectFilled(p, ImVec2(p.x + sz.x + 2.0f * pad, p.y + sz.y + pad), IM_COL32(24, 24, 27, 190), 14.0f);
            dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(p.x + pad, p.y + pad * 0.5f), IM_COL32(255, 255, 255, 235), text);
        }
        ui::pop_font();
        (void)t;
    }

    EditorOptions options_;
    Application* app_ = nullptr;
    std::unique_ptr<ChatController> controller_;
    std::unique_ptr<ChatPanel> chat_;
    std::unique_ptr<GamePanel> game_;
    std::unique_ptr<ToolPanels> tools_;
    std::unique_ptr<SceneEditorWindow> scene_;
    std::unique_ptr<StartPage> start_;  // no game folder: the start page instead of the panels
    std::string open_name_;             // ENGINE_EDITOR_OPEN_PROJECT: create or open it at frame 20
    bool home_requested_ = false;       // engine > Home was chosen (handled in build_ui)
    bool leaving_ = false;              // another project was chosen: the window closes
    ToolPanelFlags tool_flags_;
    bool previewing_ = false;   // a reference preview replaced the game's scene...
    std::string return_scene_;  // ...which was this one
    std::string autosend_;
    std::string initial_tab_;   // ENGINE_EDITOR_TAB: design | code | reference | scene
    double stop_after_ = 0.0;   // ENGINE_EDITOR_STOP_AFTER: seconds after the autosend, then stop
    double sent_at_ = -1.0;
    int frames_ = 0;
    bool game_focus_ = false;
    bool mouse_in_game_ = false;
    bool was_focused_ = false;
    double focus_hint_until_ = 0.0;
    Vec2f game_origin_{};
};

}  // namespace

std::unique_ptr<EditorHooks> create_editor(const EditorOptions& options) { return std::make_unique<EditorImpl>(options); }

std::filesystem::path find_font_dir() {
    std::error_code ec;
    if (const char* env = std::getenv("ENGINE_EDITOR_FONT_DIR"); env != nullptr && *env != '\0') return env;
    const std::filesystem::path beside = engine::fs::executable_directory() / "fonts";
    if (std::filesystem::exists(beside / "Inter-Regular.ttf", ec)) return beside;
    return std::filesystem::path(ENGINE_EDITOR_SOURCE_ROOT) / "engine" / "editor" / "fonts";
}

}  // namespace engine::editor
