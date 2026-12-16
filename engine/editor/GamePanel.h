#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <imgui.h>

#include "editor/ChatController.h"
#include "editor/ChatPanel.h"
#include "editor/Markdown.h"
#include "editor/ParticleEditorWindow.h"
#include "editor/ReferenceStore.h"
#include "editor/SketchWindow.h"

// The right panel: the tabs Game (the running game, drawn by the renderer underneath), Design
// (the game's design document, rendered markdown or a plain-markdown textarea to edit it) and Code (a read-only view of the game
// folder) and Reference (a table of named prompts with reference images; "Create" asks Claude Code
// for the asset and a scene showing it alone, "View" plays that scene in an area under the table) and
// Scene (docs/scene-editor.md: drawn by SceneEditorWindow below the tab bar) and
// Particles (the game's effect files, the particle editor on the chosen one, and a viewer under it
// that plays the effect as it is edited). The Design and Code views follow the files on disk, so
// they update while Claude Code writes.
namespace engine::editor {

struct ToolPanelFlags {
    bool hierarchy = false;
    bool inspector = false;
    bool console = false;
    bool performance = false;
    bool debug = false;
    bool open_projects = false;  // "Projects..." was chosen: back to the start page
};

class GamePanel {
public:
    enum class Tab { Game, Scene, Design, Code, Reference, Particles };

    GamePanel(ChatController& controller, ChatPanel&) : controller_(controller) {}
    ~GamePanel();

    struct Result {
        bool game_visible = false;  // the Game tab is shown: the game is drawn in the rectangle below
        ImVec2 game_pos{0, 0};      // window points
        ImVec2 game_size{0, 0};
        // Reference previews: switch the running game to this scene (game-relative path)...
        std::string view_scene;
        // ...or the preview was closed: go back to the scene the game ran before the first one.
        bool end_preview = false;
        // The particle editor's "Restart": play the instances of this effect (as the scene names it) again.
        std::string restart_effect;
        // The Scene tab is shown: the area below the tab bar is the scene editor's (SceneEditorWindow).
        bool scene_tab = false;
        ImVec2 content_pos{0, 0};
        ImVec2 content_size{0, 0};
    };

    Result draw(ImVec2 pos, ImVec2 size, double now_seconds, ToolPanelFlags& tools);
    // To show the Sketch window's generated images.
    void set_ui_images(UiImages images) { images_ = std::move(images); }
    // The Particles tab on an effect (the Inspector's "Edit effect..."): "effects/x.json" or "builtin:<name>".
    void open_effect_editor(const std::string& reference, double now);
    // The Code tab on a file of the game (the Scene tab's "Open" on a script).
    void open_code_file(const std::string& rel);
    Tab tab() const { return tab_; }
    void set_tab(Tab t) { tab_ = t; }
    // Development (ENGINE_EDITOR_SKETCH, docs/editor.md): opens the Sketch window on this row of the
    // Elements tab once its rows are read, and with `generate` starts a generation right away.
    void request_sketch(std::size_t row, bool generate) {
        requested_sketch_ = row;
        requested_generate_ = generate;
    }
    // The scene has nothing in it yet: the Game tab shows a blank canvas instead of the game.
    void set_empty_scene(bool empty) { empty_scene_ = empty; }
    // The running game's scene and whether another one is loading (the preview shows "Loading").
    void set_session_state(const std::string& scene_path, bool loading) {
        session_scene_ = scene_path;
        session_loading_ = loading;
    }

private:
    void draw_tabs(ImVec2 pos, float width, ToolPanelFlags& tools);
    void draw_design(ImVec2 pos, ImVec2 size, double now);
    void draw_code(ImVec2 pos, ImVec2 size, double now);
    void refresh_design(double now);
    void refresh_tree(double now);
    void refresh_file(double now);
    void draw_references(ImVec2 pos, ImVec2 size, double now);
    // A reference image shown whole over the editor (clicking its name in the Elements tab).
    void open_image_viewer(const std::string& rel);
    void draw_image_viewer();
    void close_image_viewer();
    void refresh_references(double now);
    void draw_preview_header(ImVec2 pos, float width, double now);
    // The preview area of the current tab when it has one open (its header and the "Loading" note);
    // returns the height left above it for the tab's content.
    float draw_preview(ImVec2 pos, ImVec2 size, double now);
    // The rectangle the reference preview is drawn in (the game shows through it), for a panel at pos/size.
    void preview_rect(ImVec2 pos, ImVec2 size, ImVec2& mn, ImVec2& mx) const;
    // "Draw..." on a row: the Sketch window (docs/sketch.md) on the row's sketch, or a new one.
    void open_sketch(std::size_t row);
    void finish_sketch(double now);
    // Particles tab: the effect list on the left, the editor on the right, the viewer below.
    void draw_particles(ImVec2 pos, ImVec2 size, double now, Result& result);
    void draw_effect_list(ImVec2 pos, ImVec2 size, double now);
    // Opens an effect in the editor and plays it in the viewer.
    void select_effect(const std::string& reference, const std::string& new_path, double now);
    // Plays the edited effect in the viewer, writing its preview scene first when needed.
    void show_effect_preview(double now);
    // Opens the preview area of the current tab on `scene` (game-relative).
    void open_preview(const std::string& scene, const std::string& name, double now);

    ChatController& controller_;
    Tab tab_ = Tab::Game;
    bool empty_scene_ = false;

    // Design tab.
    std::filesystem::path design_file_;
    std::filesystem::file_time_type design_time_{};
    std::vector<MdBlock> design_blocks_;
    double design_checked_ = -10.0;
    bool design_exists_ = false;
    // The plain-markdown textarea: shown instead of the rendered document in the Markdown view, and
    // always while there is no design file. "Create" writes design.md; "Save" the existing file.
    bool design_editing_ = false;
    std::string design_text_;
    bool design_dirty_ = false;
    bool design_active_ = false;  // the textarea has focus: changes on disk do not replace the text
    void save_design(double now);

    // Code tab.
    struct TreeEntry {
        std::string rel;
        std::string name;
        int depth = 0;
        bool dir = false;
        bool text = false;
    };
    std::vector<TreeEntry> tree_;
    std::set<std::string> collapsed_;
    bool tree_initialised_ = false;
    double tree_checked_ = -10.0;
    std::string selected_;
    std::vector<std::string> file_lines_;
    std::filesystem::file_time_type file_time_{};
    double file_checked_ = -10.0;
    std::string file_note_;
    float file_widest_ = 0.0f;

    // Elements tab. Edits are saved shortly after the last keystroke; the file is reloaded when
    // assets.json changes on disk (Claude marking a row resolved) unless an edit is pending.
    ReferenceStore refs_;
    bool refs_loaded_ = false;
    bool refs_dirty_ = false;
    double refs_edited_ = 0.0;
    double refs_checked_ = -10.0;
    std::filesystem::file_time_type refs_time_{};
    std::string refs_error_;
    std::size_t refs_path_row_ = 0;  // the row the "add by path" popup adds to
    std::string refs_path_;
    // Files chosen in the system dialog, handed over from the dialog's thread.
    struct PendingUploads {
        std::mutex mutex;
        std::vector<std::pair<std::size_t, std::vector<std::string>>> items;  // row, paths
    };
    std::shared_ptr<PendingUploads> uploads_ = std::make_shared<PendingUploads>();
    // The Sketch window and the row it draws for (found again by name if the rows were reloaded).
    SketchWindow sketch_;
    UiImages images_;
    std::vector<std::shared_ptr<ImageBackend>> image_backends_ = make_image_backends();
    std::size_t sketch_row_ = 0;
    std::size_t requested_sketch_ = static_cast<std::size_t>(-1);  // request_sketch()
    bool requested_generate_ = false;
    std::string sketch_row_name_;
    std::string sketch_file_;  // game-relative PNG: the row's sketch, or where a new one goes
    // The image viewer: the game-relative file, its texture and size, or why it cannot be shown.
    std::string viewer_file_;
    std::uint64_t viewer_texture_ = 0;
    std::uint32_t viewer_width_ = 0, viewer_height_ = 0;
    std::string viewer_error_;
    bool viewer_opening_ = false;
    // Particles tab: the editor, the game's effect files (refreshed from disk), "New effect".
    ParticleEditorWindow particles_;
    std::vector<std::string> effect_files_;
    double effects_checked_ = -10.0;
    std::string new_effect_name_;
    std::string particles_error_;
    // The viewer should play the edited effect (off after "Close"; on again with the next effect).
    bool particles_preview_wanted_ = false;
    // Which rows' preview scenes exist on disk ("View" is enabled, the build button says "Update").
    std::vector<char> refs_built_;
    double refs_built_checked_ = -10.0;

    // The preview: an area under the Elements table (a row's scene) or under the particle editor
    // (the effect's scene) where the running game shows. It belongs to the tab that opened it.
    bool preview_open_ = false;
    Tab preview_tab_ = Tab::Reference;
    std::string preview_scene_;  // game-relative
    std::string preview_name_;
    double preview_requested_ = 0.0;
    std::string pending_view_;   // handed to the editor in the next Result
    bool pending_end_ = false;
    std::string session_scene_;
    bool session_loading_ = false;
};

}  // namespace engine::editor
