#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <imgui.h>

#include "editor/Gizmo.h"
#include "editor/SceneEditing.h"
#include "rendering/Renderer.h"

namespace engine {
class Application;
}

// The Scene tab (docs/scene-editor.md): the scene file's entities on the left, the running scene
// in the middle seen through the editor's orbit camera, the selected entity's attributes on the
// right. Moving, rotating, scaling and deleting write the scene file at once (SceneDocument
// patches only what changed); the game's hot reload shows the file. While the tab is open the
// simulation is paused, so nothing moves on its own.
//
// Viewport: left click selects, the gizmo moves (W), rotates (E) or scales (R) the selection
// (Cmd/Ctrl while dragging: whole steps), right drag orbits, middle drag (or Shift + right drag) pans, the
// wheel zooms, F frames the selection. Delete/Backspace deletes, Cmd/Ctrl+Z undoes,
// Cmd/Ctrl+Shift+Z redoes, Escape clears the selection (or, with none, goes back to the game).
namespace engine::editor {

class ChatController;

class SceneEditorWindow {
public:
    SceneEditorWindow(Application& app, ChatController& chat) : app_(app), chat_(chat) {}

    struct Result {
        bool viewport = false;  // the game is drawn at viewport_pos/size (window points)
        ImVec2 viewport_pos{0, 0};
        ImVec2 viewport_size{0, 0};
        std::string open_code;      // "Open" on a script: show this file in the Code tab
        bool back_to_game = false;  // Escape with nothing selected
    };
    // Every frame. `active`: the Scene tab is shown, in the area pos/size (below the tab bar).
    // Entering and leaving the tab pause and resume the game and switch the camera.
    Result draw(bool active, ImVec2 pos, ImVec2 size, double now);

private:
    void enter();
    void leave();
    void reload_document();
    void draw_tree(ImVec2 pos, ImVec2 size);
    void draw_inspector(ImVec2 pos, ImVec2 size, Result& result);
    void handle_viewport(ImVec2 pos, ImVec2 size);
    void draw_selection(ImVec2 pos, ImVec2 size);
    void draw_toolbar(ImVec2 pos, float width, Result& result);
    // The gizmo of the selected entity this frame (false: nothing selected or not in the running scene).
    bool gizmo_frame(const gizmo::View& view, gizmo::Frame& frame) const;
    void draw_gizmo(const gizmo::View& view, const gizmo::Frame& frame);
    gizmo::View current_view(ImVec2 pos, ImVec2 size) const;
    void draw_toast(ImVec2 pos, ImVec2 size, double now);
    void shortcuts(Result& result);
    // Edits: the authoring copy and the running scene now; the file when `commit`.
    void apply_transform(const LocalTransform& t, bool commit);
    void delete_selected();
    void undo();
    void redo();
    void select(const std::string& id);
    // World box of an entity as drawn last frame (its parts joined); false if it draws nothing.
    bool drawn_box(const std::string& id, glm::vec3& mn, glm::vec3& mx) const;
    void set_error(std::string message);

    Application& app_;
    ChatController& chat_;
    bool entered_ = false;
    SceneDocument doc_;
    std::string doc_scene_;  // the session's scene the document was loaded for
    std::string load_error_;
    std::string selected_;  // entity id
    // The transform fields while one is being dragged or typed (committed when it is released).
    bool editing_ = false;
    LocalTransform edit_;
    glm::vec3 edit_euler_{0.0f};
    std::string error_;
    double now_ = 0.0;
    double error_until_ = 0.0;
    // The toast after a delete: "Deleted «x» · Undo".
    std::string toast_;
    double toast_until_ = 0.0;
    std::uint64_t chat_sends_seen_ = 0;
    std::vector<Renderer::InstanceBox> boxes_;
    ImVec2 press_pos_{0, 0};
    bool pressing_ = false;
    // The gizmo: mode (W/E/R), local or world axes, the handle under the mouse, the drag.
    gizmo::Mode mode_ = gizmo::Mode::Translate;
    bool local_axes_ = false;
    gizmo::Handle hover_ = gizmo::Handle::None;
    bool dragging_ = false;
    gizmo::Drag drag_;
    LocalTransform drag_start_;
    glm::mat4 drag_world_{1.0f};   // the entity's world matrix when the drag began
    glm::mat4 drag_parent_{1.0f};  // its parent's (identity for a root)
};

}  // namespace engine::editor
