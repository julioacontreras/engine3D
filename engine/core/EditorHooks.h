#pragma once

#include "platform/Input.h"

// What the Application needs from the editor (engine/editor, `engine <game> --editor`). The
// editor is a separate static library linked only into the executable; the runtime depends on
// this interface alone, so the engine runs without it.
namespace engine {

class Application;

class EditorHooks {
public:
    virtual ~EditorHooks() = default;

    // After the renderer and the game session exist, before the main loop. The editor keeps
    // the reference (valid until detach()).
    virtual void attach(Application& app) = 0;
    // Before the renderer and the session are destroyed.
    virtual void detach() = 0;

    // Once per frame inside the open ImGui frame (Renderer::set_ui_callback): builds the UI.
    // Calls Renderer::set_game_viewport() with where the game panel is.
    virtual void build_ui() = 0;

    // The game panel has focus: keyboard, mouse and gamepad reach the game's scripts (mouse
    // positions relative to game_origin()); otherwise the game sees no input.
    virtual bool game_focused() const = 0;
    virtual Vec2f game_origin() const = 0;  // top-left corner of the game panel, window points
    // The editor wants the window to close.
    virtual bool quit_requested() const { return false; }
};

}  // namespace engine
