#pragma once

#include <string>
#include <vector>

#include <imgui.h>

#include "editor/ChatController.h"
#include "editor/Markdown.h"

// The chat sidebar: header, messages, input box. Drawn into a rectangle (window points) as one
// ImGui window; all state of the conversation lives in the ChatController.
namespace engine::editor {

class ChatPanel {
public:
    explicit ChatPanel(ChatController& controller) : controller_(controller) {}

    void draw(ImVec2 pos, ImVec2 size, double now_seconds);
    // The input box has keyboard focus (typing goes to the chat).
    bool input_active() const { return input_active_; }
    void focus_input() { focus_input_ = true; }
    // Puts text in the input box (the Design tab's "ask Claude" buttons).
    void set_input(const std::string& text) { input_ = text; focus_input_ = true; }

private:
    struct Cache {
        std::size_t text_size = ~std::size_t{0};
        std::size_t items = 0;
        float width = -1.0f;
        float height = 0.0f;
        float text_width = 0.0f;
        std::vector<MdBlock> blocks;
    };

    float message_height(std::size_t index, float width, double now);
    void draw_message(std::size_t index, ImVec2 at, float width, double now);
    void draw_header(ImVec2 pos, float width);
    void draw_messages(ImVec2 pos, ImVec2 size, double now);
    void draw_input(ImVec2 pos, ImVec2 size, double now);
    void draw_empty_state(ImVec2 pos, float width);
    bool submit(double now);

    ChatController& controller_;
    std::vector<Cache> cache_;
    std::string input_;
    std::vector<std::string> attachments_;
    std::string attach_path_;
    std::string attach_error_;
    bool input_active_ = false;
    bool focus_input_ = false;
    bool stick_to_bottom_ = true;
    std::uint64_t seen_revision_ = 0;
    float last_scroll_max_ = 0.0f;
};

}  // namespace engine::editor
