#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include <imgui.h>

#include "editor/AnnotateWindow.h"
#include "editor/ChatController.h"
#include "editor/ImageAnnotation.h"
#include "editor/Markdown.h"

// The chat sidebar: header, messages, input box. Drawn into a rectangle (window points) as one
// ImGui window; all state of the conversation lives in the ChatController.
namespace engine::editor {

// How the chat shows images (attachment thumbnails, the drawing window): the renderer's
// ImGui textures (Renderer::create_ui_image). Without them attachments show as file names.
struct UiImages {
    std::function<std::uint64_t(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba)> create;
    std::function<void(std::uint64_t)> destroy;
};

class ChatPanel {
public:
    explicit ChatPanel(ChatController& controller) : controller_(controller) {}
    ~ChatPanel();
    ChatPanel(const ChatPanel&) = delete;
    ChatPanel& operator=(const ChatPanel&) = delete;

    void set_ui_images(UiImages images) { images_ = std::move(images); }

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
    float question_height(const ChatMessage& m, float width) const;
    void draw_question(std::size_t index, ImVec2 at, float width, double now);
    void draw_header(ImVec2 pos, float width);
    void draw_messages(ImVec2 pos, ImVec2 size, double now);
    void draw_input(ImVec2 pos, ImVec2 size, double now);
    void draw_empty_state(ImVec2 pos, float width);
    bool submit(double now);
    void draw_attachments(ImVec2 pos, ImVec2 size);

    // Cmd/Ctrl+V with an image or copied files on the clipboard: attaches them (true), or leaves
    // the paste to the text field (false).
    bool paste_attachment();
    // An image file decoded into a texture, loaded on first use (nullptr: not an image, no renderer).
    struct Picture {
        std::uint64_t texture = 0;
        std::uint32_t width = 0, height = 0;
        bool failed = false;
    };
    const Picture* picture(const std::string& path);
    void forget_picture(const std::string& path);
    void release_unused_pictures();
    void open_drawing(std::size_t index);
    void finish_drawing();
    // <game>/.editor/attachments/<stem>.png, made unique unless `reuse` is that path.
    std::filesystem::path attachment_file(const std::string& stem, const std::string& reuse = {}) const;

    // An attached file. Images drawn on keep the original and the shapes, so drawing again
    // edits the same drawing; `path` (what is sent) is then the image with the drawing burnt in.
    struct Attachment {
        std::string path;
        std::string original;  // the image without the drawing (empty: path, nothing drawn)
        std::vector<AnnotationShape> shapes;
        const std::string& source() const { return original.empty() ? path : original; }
    };

    ChatController& controller_;
    UiImages images_;
    std::vector<Cache> cache_;
    std::string input_;
    std::vector<Attachment> attachments_;
    std::unordered_map<std::string, Picture> pictures_;
    AnnotateWindow drawing_;
    std::size_t drawing_index_ = 0;
    std::string paste_error_;
    double paste_error_until_ = 0.0;
    std::string attach_path_;
    std::string attach_error_;
    bool input_active_ = false;
    bool focus_input_ = false;
    bool stick_to_bottom_ = true;
    std::uint64_t seen_revision_ = 0;
    float last_scroll_max_ = 0.0f;
};

}  // namespace engine::editor
