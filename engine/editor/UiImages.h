#pragma once

#include <cstdint>
#include <functional>

// How editor panels show images (chat attachment thumbnails, the drawing windows, the Sketch
// window's results): the renderer's ImGui textures (Renderer::create_ui_image). Without them
// (no renderer) images are not shown.
namespace engine::editor {

struct UiImages {
    std::function<std::uint64_t(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba)> create;
    std::function<void(std::uint64_t)> destroy;
};

}  // namespace engine::editor
