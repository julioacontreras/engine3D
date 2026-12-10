#pragma once

#include <vector>

#include <imgui.h>

#include "editor/Markdown.h"

// Draws parsed markdown with ImGui's draw list: wrapped text with bold and code spans, lists,
// headings, quotes, code blocks. Used by the chat (replies) and the Design tab.
namespace engine::editor {

struct MarkdownStyle {
    float size = 15.0f;      // body text, points
    float line = 1.5f;       // line height as a multiple of the size
    float block_gap = 10.0f; // between blocks, points
    ImU32 text = 0;
    ImU32 muted = 0;
    ImU32 code_bg = 0;
};
MarkdownStyle default_markdown_style();

// Lays the blocks out in `width` points starting at `origin` (screen coordinates) and, with
// draw = true, draws them. Returns the height used. `max_line_width` (optional) receives the
// widest line. Only the part between `clip_min_y` and `clip_max_y` is drawn (screen y), so a
// long document costs what is visible.
float layout_markdown(const std::vector<MdBlock>& blocks, ImVec2 origin, float width, const MarkdownStyle& style,
                      bool draw, float* max_line_width = nullptr, float clip_min_y = -1e9f, float clip_max_y = 1e9f);

// Wrapped spans (a paragraph); the building block of layout_markdown, also used for user
// messages (one plain span).
float layout_spans(const std::vector<MdSpan>& spans, ImVec2 origin, float width, const MarkdownStyle& style, ImU32 color,
                   float size, bool draw, float* max_line_width = nullptr, float indent_first = 0.0f);

}  // namespace engine::editor
