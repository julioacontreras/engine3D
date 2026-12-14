#include "editor/MarkdownView.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

#include "editor/EditorUi.h"
#include "platform/Platform.h"

namespace engine::editor {

MarkdownStyle default_markdown_style() {
    const ui::Theme& t = ui::theme();
    MarkdownStyle s;
    s.text = t.text;
    s.muted = t.muted;
    s.code_bg = t.code_bg;
    return s;
}

namespace {

// Splits `text` into the pieces that are laid out as one unit: a word with the space after it,
// or a newline. Very long words (paths) are cut where they no longer fit.
struct Piece {
    std::size_t begin = 0, end = 0;  // the word
    bool space_after = false;
    bool newline = false;
};

std::vector<Piece> split_pieces(const std::string& text) {
    std::vector<Piece> out;
    std::size_t i = 0;
    while (i < text.size()) {
        if (text[i] == '\n') {
            out.push_back({i, i, false, true});
            ++i;
            continue;
        }
        if (text[i] == ' ') {
            // Leading or repeated spaces: attach to the previous piece, or start one.
            if (!out.empty() && !out.back().newline) {
                out.back().space_after = true;
            } else {
                out.push_back({i, i, true, false});
            }
            ++i;
            continue;
        }
        std::size_t j = i;
        while (j < text.size() && text[j] != ' ' && text[j] != '\n') ++j;
        out.push_back({i, j, false, false});
        i = j;
    }
    return out;
}

std::size_t utf8_prefix_that_fits(const char* b, const char* e, float width) {
    // The number of bytes of [b, e) that fit in `width` (at least one character).
    std::size_t n = 0;
    const char* p = b;
    while (p < e) {
        const char* next = p + 1;
        while (next < e && (static_cast<unsigned char>(*next) & 0xC0) == 0x80) ++next;
        if (ImGui::CalcTextSize(b, next).x > width && n > 0) break;
        n = static_cast<std::size_t>(next - b);
        p = next;
    }
    return n;
}

}  // namespace

float layout_spans(const std::vector<MdSpan>& spans, ImVec2 origin, float width, const MarkdownStyle& style, ImU32 color,
                   float size, bool draw, float* max_line_width, float indent_first) {
    const float line_h = std::round(size * style.line);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float x = indent_first, y = 0.0f, widest = 0.0f;
    bool line_has_content = false;
    auto newline = [&] {
        widest = std::max(widest, x);
        x = 0.0f;
        y += line_h;
        line_has_content = false;
    };
    for (const MdSpan& sp : spans) {
        ui::push_font(sp.bold ? ui::semibold() : ui::regular(), size);
        const float space_w = ImGui::CalcTextSize(" ").x;
        const float text_h = ImGui::GetFontSize();
        const ImU32 col = sp.code ? ui::theme().text : color;
        if (sp.code && x > 0.0f) x += 3.0f;  // room for the chip's padding, so it does not cover the text before it
        for (const Piece& pc : split_pieces(sp.text)) {
            if (pc.newline) {
                newline();
                continue;
            }
            const char* b = sp.text.data() + pc.begin;
            const char* e = sp.text.data() + pc.end;
            // A word wider than the line is cut into lines.
            while (b < e) {
                float w = ImGui::CalcTextSize(b, e).x;
                if (x + w > width && line_has_content) {
                    newline();
                    continue;
                }
                const char* part_end = e;
                if (w > width) {
                    part_end = b + utf8_prefix_that_fits(b, e, width);
                    w = ImGui::CalcTextSize(b, part_end).x;
                }
                if (draw) {
                    const ImVec2 pos(origin.x + x, origin.y + y + (line_h - text_h) * 0.5f);
                    if (sp.code) {
                        dl->AddRectFilled(ImVec2(pos.x - 3.0f, pos.y - 1.0f), ImVec2(pos.x + w + 3.0f, pos.y + text_h + 1.0f),
                                          style.code_bg, 4.0f);
                    }
                    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), pos, col, b, part_end);
                }
                x += w;
                line_has_content = true;
                b = part_end;
                if (b < e) newline();  // the rest of a cut word continues on the next line
            }
            if (pc.space_after) x += space_w;
        }
        if (sp.code) x += 3.0f;
        ui::pop_font();
    }
    widest = std::max(widest, x);
    if (max_line_width != nullptr) *max_line_width = std::max(*max_line_width, std::min(widest, width));
    return y + (line_has_content || y == 0.0f ? line_h : 0.0f);
}

float layout_markdown(const std::vector<MdBlock>& blocks, ImVec2 origin, float width, const MarkdownStyle& style, bool draw,
                      float* max_line_width, float clip_min_y, float clip_max_y) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float y = 0.0f;
    bool first = true;
    for (const MdBlock& b : blocks) {
        if (!first) y += b.kind == MdBlock::Kind::Bullet || b.kind == MdBlock::Kind::Numbered ? style.block_gap * 0.4f : style.block_gap;
        first = false;
        const ImVec2 at(origin.x, origin.y + y);
        // Heights are always computed; drawing only happens for blocks that can be seen.
        auto visible = [&](float h) { return draw && at.y + h >= clip_min_y && at.y <= clip_max_y; };
        float h = 0.0f;
        switch (b.kind) {
            case MdBlock::Kind::Paragraph:
                h = layout_spans(b.spans, at, width, style, style.text, style.size, false, max_line_width);
                if (visible(h)) layout_spans(b.spans, at, width, style, style.text, style.size, true);
                break;
            case MdBlock::Kind::Heading: {
                const float size = style.size * (b.level <= 1 ? 1.35f : b.level == 2 ? 1.2f : 1.07f);
                std::vector<MdSpan> bold = b.spans;
                for (MdSpan& s : bold) s.bold = true;
                h = layout_spans(bold, at, width, style, style.text, size, false, max_line_width);
                if (visible(h)) layout_spans(bold, at, width, style, style.text, size, true);
                break;
            }
            case MdBlock::Kind::Bullet:
            case MdBlock::Kind::Numbered: {
                const float indent = 18.0f + static_cast<float>(b.level) * 16.0f;
                const float inner = std::max(width - indent, 40.0f);
                const ImVec2 text_at(at.x + indent, at.y);
                h = layout_spans(b.spans, text_at, inner, style, style.text, style.size, false, max_line_width);
                if (visible(h)) {
                    const float line_h = std::round(style.size * style.line);
                    if (b.kind == MdBlock::Kind::Bullet) {
                        dl->AddCircleFilled(ImVec2(at.x + indent - 11.0f, at.y + line_h * 0.5f), 2.2f, style.muted);
                    } else {
                        ui::push_font(ui::regular(), style.size);
                        const std::string num = std::to_string(b.number) + ".";
                        const float nw = ImGui::CalcTextSize(num.c_str()).x;
                        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                                    ImVec2(at.x + indent - 6.0f - nw, at.y + (line_h - ImGui::GetFontSize()) * 0.5f), style.muted,
                                    num.c_str());
                        ui::pop_font();
                    }
                    layout_spans(b.spans, text_at, inner, style, style.text, style.size, true);
                }
                break;
            }
            case MdBlock::Kind::Quote: {
                const float inner = std::max(width - 16.0f, 40.0f);
                h = layout_spans(b.spans, ImVec2(at.x + 16.0f, at.y), inner, style, style.muted, style.size, false, max_line_width);
                if (visible(h)) {
                    dl->AddRectFilled(ImVec2(at.x, at.y + 2.0f), ImVec2(at.x + 3.0f, at.y + h - 2.0f), ui::theme().border, 2.0f);
                    layout_spans(b.spans, ImVec2(at.x + 16.0f, at.y), inner, style, style.muted, style.size, true);
                }
                break;
            }
            case MdBlock::Kind::Code:
            case MdBlock::Kind::Table: {
                const float pad = 10.0f;
                const float size = style.size * 0.9f;
                const float line_h = std::round(size * 1.45f);
                int lines = 1;
                for (char c : b.code) lines += c == '\n';
                h = static_cast<float>(lines) * line_h + 2.0f * pad;
                if (visible(h)) {
                    dl->AddRectFilled(at, ImVec2(at.x + width, at.y + h), style.code_bg, 8.0f);
                    ui::push_font(ui::regular(), size);
                    dl->PushClipRect(ImVec2(at.x + 4.0f, at.y), ImVec2(at.x + width - 4.0f, at.y + h), true);
                    float ly = at.y + pad;
                    const char* p = b.code.data();
                    const char* end = p + b.code.size();
                    while (p <= end) {
                        const char* nl = static_cast<const char*>(memchr(p, '\n', static_cast<std::size_t>(end - p)));
                        const char* le = nl != nullptr ? nl : end;
                        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(at.x + pad, ly + (line_h - ImGui::GetFontSize()) * 0.5f),
                                    style.text, p, le);
                        ly += line_h;
                        if (nl == nullptr) break;
                        p = nl + 1;
                    }
                    dl->PopClipRect();
                    ui::pop_font();
                    if (b.kind == MdBlock::Kind::Code) {
                        // The copy button: puts the block on the clipboard (a command to paste in the terminal).
                        static std::size_t copied_hash = 0;
                        static double copied_until = 0.0;
                        const std::size_t hash = std::hash<std::string>{}(b.code);
                        const bool copied = copied_hash == hash && ImGui::GetTime() < copied_until;
                        const float bs = 26.0f;
                        const ImVec2 b0(at.x + width - bs - 6.0f, at.y + 6.0f);
                        ImGui::SetCursorScreenPos(b0);
                        ImGui::PushID(&b);
                        ImGui::InvisibleButton("##copy", ImVec2(bs, bs));
                        const bool hovered = ImGui::IsItemHovered();
                        if (ImGui::IsItemClicked()) {
                            Platform::set_clipboard_text(b.code);
                            copied_hash = hash;
                            copied_until = ImGui::GetTime() + 1.5;
                        }
                        ImGui::PopID();
                        if (hovered) dl->AddRectFilled(b0, ImVec2(b0.x + bs, b0.y + bs), ui::theme().border, 6.0f);
                        ui::draw_icon(dl, copied ? ui::Icon::Check : ui::Icon::Copy, ImVec2(b0.x + bs * 0.5f, b0.y + bs * 0.5f), 14.0f,
                                      copied ? ui::theme().ok : ui::theme().muted, 1.4f);
                    }
                }
                if (max_line_width != nullptr) *max_line_width = std::max(*max_line_width, width);
                break;
            }
            case MdBlock::Kind::Rule:
                h = 8.0f;
                if (visible(h)) dl->AddLine(ImVec2(at.x, at.y + 4.0f), ImVec2(at.x + width, at.y + 4.0f), ui::theme().border, 1.0f);
                break;
        }
        y += h;
    }
    return y;
}

}  // namespace engine::editor
