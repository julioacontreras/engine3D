#pragma once

#include <string>
#include <string_view>
#include <vector>

// The markdown subset the chat shows: paragraphs, headings, bullet and numbered lists, block
// quotes, fenced code blocks, pipe tables (shown as preformatted text), horizontal rules; inline
// bold, italic, `code` and [links](url) (shown as their text). Parsing is separate from
// drawing (ChatView.cpp) so it can be tested and runs on partial text while a reply streams:
// an unfinished marker is shown literally.
namespace engine::editor {

struct MdSpan {
    std::string text;
    bool bold = false;
    bool italic = false;
    bool code = false;
    bool operator==(const MdSpan&) const = default;
};

struct MdBlock {
    enum class Kind { Paragraph, Heading, Bullet, Numbered, Quote, Code, Table, Rule };
    Kind kind = Kind::Paragraph;
    int level = 0;   // Heading: 1-6; Bullet / Numbered: nesting depth (0 = top)
    int number = 0;  // Numbered: the item's number
    std::vector<MdSpan> spans;  // all kinds except Code, Table and Rule
    std::string code;           // Code and Table: the raw lines
    std::string language;       // Code: the info string after the opening fence
};

std::vector<MdBlock> parse_markdown(std::string_view text);
// Inline markup of one line or paragraph.
std::vector<MdSpan> parse_inline(std::string_view text);

}  // namespace engine::editor
