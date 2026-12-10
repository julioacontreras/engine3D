#include "editor/Markdown.h"

#include <cctype>

namespace engine::editor {
namespace {

std::string_view trim_right(std::string_view s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

std::size_t leading_spaces(std::string_view s) {
    std::size_t n = 0;
    while (n < s.size() && (s[n] == ' ' || s[n] == '\t')) n += s[n] == '\t' ? 2 : 1;
    return n;
}

std::string_view strip_leading(std::string_view s) {
    std::size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}

bool is_rule(std::string_view s) {
    s = trim_right(strip_leading(s));
    if (s.size() < 3) return false;
    const char c = s[0];
    if (c != '-' && c != '*' && c != '_') return false;
    for (char x : s) {
        if (x != c && x != ' ') return false;
    }
    return true;
}

// "- item", "* item", "+ item": the text after the marker, else nullopt-like (false).
bool bullet_item(std::string_view s, std::string_view& rest) {
    s = strip_leading(s);
    if (s.size() >= 2 && (s[0] == '-' || s[0] == '*' || s[0] == '+') && s[1] == ' ') {
        rest = s.substr(2);
        return true;
    }
    return false;
}

bool numbered_item(std::string_view s, int& number, std::string_view& rest) {
    s = strip_leading(s);
    std::size_t i = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])) && i < 6) ++i;
    if (i == 0 || i + 1 >= s.size() || (s[i] != '.' && s[i] != ')') || s[i + 1] != ' ') return false;
    number = std::stoi(std::string(s.substr(0, i)));
    rest = s.substr(i + 2);
    return true;
}

bool is_table_line(std::string_view s) {
    s = trim_right(strip_leading(s));
    return s.size() >= 2 && s.front() == '|';
}

void push_span(std::vector<MdSpan>& out, std::string& text, bool bold, bool italic, bool code) {
    if (text.empty()) return;
    if (!out.empty() && out.back().bold == bold && out.back().italic == italic && out.back().code == code) {
        out.back().text += text;
    } else {
        out.push_back({text, bold, italic, code});
    }
    text.clear();
}

}  // namespace

std::vector<MdSpan> parse_inline(std::string_view s) {
    std::vector<MdSpan> out;
    std::string cur;
    bool bold = false, italic = false;
    for (std::size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '\\' && i + 1 < s.size() && std::ispunct(static_cast<unsigned char>(s[i + 1]))) {
            cur += s[i + 1];
            i += 2;
            continue;
        }
        if (c == '`') {
            // Inline code: up to the next backtick; without one, the backtick is literal.
            const std::size_t end = s.find('`', i + 1);
            if (end != std::string_view::npos) {
                push_span(out, cur, bold, italic, false);
                std::string code(s.substr(i + 1, end - i - 1));
                push_span(out, code, bold, italic, true);
                i = end + 1;
                continue;
            }
        }
        if ((c == '*' || c == '_') && i + 1 < s.size() && s[i + 1] == c) {
            // ** / __ : bold. An opening marker needs a closing one later in the text.
            if (bold || s.find(std::string(2, c), i + 2) != std::string_view::npos) {
                push_span(out, cur, bold, italic, false);
                bold = !bold;
                i += 2;
                continue;
            }
        }
        if (c == '*' || (c == '_' && (i == 0 || !std::isalnum(static_cast<unsigned char>(s[i - 1]))))) {
            // * / _ : italic; the text after an opening marker must not start with a space.
            const bool opening = !italic && i + 1 < s.size() && s[i + 1] != ' ' && s[i + 1] != c;
            if ((opening && s.find(c, i + 1) != std::string_view::npos) || italic) {
                push_span(out, cur, bold, italic, false);
                italic = !italic;
                ++i;
                continue;
            }
        }
        if (c == '[') {
            // [text](url): the text only.
            const std::size_t close = s.find(']', i + 1);
            if (close != std::string_view::npos && close + 1 < s.size() && s[close + 1] == '(') {
                const std::size_t paren = s.find(')', close + 2);
                if (paren != std::string_view::npos) {
                    push_span(out, cur, bold, italic, false);
                    for (MdSpan& sp : parse_inline(s.substr(i + 1, close - i - 1))) {
                        sp.bold = sp.bold || bold;
                        sp.italic = sp.italic || italic;
                        out.push_back(std::move(sp));
                    }
                    i = paren + 1;
                    continue;
                }
            }
        }
        cur += c;
        ++i;
    }
    push_span(out, cur, bold, italic, false);
    return out;
}

std::vector<MdBlock> parse_markdown(std::string_view text) {
    std::vector<MdBlock> blocks;
    std::vector<std::string_view> lines;
    for (std::size_t pos = 0; pos <= text.size();) {
        const std::size_t nl = text.find('\n', pos);
        const std::size_t end = nl == std::string_view::npos ? text.size() : nl;
        lines.push_back(trim_right(text.substr(pos, end - pos)));
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }

    std::string paragraph;  // joined lines of the paragraph being collected
    auto flush = [&] {
        if (paragraph.empty()) return;
        MdBlock b;
        b.spans = parse_inline(paragraph);
        blocks.push_back(std::move(b));
        paragraph.clear();
    };

    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string_view line = lines[i];
        const std::string_view body = strip_leading(line);
        if (body.empty()) {
            flush();
            continue;
        }
        if (body.starts_with("```") || body.starts_with("~~~")) {
            flush();
            MdBlock b;
            b.kind = MdBlock::Kind::Code;
            b.language = std::string(trim_right(body.substr(3)));
            const std::string_view fence = body.substr(0, 3);
            std::size_t j = i + 1;
            for (; j < lines.size(); ++j) {
                if (strip_leading(lines[j]).starts_with(fence)) break;
                if (!b.code.empty() || j > i + 1) b.code += '\n';
                b.code += lines[j];
            }
            blocks.push_back(std::move(b));
            i = j;  // the closing fence (or the end of the text while streaming)
            continue;
        }
        if (body[0] == '#') {
            std::size_t n = 0;
            while (n < body.size() && body[n] == '#') ++n;
            if (n <= 6 && n < body.size() && body[n] == ' ') {
                flush();
                MdBlock b;
                b.kind = MdBlock::Kind::Heading;
                b.level = static_cast<int>(n);
                b.spans = parse_inline(trim_right(body.substr(n + 1)));
                blocks.push_back(std::move(b));
                continue;
            }
        }
        if (is_rule(line)) {
            flush();
            MdBlock b;
            b.kind = MdBlock::Kind::Rule;
            blocks.push_back(std::move(b));
            continue;
        }
        if (is_table_line(line)) {
            flush();
            MdBlock b;
            b.kind = MdBlock::Kind::Table;
            std::size_t j = i;
            for (; j < lines.size() && is_table_line(lines[j]); ++j) {
                if (j > i) b.code += '\n';
                b.code += strip_leading(lines[j]);
            }
            blocks.push_back(std::move(b));
            i = j - 1;
            continue;
        }
        std::string_view rest;
        int number = 0;
        if (bullet_item(line, rest) || numbered_item(line, number, rest)) {
            flush();
            MdBlock b;
            const bool numbered = !bullet_item(line, rest);
            if (numbered) numbered_item(line, number, rest);
            b.kind = numbered ? MdBlock::Kind::Numbered : MdBlock::Kind::Bullet;
            b.number = number;
            b.level = static_cast<int>(leading_spaces(line) / 2);
            b.spans = parse_inline(rest);
            blocks.push_back(std::move(b));
            continue;
        }
        if (body[0] == '>') {
            flush();
            MdBlock b;
            b.kind = MdBlock::Kind::Quote;
            b.spans = parse_inline(strip_leading(body.substr(1)));
            blocks.push_back(std::move(b));
            continue;
        }
        // Plain text: lines of one paragraph are joined by a space.
        if (!paragraph.empty()) paragraph += ' ';
        paragraph += body;
    }
    flush();
    return blocks;
}

}  // namespace engine::editor
