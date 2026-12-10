#include <catch2/catch_test_macros.hpp>

#include "editor/Markdown.h"

using namespace engine::editor;
using Kind = MdBlock::Kind;

TEST_CASE("Markdown: inline bold, italic and code", "[editor][markdown]") {
    const auto spans = parse_inline("Fireflies **now drift** in, *slowly*, via `night.lua`.");
    REQUIRE(spans.size() == 7);
    CHECK(spans[0] == MdSpan{"Fireflies ", false, false, false});
    CHECK(spans[1] == MdSpan{"now drift", true, false, false});
    CHECK(spans[2] == MdSpan{" in, ", false, false, false});
    CHECK(spans[3] == MdSpan{"slowly", false, true, false});
    CHECK(spans[4] == MdSpan{", via ", false, false, false});
    CHECK(spans[5] == MdSpan{"night.lua", false, false, true});
    CHECK(spans[6] == MdSpan{".", false, false, false});
}

TEST_CASE("Markdown: unfinished markers stay literal (text that is still streaming)", "[editor][markdown]") {
    const auto bold = parse_inline("It is **bold but not clo");
    REQUIRE(bold.size() == 1);
    CHECK(bold[0].text == "It is **bold but not clo");
    CHECK_FALSE(bold[0].bold);
    const auto code = parse_inline("run `unfinished");
    REQUIRE(code.size() == 1);
    CHECK(code[0].text == "run `unfinished");
    // Multiplication and snake_case words are not emphasis.
    CHECK(parse_inline("2 * 3 = 6").size() == 1);
    CHECK(parse_inline("use my_var_name here").size() == 1);
}

TEST_CASE("Markdown: links show their text, backslashes escape", "[editor][markdown]") {
    const auto spans = parse_inline("see [the docs](https://example.com/x) now \\*not italic\\*");
    std::string text;
    for (const MdSpan& s : spans) text += s.text;
    CHECK(text == "see the docs now *not italic*");
}

TEST_CASE("Markdown: paragraphs, headings and lists", "[editor][markdown]") {
    const auto blocks = parse_markdown(
        "# Title\n"
        "First line\n"
        "continues here.\n"
        "\n"
        "- one\n"
        "- two **bold**\n"
        "  - nested\n"
        "1. first\n"
        "2. second\n");
    REQUIRE(blocks.size() == 7);
    CHECK(blocks[0].kind == Kind::Heading);
    CHECK(blocks[0].level == 1);
    CHECK(blocks[1].kind == Kind::Paragraph);
    REQUIRE(blocks[1].spans.size() == 1);
    CHECK(blocks[1].spans[0].text == "First line continues here.");
    CHECK(blocks[2].kind == Kind::Bullet);
    CHECK(blocks[3].kind == Kind::Bullet);
    CHECK(blocks[3].spans.size() == 2);
    CHECK(blocks[4].kind == Kind::Bullet);
    CHECK(blocks[4].level == 1);
    CHECK(blocks[5].kind == Kind::Numbered);
    CHECK(blocks[5].number == 1);
    CHECK(blocks[6].number == 2);
}

TEST_CASE("Markdown: fenced code blocks, also unfinished ones", "[editor][markdown]") {
    const auto done = parse_markdown("Before\n\n```lua\nlocal x = 1\n\nprint(x)\n```\n\nAfter");
    REQUIRE(done.size() == 3);
    CHECK(done[1].kind == Kind::Code);
    CHECK(done[1].language == "lua");
    CHECK(done[1].code == "local x = 1\n\nprint(x)");
    CHECK(done[2].kind == Kind::Paragraph);

    const auto open = parse_markdown("```\nstill writing\nthis");
    REQUIRE(open.size() == 1);
    CHECK(open[0].kind == Kind::Code);
    CHECK(open[0].code == "still writing\nthis");
}

TEST_CASE("Markdown: rules, quotes and tables", "[editor][markdown]") {
    const auto blocks = parse_markdown("> quoted *text*\n\n---\n\n| a | b |\n|---|---|\n| 1 | 2 |\n");
    REQUIRE(blocks.size() == 3);
    CHECK(blocks[0].kind == Kind::Quote);
    CHECK(blocks[1].kind == Kind::Rule);
    CHECK(blocks[2].kind == Kind::Table);
    CHECK(blocks[2].code == "| a | b |\n|---|---|\n| 1 | 2 |");
}

TEST_CASE("Markdown: empty and whitespace-only text give no blocks", "[editor][markdown]") {
    CHECK(parse_markdown("").empty());
    CHECK(parse_markdown("\n\n   \n").empty());
}
