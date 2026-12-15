#include "editor/ChatPanel.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>

#include <imgui_internal.h>

#include "assets/Image.h"
#include "core/Log.h"
#include "editor/EditorUi.h"
#include "editor/MarkdownView.h"
#include "platform/Platform.h"

namespace engine::editor {
namespace {

constexpr float kPad = 16.0f;
constexpr float kHeaderHeight = 52.0f;
constexpr float kGap = 14.0f;
constexpr float kBodySize = 15.0f;
constexpr float kSmallSize = 13.0f;
constexpr float kInputHeight = 112.0f;

std::string format_duration(double ms) {
    const long long total = static_cast<long long>(ms / 1000.0 + 0.5);
    char buf[48];
    if (total < 60) {
        std::snprintf(buf, sizeof(buf), "%llds", total);
    } else {
        std::snprintf(buf, sizeof(buf), "%lldm %llds", total / 60, total % 60);
    }
    return buf;
}

// Width of `text` in the regular font at `size`.
float text_width(const std::string& text, float size) {
    ui::push_font(ui::regular(), size);
    const float w = ImGui::CalcTextSize(text.c_str()).x;
    ui::pop_font();
    return w;
}

void draw_text(ImDrawList* dl, ImVec2 pos, ImU32 col, const std::string& text, float size, bool bold = false) {
    ui::push_font(bold ? ui::semibold() : ui::regular(), size);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), pos, col, text.c_str());
    ui::pop_font();
}

// Shortens `text` with an ellipsis to fit `width`.
std::string fit_text(const std::string& text, float size, float width) {
    if (text_width(text, size) <= width) return text;
    std::string s = text;
    while (!s.empty() && text_width(s + "...", size) > width) {
        std::size_t n = s.size() - 1;
        while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
        s.resize(n);
    }
    return s + "...";
}

constexpr float kChipHeight = 34.0f;  // the row of attachments above the text

// Files the chat shows as pictures and can draw on (what stb_image decodes).
bool is_image_path(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".gif" || ext == ".bmp" || ext == ".tga";
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return f ? std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f), {}) : std::vector<std::uint8_t>{};
}

bool decode(const std::vector<std::uint8_t>& bytes, ImageRgba8& image) {
    std::string error;
    return !bytes.empty() && decode_image_rgba8(std::as_bytes(std::span(bytes.data(), bytes.size())), image, error);
}

int resize_callback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* s = static_cast<std::string*>(data->UserData);
        s->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = s->data();
    }
    return 0;
}

}  // namespace

// ---- Layout of one message -------------------------------------------------------------------

float ChatPanel::message_height(std::size_t index, float width, double now) {
    const ChatMessage& m = controller_.chat().messages()[index];
    if (cache_.size() <= index) cache_.resize(index + 1);
    Cache& c = cache_[index];
    const std::size_t items = m.tools.size() + m.files.size() + (m.expanded ? 1000 : 0) + (m.running ? 2000 : 0) +
                              static_cast<std::size_t>(m.count) * 4000 + (m.answered ? 7000 : 0);
    const MarkdownStyle style = default_markdown_style();
    // The reply being written changes every frame; everything else only when its content does.
    if (c.text_size == m.text.size() && c.items == items && c.width == width && m.kind != ChatMessage::Kind::Work) {
        return c.height;
    }
    c.text_size = m.text.size();
    c.items = items;
    c.width = width;
    float h = 0.0f;
    switch (m.kind) {
        case ChatMessage::Kind::User: {
            const float inner = std::max(width - 40.0f - 28.0f, 60.0f);
            const std::vector<MdSpan> spans = {{m.text, false, false, false}};
            float w = 0.0f;
            h = layout_spans(spans, ImVec2(0, 0), inner, style, style.text, kBodySize, false, &w) + 20.0f;
            h += static_cast<float>(m.attachments.size()) * 22.0f;
            c.text_width = w + 28.0f;
            break;
        }
        case ChatMessage::Kind::Assistant:
            c.blocks = parse_markdown(m.text);
            h = layout_markdown(c.blocks, ImVec2(0, 0), width, style, false);
            break;
        case ChatMessage::Kind::Work:
            h = 26.0f;
            if (m.expanded) h += static_cast<float>(m.tools.size()) * 24.0f + 8.0f;
            (void)now;
            break;
        case ChatMessage::Kind::Changed: {
            std::string list;
            for (const std::string& f : m.files) list += (list.empty() ? "" : ", ") + f;
            const std::vector<MdSpan> spans = {{"Changed " + list, false, false, false}};
            h = layout_spans(spans, ImVec2(0, 0), width - 24.0f, style, style.muted, kSmallSize, false) + 4.0f;
            break;
        }
        case ChatMessage::Kind::Reloaded: h = 22.0f; break;
        case ChatMessage::Kind::Error: {
            const std::vector<MdSpan> spans = {{m.text, false, false, false}};
            h = layout_spans(spans, ImVec2(0, 0), width - 28.0f, style, style.text, kSmallSize + 1.0f, false) + 24.0f;
            if (!m.fix_text.empty()) h += 40.0f;
            break;
        }
        case ChatMessage::Kind::Info: h = 22.0f; break;
        case ChatMessage::Kind::Question: h = question_height(m, width); break;
    }
    c.height = h;
    return h;
}

void ChatPanel::draw_message(std::size_t index, ImVec2 at, float width, double now) {
    ChatMessage& m = controller_.chat().messages()[index];
    const ui::Theme& t = ui::theme();
    const MarkdownStyle style = default_markdown_style();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float h = cache_[index].height;
    switch (m.kind) {
        case ChatMessage::Kind::User: {
            const float bubble_w = std::min(cache_[index].text_width + 0.0f, width - 40.0f);
            const float x0 = at.x + width - bubble_w;
            dl->AddRectFilled(ImVec2(x0, at.y), ImVec2(x0 + bubble_w, at.y + h), t.bubble, 14.0f);
            const std::vector<MdSpan> spans = {{m.text, false, false, false}};
            const float inner = std::max(width - 40.0f - 28.0f, 60.0f);
            const float used = layout_spans(spans, ImVec2(x0 + 14.0f, at.y + 10.0f), inner, style, style.text, kBodySize, true);
            float ay = at.y + 10.0f + used + 2.0f;
            for (const std::string& a : m.attachments) {
                ui::draw_icon(dl, ui::Icon::File, ImVec2(x0 + 22.0f, ay + 9.0f), 12.0f, t.muted, 1.2f);
                draw_text(dl, ImVec2(x0 + 34.0f, ay + 2.0f), t.muted,
                          fit_text(std::filesystem::path(a).filename().string(), kSmallSize, bubble_w - 50.0f), kSmallSize);
                ay += 22.0f;
            }
            break;
        }
        case ChatMessage::Kind::Assistant:
            layout_markdown(cache_[index].blocks, at, width, style, true, nullptr, ImGui::GetWindowDrawList()->GetClipRectMin().y,
                            ImGui::GetWindowDrawList()->GetClipRectMax().y);
            break;
        case ChatMessage::Kind::Work: {
            std::string label;
            if (m.running) {
                label = "Working... " + format_duration((now - m.started_s) * 1000.0);
            } else if (m.duration_ms > 0.0) {
                label = "Worked for " + format_duration(m.duration_ms);
            } else {
                label = m.tools.empty() ? "Worked" : "Worked (" + std::to_string(m.tools.size()) + " steps)";
            }
            const float lw = text_width(label, 14.0f);
            ImGui::SetCursorScreenPos(at);
            ImGui::PushID(static_cast<int>(index));
            ImGui::InvisibleButton("##work", ImVec2(lw + 30.0f, 26.0f));
            if (ImGui::IsItemClicked()) m.expanded = !m.expanded;
            const bool hovered = ImGui::IsItemHovered();
            ImGui::PopID();
            const ImU32 col = hovered ? t.text : t.muted;
            draw_text(dl, ImVec2(at.x, at.y + 3.0f), col, label, 14.0f);
            ui::draw_icon(dl, m.expanded ? ui::Icon::ChevronDown : ui::Icon::ChevronRight, ImVec2(at.x + lw + 14.0f, at.y + 13.0f), 12.0f,
                          col, 1.5f);
            if (m.expanded) {
                float y = at.y + 30.0f;
                for (const ToolLine& tl : m.tools) {
                    const ImU32 c2 = tl.error ? t.error_text : t.muted;
                    dl->AddCircleFilled(ImVec2(at.x + 6.0f, y + 10.0f), 2.2f, tl.done ? (tl.error ? t.error_text : t.faint) : t.accent);
                    draw_text(dl, ImVec2(at.x + 18.0f, y + 3.0f), c2, fit_text(tl.summary, kSmallSize, width - 24.0f), kSmallSize);
                    y += 24.0f;
                }
            }
            break;
        }
        case ChatMessage::Kind::Changed: {
            std::string list;
            for (const std::string& f : m.files) list += (list.empty() ? "" : ", ") + f;
            ui::draw_icon(dl, ui::Icon::Check, ImVec2(at.x + 7.0f, at.y + 10.0f), 12.0f, t.ok, 1.6f);
            const std::vector<MdSpan> spans = {{"Changed " + list, false, false, false}};
            layout_spans(spans, ImVec2(at.x + 24.0f, at.y), width - 24.0f, style, t.muted, kSmallSize, true);
            break;
        }
        case ChatMessage::Kind::Reloaded:
            ui::draw_icon(dl, ui::Icon::Reload, ImVec2(at.x + 7.0f, at.y + 11.0f), 12.0f, t.faint, 1.4f);
            draw_text(dl, ImVec2(at.x + 24.0f, at.y + 3.0f), t.faint, fit_text("Reloaded " + m.text, kSmallSize, width - 28.0f), kSmallSize);
            break;
        case ChatMessage::Kind::Error: {
            dl->AddRectFilled(at, ImVec2(at.x + width, at.y + h), t.error_bg, 12.0f);
            std::string text = m.text;
            if (m.count > 1) text += "  (x" + std::to_string(m.count) + ")";
            const std::vector<MdSpan> spans = {{text, false, false, false}};
            const float used = layout_spans(spans, ImVec2(at.x + 14.0f, at.y + 12.0f), width - 28.0f, style, t.error_text,
                                            kSmallSize + 1.0f, true);
            if (!m.fix_text.empty()) {
                const float by = at.y + 12.0f + used + 8.0f;
                const std::string label = "Ask Claude to fix it";
                const float bw = text_width(label, 14.0f) + 28.0f;
                ImGui::SetCursorScreenPos(ImVec2(at.x + 14.0f, by));
                ImGui::PushID(static_cast<int>(index));
                ImGui::InvisibleButton("##fix", ImVec2(bw, 28.0f));
                const bool hovered = ImGui::IsItemHovered();
                const bool clicked = ImGui::IsItemClicked();
                ImGui::PopID();
                dl->AddRectFilled(ImVec2(at.x + 14.0f, by), ImVec2(at.x + 14.0f + bw, by + 28.0f), hovered ? t.send_active : t.error_text, 14.0f);
                draw_text(dl, ImVec2(at.x + 28.0f, by + 5.0f), IM_COL32(255, 255, 255, 255), label, 14.0f, true);
                if (clicked && !controller_.chat().running()) {
                    stick_to_bottom_ = true;
                    controller_.send(m.fix_text, {}, now);
                }
            }
            break;
        }
        case ChatMessage::Kind::Info: draw_text(dl, ImVec2(at.x, at.y + 3.0f), t.faint, m.text, kSmallSize); break;
        case ChatMessage::Kind::Question: draw_question(index, at, width, now); break;
    }
}

// ---- Questions (AskUserQuestion) -----------------------------------------------------------------

namespace {
constexpr float kOptionHeight = 44.0f;
constexpr float kSendHeight = 30.0f;
}  // namespace

float ChatPanel::question_height(const ChatMessage& m, float width) const {
    const MarkdownStyle style = default_markdown_style();
    float h = 12.0f;
    for (const AskQuestion& q : m.questions) {
        const std::vector<MdSpan> spans = {{q.question, false, false, false}};
        h += layout_spans(spans, ImVec2(0, 0), width - 28.0f, style, style.text, kBodySize, false) + 8.0f;
        h += static_cast<float>(q.options.size()) * (kOptionHeight + 6.0f) + 10.0f;
    }
    if (!m.answered && !(m.questions.size() == 1 && !m.questions[0].multi_select)) h += kSendHeight + 8.0f;
    return h + 18.0f;  // the hint line
}

void ChatPanel::draw_question(std::size_t index, ImVec2 at, float width, double now) {
    ChatMessage& m = controller_.chat().messages()[index];
    const ui::Theme& t = ui::theme();
    const MarkdownStyle style = default_markdown_style();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float h = cache_[index].height;
    dl->AddRectFilled(at, ImVec2(at.x + width, at.y + h), t.panel, 14.0f);
    dl->AddRect(at, ImVec2(at.x + width, at.y + h), t.border, 14.0f);
    const bool single = m.questions.size() == 1 && !m.questions[0].multi_select;
    const bool can_click = !m.answered && !controller_.chat().running();
    bool send_now = false;
    float y = at.y + 12.0f;
    ImGui::PushID(static_cast<int>(index));
    for (std::size_t qi = 0; qi < m.questions.size(); ++qi) {
        const AskQuestion& q = m.questions[qi];
        const std::vector<MdSpan> spans = {{q.question, false, false, false}};
        y += layout_spans(spans, ImVec2(at.x + 14.0f, y), width - 28.0f, style, t.text, kBodySize, true) + 8.0f;
        for (std::size_t oi = 0; oi < q.options.size(); ++oi) {
            const AskOption& o = q.options[oi];
            const ImVec2 p0(at.x + 14.0f, y), p1(at.x + width - 14.0f, y + kOptionHeight);
            ImGui::SetCursorScreenPos(p0);
            ImGui::PushID(static_cast<int>(qi * 64 + oi));
            ImGui::InvisibleButton("##opt", ImVec2(p1.x - p0.x, kOptionHeight));
            const bool hovered = can_click && ImGui::IsItemHovered();
            const bool clicked = can_click && ImGui::IsItemClicked();
            ImGui::PopID();
            std::vector<int>& sel = m.selected[qi];
            const auto it = std::find(sel.begin(), sel.end(), static_cast<int>(oi));
            const bool chosen = it != sel.end();
            if (clicked) {
                if (q.multi_select) {
                    if (chosen) sel.erase(it); else sel.push_back(static_cast<int>(oi));
                } else {
                    sel.assign(1, static_cast<int>(oi));
                    if (single) send_now = true;
                }
            }
            dl->AddRectFilled(p0, p1, hovered ? t.bubble : t.background, 10.0f);
            dl->AddRect(p0, p1, chosen ? t.accent : t.border, 10.0f, 0, chosen ? 1.8f : 1.0f);
            const float tx = p0.x + 12.0f;
            draw_text(dl, ImVec2(tx, p0.y + (o.description.empty() ? 12.0f : 5.0f)), t.text,
                      fit_text(o.label, kBodySize - 1.0f, p1.x - tx - 12.0f), kBodySize - 1.0f, true);
            if (!o.description.empty()) {
                draw_text(dl, ImVec2(tx, p0.y + 24.0f), t.muted, fit_text(o.description, kSmallSize - 1.0f, p1.x - tx - 12.0f), kSmallSize - 1.0f);
            }
            y += kOptionHeight + 6.0f;
        }
        y += 10.0f;
    }
    if (!m.answered && !single) {
        bool all = true;
        for (const std::vector<int>& s : m.selected) all = all && !s.empty();
        const std::string label = "Send";
        const float bw = text_width(label, 14.0f) + 36.0f;
        ImGui::SetCursorScreenPos(ImVec2(at.x + 14.0f, y));
        ImGui::InvisibleButton("##send", ImVec2(bw, kSendHeight));
        const bool ready = all && can_click;
        const bool hovered = ready && ImGui::IsItemHovered();
        if (ready && ImGui::IsItemClicked()) send_now = true;
        dl->AddRectFilled(ImVec2(at.x + 14.0f, y), ImVec2(at.x + 14.0f + bw, y + kSendHeight), ready ? (hovered ? t.send_active : t.accent) : t.border, 15.0f);
        draw_text(dl, ImVec2(at.x + 32.0f, y + 6.0f), IM_COL32(255, 255, 255, 255), label, 14.0f, true);
        y += kSendHeight + 8.0f;
    }
    ImGui::PopID();
    draw_text(dl, ImVec2(at.x + 14.0f, y), t.faint,
              m.answered ? "Answered" : "Pick an option, or type another answer below.", kSmallSize - 1.0f);

    if (send_now) {
        std::string reply;
        for (std::size_t qi = 0; qi < m.questions.size(); ++qi) {
            const AskQuestion& q = m.questions[qi];
            std::string chosen;
            for (int oi : m.selected[qi]) chosen += (chosen.empty() ? "" : ", ") + q.options[static_cast<std::size_t>(oi)].label;
            if (!reply.empty()) reply += "\n";
            reply += (m.questions.size() > 1 ? q.question + " " : std::string()) + chosen;
        }
        m.answered = true;
        stick_to_bottom_ = true;
        controller_.send(reply, {}, now);
    }
}

// ---- Panel -------------------------------------------------------------------------------------

void ChatPanel::draw_header(ImVec2 pos, float width) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float cy = pos.y + kHeaderHeight * 0.5f + 2.0f;
    ui::draw_icon(dl, ui::Icon::Chat, ImVec2(pos.x + kPad + 12.0f, cy), 22.0f, t.text, 1.7f);
    draw_text(dl, ImVec2(pos.x + kPad + 36.0f, cy - 10.0f), t.text, "Chat", 17.0f, true);

    const float btn = 34.0f;
    ImGui::SetCursorScreenPos(ImVec2(pos.x + width - kPad - btn, cy - btn * 0.5f));
    if (ui::icon_button("##new_chat", ui::Icon::NewChat, btn, 21.0f, t.muted)) {
        controller_.new_chat();
        cache_.clear();
        input_.clear();
        attachments_.clear();
        focus_input_ = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("New chat");
    ImGui::SetCursorScreenPos(ImVec2(pos.x + width - kPad - btn * 2 - 2.0f, cy - btn * 0.5f));
    if (ui::icon_button("##history", ui::Icon::History, btn, 21.0f, t.muted)) ImGui::OpenPopup("##history_popup");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Chat history");

    ImGui::SetNextWindowPos(ImVec2(pos.x + width - kPad - 300.0f, cy + btn * 0.5f + 4.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 0.0f));
    if (ImGui::BeginPopup("##history_popup")) {
        const auto& sessions = controller_.store().sessions();
        if (sessions.empty()) {
            ImGui::TextDisabled("No earlier chats in this simulation yet.");
        }
        const long long now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::string to_resume;
        for (std::size_t i = 0; i < sessions.size() && i < 30; ++i) {
            const SessionInfo& s = sessions[i];
            ImGui::PushID(static_cast<int>(i));
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x;
            if (ImGui::Selectable("##s", s.id == controller_.chat().session_id(), 0, ImVec2(w, 44.0f))) to_resume = s.id;
            ImDrawList* pdl = ImGui::GetWindowDrawList();
            draw_text(pdl, ImVec2(p.x + 4.0f, p.y + 4.0f), t.text, fit_text(s.title.empty() ? "(untitled)" : s.title, 14.0f, w - 8.0f), 14.0f);
            draw_text(pdl, ImVec2(p.x + 4.0f, p.y + 23.0f), t.faint, ui::time_ago(now - s.updated), kSmallSize);
            ImGui::PopID();
        }
        if (!to_resume.empty()) {
            controller_.resume(to_resume);
            cache_.clear();
            stick_to_bottom_ = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void ChatPanel::draw_empty_state(ImVec2 pos, float width) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float y = pos.y;
    if (!controller_.claude_available()) {
        const std::vector<MdBlock> blocks = parse_markdown(
            "**Claude Code is not installed.**\n\n"
            "The chat talks to Claude Code, which was not found on this computer. Install it, then reopen the editor:\n\n"
            "```\ncurl -fsSL https://claude.ai/install.sh | bash\n```\n\n"
            "or `npm install -g @anthropic-ai/claude-code`. Sign in once by running `claude` in a terminal. "
            "The simulation on the right works without it.");
        y += layout_markdown(blocks, ImVec2(pos.x, y), width, default_markdown_style(), true);
        return;
    }
    const std::vector<MdBlock> blocks = parse_markdown(
        "**Describe a change to your simulation.** Claude Code edits the files of this simulation and the simulation on the right "
        "updates as it works.\n\nTry: *make the sky orange*, *add a door that opens with E*, *show the score at the top*.");
    layout_markdown(blocks, ImVec2(pos.x, y), width, default_markdown_style(), true);
    (void)dl;
    (void)t;
}

void ChatPanel::draw_messages(ImVec2 pos, ImVec2 size, double now) {
    ImGui::SetCursorScreenPos(pos);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32(0, 0, 0, 0));
    ImGui::BeginChild("##messages", size, 0, ImGuiWindowFlags_NoBackground);
    const float width = size.x - 2.0f * kPad - ImGui::GetStyle().ScrollbarSize * 0.5f;
    const ImVec2 origin(ImGui::GetCursorScreenPos().x + kPad, ImGui::GetCursorScreenPos().y);
    auto& messages = controller_.chat().messages();

    if (messages.empty()) {
        // Anchored to the bottom like the messages of a conversation.
        const float est = controller_.claude_available() ? 120.0f : 330.0f;
        draw_empty_state(ImVec2(origin.x, origin.y + std::max(size.y - est - 8.0f, 8.0f)), width);
    }
    if (cache_.size() > messages.size()) cache_.resize(messages.size());
    float total = 0.0f;
    std::vector<float> heights(messages.size());
    for (std::size_t i = 0; i < messages.size(); ++i) {
        heights[i] = message_height(i, width, now);
        total += heights[i] + (i + 1 < messages.size() ? kGap : 0.0f);
    }
    const float top_pad = 8.0f, bottom_pad = 14.0f;
    const float content = total + top_pad + bottom_pad;
    const float anchor = std::max(size.y - content, 0.0f);  // short conversations sit at the bottom
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float clip_min = dl->GetClipRectMin().y - 40.0f, clip_max = dl->GetClipRectMax().y + 40.0f;
    float y = anchor + top_pad;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ImVec2 at(origin.x, origin.y + y);
        if (at.y + heights[i] >= clip_min && at.y <= clip_max) draw_message(i, at, width, now);
        y += heights[i] + kGap;
    }
    ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + anchor + content - 1.0f));
    ImGui::Dummy(ImVec2(1.0f, 1.0f));

    // Follow the end of the conversation while the user has not scrolled away from it.
    const float scroll_max = ImGui::GetScrollMaxY();
    if (ImGui::IsWindowHovered() && ImGui::GetIO().MouseWheel > 0.0f) stick_to_bottom_ = false;
    if (ImGui::GetScrollY() >= scroll_max - 4.0f) stick_to_bottom_ = true;
    const std::uint64_t rev = controller_.chat().revision();
    if (stick_to_bottom_ && (rev != seen_revision_ || scroll_max != last_scroll_max_)) ImGui::SetScrollY(scroll_max);
    seen_revision_ = rev;
    last_scroll_max_ = scroll_max;
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

bool ChatPanel::submit(double now) {
    std::string text = input_;
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    if (text.empty() || controller_.chat().running()) return false;
    stick_to_bottom_ = true;
    std::vector<std::string> paths;
    for (const Attachment& a : attachments_) paths.push_back(a.path);
    if (controller_.send(text, paths, now)) {
        input_.clear();
        attachments_.clear();
        return true;
    }
    return false;
}

void ChatPanel::draw_input(ImVec2 pos, ImVec2 size, double now) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const bool running = controller_.chat().running();
    const bool available = controller_.claude_available();
    dl->AddRectFilled(pos, ImVec2(pos.x + size.x, pos.y + size.y), t.panel, 22.0f);
    dl->AddRect(pos, ImVec2(pos.x + size.x, pos.y + size.y), input_active_ ? IM_COL32(190, 190, 198, 255) : t.border, 22.0f, 0, 1.5f);

    // Attached files above the text.
    float text_y = pos.y + 12.0f;
    if (!attachments_.empty()) {
        draw_attachments(ImVec2(pos.x + 12.0f, pos.y + 10.0f), ImVec2(size.x - 24.0f, kChipHeight));
        text_y += kChipHeight + 6.0f;
    }

    // Cmd/Ctrl+V with an image or copied files attaches them; the text field does not see the key then.
    const ImGuiIO& io = ImGui::GetIO();
    if (input_active_ && available && (io.KeyCtrl || io.KeySuper) && !io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_V, false)) {
        if (paste_attachment()) ImGui::SetKeyOwner(ImGuiKey_V, ImGui::GetID("##paste_attachment"), ImGuiInputFlags_LockThisFrame);
    }

    // The text field (no frame of its own: the rounded box is the frame).
    const float field_h = pos.y + size.y - 50.0f - text_y;
    ImGui::SetCursorScreenPos(ImVec2(pos.x + 12.0f, text_y));
    ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, 4.0f));
    ui::push_font(ui::regular(), kBodySize);
    if (focus_input_) {
        ImGui::SetKeyboardFocusHere();
        focus_input_ = false;
    }
    ImGui::BeginDisabled(!available);
    const bool entered = ImGui::InputTextMultiline(
        "##input", input_.data(), input_.capacity() + 1, ImVec2(size.x - 24.0f, field_h),
        ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CtrlEnterForNewLine |
            ImGuiInputTextFlags_WordWrap,
        resize_callback, &input_);
    ImGui::EndDisabled();
    input_active_ = ImGui::IsItemActive();
    if (input_.empty() && !input_active_) {
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(pos.x + 18.0f, text_y + 4.0f), t.faint,
                    available ? "Ask for a change" : "Install Claude Code to chat");
    }
    ui::pop_font();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(2);
    if (entered) {
        if (submit(now)) focus_input_ = true;
    }

    // Bottom row: attach, model, send.
    const float row_y = pos.y + size.y - 46.0f;
    ImGui::SetCursorScreenPos(ImVec2(pos.x + 12.0f, row_y));
    ImGui::BeginDisabled(!available);
    if (ui::icon_button("##attach", ui::Icon::Plus, 34.0f, 18.0f, t.muted, 17.0f)) ImGui::OpenPopup("##attach_popup");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Attach an image or a file");
    ImGui::EndDisabled();

    ImGui::SetNextWindowPos(ImVec2(pos.x + 12.0f, row_y - 6.0f), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    ImGui::SetNextWindowSize(ImVec2(size.x - 24.0f, 0.0f));
    if (ImGui::BeginPopup("##attach_popup")) {
        ui::push_font(ui::semibold(), 14.0f);
        ImGui::TextUnformatted("Attach an image or a file");
        ui::pop_font();
        ImGui::TextDisabled("Type or paste its path. Claude Code reads it.");
        ImGui::TextDisabled("Or copy an image (a screenshot) or files and press Cmd/Ctrl+V in the chat.");
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        const bool go = ImGui::InputTextWithHint("##path", "/path/to/screenshot.png", attach_path_.data(), attach_path_.capacity() + 1,
                                                 ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue,
                                                 resize_callback, &attach_path_);
        if (go || ImGui::Button("Attach")) {
            std::string p = attach_path_;
            if (p.starts_with("~/")) {
                if (const char* home = std::getenv("HOME")) p = std::string(home) + p.substr(1);
            }
            std::error_code ec;
            if (std::filesystem::is_regular_file(p, ec)) {
                attachments_.push_back({p, {}, {}});
                attach_path_.clear();
                attach_error_.clear();
                ImGui::CloseCurrentPopup();
            } else {
                attach_error_ = "That file does not exist.";
            }
        }
        if (!attach_error_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
            ImGui::TextUnformatted(attach_error_.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::EndPopup();
    }

    // Model picker.
    const std::string choice = controller_.model_choice();
    std::string model_label = choice.empty() ? ui::pretty_model_name(controller_.chat().model()) : choice;
    if (choice == "opus") model_label = "Claude Opus";
    if (choice == "sonnet") model_label = "Claude Sonnet";
    if (choice == "haiku") model_label = "Claude Haiku";
    if (model_label.empty()) model_label = "Claude Opus 5.5";  // Claude Code's default until the first reply names the model
    const float label_w = text_width(model_label, 14.0f);
    const float picker_w = label_w + 56.0f;
    ImGui::SetCursorScreenPos(ImVec2(pos.x + 54.0f, row_y));
    ImGui::BeginDisabled(!available);
    ImGui::InvisibleButton("##model", ImVec2(picker_w, 34.0f));
    const bool picker_hover = ImGui::IsItemHovered();
    if (ImGui::IsItemClicked()) ImGui::OpenPopup("##model_popup");
    ImGui::EndDisabled();
    if (picker_hover) dl->AddRectFilled(ImVec2(pos.x + 54.0f, row_y), ImVec2(pos.x + 54.0f + picker_w, row_y + 34.0f), t.hover, 17.0f);
    draw_text(dl, ImVec2(pos.x + 54.0f + 12.0f, row_y + 8.0f), t.muted, model_label, 14.0f);
    ui::draw_icon(dl, ui::Icon::ChevronDown, ImVec2(pos.x + 54.0f + picker_w - 16.0f, row_y + 17.0f), 11.0f, t.muted, 1.4f);
    ImGui::SetNextWindowPos(ImVec2(pos.x + 54.0f, row_y - 6.0f), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    if (ImGui::BeginPopup("##model_popup")) {
        struct Option {
            const char* label;
            const char* value;
        };
        static constexpr Option kOptions[] = {{"Default model", ""}, {"Opus (most capable)", "opus"}, {"Sonnet (fast)", "sonnet"}, {"Haiku (fastest)", "haiku"}};
        for (const Option& o : kOptions) {
            if (ImGui::Selectable(o.label, choice == o.value, 0, ImVec2(210.0f, 0.0f))) controller_.set_model_choice(o.value);
        }
        ImGui::EndPopup();
    }

    // Fidelity picker: how closely a reference is followed.
    const Fidelity fidelity = controller_.fidelity();
    const std::string fidelity_label = fidelity == Fidelity::Faithful ? "Faithful" : "Free";
    const float fid_x = pos.x + 54.0f + picker_w + 4.0f;
    const float fid_w = text_width(fidelity_label, 14.0f) + 56.0f;
    ImGui::SetCursorScreenPos(ImVec2(fid_x, row_y));
    ImGui::BeginDisabled(!available);
    ImGui::InvisibleButton("##fidelity", ImVec2(fid_w, 34.0f));
    const bool fid_hover = ImGui::IsItemHovered();
    if (fid_hover) ImGui::SetTooltip("How closely Claude follows a reference (image, sketch, element)");
    if (ImGui::IsItemClicked()) ImGui::OpenPopup("##fidelity_popup");
    ImGui::EndDisabled();
    if (fid_hover) dl->AddRectFilled(ImVec2(fid_x, row_y), ImVec2(fid_x + fid_w, row_y + 34.0f), t.hover, 17.0f);
    draw_text(dl, ImVec2(fid_x + 12.0f, row_y + 8.0f), t.muted, fidelity_label, 14.0f);
    ui::draw_icon(dl, ui::Icon::ChevronDown, ImVec2(fid_x + fid_w - 16.0f, row_y + 17.0f), 11.0f, t.muted, 1.4f);
    ImGui::SetNextWindowPos(ImVec2(fid_x, row_y - 6.0f), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    if (ImGui::BeginPopup("##fidelity_popup")) {
        if (ImGui::Selectable("Faithful: only what the reference shows", fidelity == Fidelity::Faithful, 0, ImVec2(300.0f, 0.0f))) {
            controller_.set_fidelity(Fidelity::Faithful);
        }
        if (ImGui::Selectable("Free: may add details", fidelity == Fidelity::Free, 0, ImVec2(300.0f, 0.0f))) {
            controller_.set_fidelity(Fidelity::Free);
        }
        ImGui::EndPopup();
    }

    // Send / stop.
    const float send = 36.0f;
    const ImVec2 sp(pos.x + size.x - 12.0f - send, row_y - 1.0f);
    const bool has_text = !input_.empty() && input_.find_first_not_of(" \n") != std::string::npos;
    ImGui::SetCursorScreenPos(sp);
    ImGui::BeginDisabled(!available);
    ImGui::InvisibleButton("##send", ImVec2(send, send));
    const bool send_clicked = ImGui::IsItemClicked();
    ImGui::EndDisabled();
    const bool active = running || (has_text && available);
    dl->AddCircleFilled(ImVec2(sp.x + send * 0.5f, sp.y + send * 0.5f), send * 0.5f, active ? t.send_active : t.send_idle, 32);
    ui::draw_icon(dl, running ? ui::Icon::Stop : ui::Icon::ArrowUp, ImVec2(sp.x + send * 0.5f, sp.y + send * 0.5f), 17.0f,
                  IM_COL32(255, 255, 255, 255), 2.0f);
    if (send_clicked) {
        if (running) {
            controller_.stop(now);
        } else if (submit(now)) {
            focus_input_ = true;
        }
    }
}

// ---- Attachments -------------------------------------------------------------------------------

ChatPanel::~ChatPanel() {
    if (images_.destroy) {
        for (auto& [path, pic] : pictures_) images_.destroy(pic.texture);
    }
}

const ChatPanel::Picture* ChatPanel::picture(const std::string& path) {
    if (!images_.create || !is_image_path(path)) return nullptr;
    if (auto it = pictures_.find(path); it != pictures_.end()) return &it->second;
    Picture& pic = pictures_[path];
    ImageRgba8 image;
    if (!decode(read_bytes(path), image) || image.width > 16384 || image.height > 16384) {
        pic.failed = true;
        return &pic;
    }
    pic.texture = images_.create(image.width, image.height, image.mips[0].data());
    pic.width = image.width;
    pic.height = image.height;
    pic.failed = pic.texture == 0;
    return &pic;
}

void ChatPanel::forget_picture(const std::string& path) {
    const auto it = pictures_.find(path);
    if (it == pictures_.end()) return;
    if (images_.destroy) images_.destroy(it->second.texture);
    pictures_.erase(it);
}

void ChatPanel::release_unused_pictures() {
    for (auto it = pictures_.begin(); it != pictures_.end();) {
        bool used = drawing_.is_open() && drawing_index_ < attachments_.size() && attachments_[drawing_index_].source() == it->first;
        for (const Attachment& a : attachments_) used = used || a.path == it->first || a.original == it->first;
        if (used) {
            ++it;
            continue;
        }
        if (images_.destroy) images_.destroy(it->second.texture);
        it = pictures_.erase(it);
    }
}

std::filesystem::path ChatPanel::attachment_file(const std::string& stem, const std::string& reuse) const {
    const std::filesystem::path dir = controller_.game_folder() / ".editor" / "attachments";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::filesystem::path p = dir / (stem + ".png");
    for (int n = 2; std::filesystem::exists(p, ec) && p.string() != reuse; ++n) p = dir / (stem + "-" + std::to_string(n) + ".png");
    return p;
}

bool ChatPanel::paste_attachment() {
    Platform::ClipboardAttachment clip = Platform::clipboard_attachment();
    if (clip.empty()) return false;  // text: the text field pastes it
    paste_error_.clear();
    std::error_code ec;
    for (const std::string& f : clip.files) {
        if (std::filesystem::is_regular_file(f, ec)) {
            attachments_.push_back({f, {}, {}});
        } else {
            paste_error_ = "Folders cannot be attached, only files.";
        }
    }
    if (!clip.image.empty()) {
        ImageRgba8 image;
        if (!decode(clip.image, image)) {
            paste_error_ = "The image on the clipboard could not be read.";
        } else {
            char stamp[32];
            const std::time_t now = std::time(nullptr);
            std::tm tm{};
#if defined(_WIN32)
            localtime_s(&tm, &now);
#else
            localtime_r(&now, &tm);
#endif
            std::strftime(stamp, sizeof(stamp), "paste-%Y%m%d-%H%M%S", &tm);
            const std::filesystem::path out = attachment_file(stamp);
            std::string error;
            static constexpr std::uint8_t kPng[] = {0x89, 'P', 'N', 'G'};
            bool ok = false;
            if (clip.image.size() > 8 && std::equal(std::begin(kPng), std::end(kPng), clip.image.begin())) {
                std::ofstream f(out, std::ios::binary);
                ok = static_cast<bool>(f.write(reinterpret_cast<const char*>(clip.image.data()), static_cast<std::streamsize>(clip.image.size())));
            } else {
                ok = write_png_rgba8(out, image.width, image.height, image.mips[0].data(), image.width * 4, error);
            }
            if (ok) {
                attachments_.push_back({out.string(), {}, {}});
            } else {
                paste_error_ = "The pasted image could not be saved in .editor/attachments.";
            }
        }
    }
    if (!paste_error_.empty()) {
        ENGINE_LOG_WARN("Chat: {}", paste_error_);
        paste_error_until_ = ImGui::GetTime() + 4.0;
    }
    return true;
}

void ChatPanel::open_drawing(std::size_t index) {
    if (index >= attachments_.size()) return;
    const Attachment& a = attachments_[index];
    const Picture* pic = picture(a.source());
    if (pic == nullptr || pic->failed) return;
    drawing_index_ = index;
    drawing_.open(pic->texture, pic->width, pic->height, a.shapes, std::filesystem::path(a.source()).filename().string());
}

void ChatPanel::finish_drawing() {
    if (drawing_index_ >= attachments_.size()) return;
    Attachment& a = attachments_[drawing_index_];
    const std::vector<AnnotationShape>& shapes = drawing_.shapes();
    if (shapes.empty()) {  // everything was erased: back to the image as it was
        if (!a.original.empty()) a.path = a.original;
        a.original.clear();
        a.shapes.clear();
        return;
    }
    const std::string source = a.source();
    ImageRgba8 image;
    if (!decode(read_bytes(source), image)) {
        paste_error_ = "The image could not be read again to save the drawing.";
        paste_error_until_ = ImGui::GetTime() + 4.0;
        return;
    }
    burn_annotations(image, shapes);
    // Drawing again on the same attachment rewrites its drawn copy instead of adding another.
    const std::filesystem::path out = attachment_file(std::filesystem::path(source).stem().string() + "-drawn", a.original.empty() ? "" : a.path);
    std::string error;
    if (!write_png_rgba8(out, image.width, image.height, image.mips[0].data(), image.width * 4, error)) {
        paste_error_ = "The drawing could not be saved: " + error;
        paste_error_until_ = ImGui::GetTime() + 4.0;
        return;
    }
    forget_picture(out.string());  // its thumbnail shows the new drawing
    a.original = source;
    a.path = out.string();
    a.shapes = shapes;
}

void ChatPanel::draw_attachments(ImVec2 pos, ImVec2 size) {
    const ui::Theme& t = ui::theme();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float x = pos.x;
    for (std::size_t i = 0; i < attachments_.size(); ++i) {
        const Attachment& a = attachments_[i];
        const Picture* pic = picture(a.path);
        const bool image = pic != nullptr && !pic->failed;
        const std::string name = fit_text(std::filesystem::path(a.path).filename().string(), kSmallSize, 110.0f);
        const float lead = image ? 38.0f : 28.0f;
        const float w = lead + text_width(name, kSmallSize) + 28.0f;
        if (x + w > pos.x + size.x && i > 0) {
            draw_text(dl, ImVec2(x + 2.0f, pos.y + 9.0f), t.faint, "+" + std::to_string(attachments_.size() - i), kSmallSize);
            break;
        }
        const ImVec2 p0(x, pos.y), p1(x + w, pos.y + kChipHeight);
        ImGui::PushID(static_cast<int>(i));
        ImGui::SetCursorScreenPos(p0);
        ImGui::InvisibleButton("##open", ImVec2(w - 24.0f, kChipHeight));
        const bool body_hover = ImGui::IsItemHovered();
        const bool open = ImGui::IsItemClicked() && image;
        if (body_hover) {
            ImGui::SetTooltip("%s", !image ? a.path.c_str()
                                           : (a.shapes.empty() ? "Click to draw on the image" : "Click to change the drawing"));
        }
        ImGui::SetCursorScreenPos(ImVec2(x + w - 24.0f, pos.y + (kChipHeight - 22.0f) * 0.5f));
        ImGui::InvisibleButton("##rm", ImVec2(22.0f, 22.0f));
        const bool rm_hover = ImGui::IsItemHovered();
        const bool remove = ImGui::IsItemClicked();
        ImGui::PopID();

        dl->AddRectFilled(p0, p1, t.bubble, 10.0f);
        if (body_hover && image) dl->AddRect(p0, p1, t.faint, 10.0f, 0, 1.0f);
        if (image) {
            // A square thumbnail of the middle of the image.
            const float aspect = static_cast<float>(pic->width) / static_cast<float>(std::max(pic->height, 1u));
            ImVec2 uv0(0, 0), uv1(1, 1);
            if (aspect > 1.0f) {
                uv0.x = 0.5f - 0.5f / aspect;
                uv1.x = 0.5f + 0.5f / aspect;
            } else {
                uv0.y = 0.5f - 0.5f * aspect;
                uv1.y = 0.5f + 0.5f * aspect;
            }
            dl->AddImageRounded(ImTextureRef(static_cast<ImTextureID>(pic->texture)), ImVec2(x + 4.0f, pos.y + 4.0f),
                                ImVec2(x + kChipHeight - 4.0f, pos.y + kChipHeight - 4.0f), uv0, uv1, IM_COL32_WHITE, 7.0f);
        } else {
            ui::draw_icon(dl, ui::Icon::File, ImVec2(x + 15.0f, pos.y + kChipHeight * 0.5f), 13.0f, t.muted, 1.2f);
        }
        draw_text(dl, ImVec2(x + lead, pos.y + (kChipHeight - kSmallSize) * 0.5f - 2.0f), t.muted, name, kSmallSize);
        ui::draw_icon(dl, ui::Icon::Close, ImVec2(x + w - 13.0f, pos.y + kChipHeight * 0.5f), 11.0f, rm_hover ? t.text : t.faint, 1.4f);
        if (remove) {
            attachments_.erase(attachments_.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
        if (open) open_drawing(i);
        x += w + 6.0f;
    }
}

void ChatPanel::draw(ImVec2 pos, ImVec2 size, double now) {
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("##chat_panel", nullptr, flags);
    ImGui::PopStyleVar();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pos, ImVec2(pos.x + size.x, pos.y + size.y), ui::theme().panel, 16.0f);

    draw_header(pos, size.x);
    const float input_h = kInputHeight + (attachments_.empty() ? 0.0f : kChipHeight + 6.0f);
    const ImVec2 input_pos(pos.x + kPad - 2.0f, pos.y + size.y - input_h - kPad + 2.0f);
    const ImVec2 input_size(size.x - 2.0f * kPad + 4.0f, input_h);
    draw_messages(ImVec2(pos.x, pos.y + kHeaderHeight), ImVec2(size.x, input_pos.y - pos.y - kHeaderHeight - 4.0f), now);
    draw_input(input_pos, input_size, now);
    if (!paste_error_.empty() && ImGui::GetTime() < paste_error_until_) {
        draw_text(dl, ImVec2(input_pos.x + 14.0f, input_pos.y - 20.0f), ui::theme().error_text, paste_error_, kSmallSize);
    }
    ImGui::End();

    switch (drawing_.draw()) {
        case AnnotateWindow::Result::Done: finish_drawing(); break;
        case AnnotateWindow::Result::Cancelled:
        case AnnotateWindow::Result::None: break;
    }
    release_unused_pictures();
}

}  // namespace engine::editor
