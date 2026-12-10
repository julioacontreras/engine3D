#include "editor/ChatPanel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "editor/EditorUi.h"
#include "editor/MarkdownView.h"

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
                              static_cast<std::size_t>(m.count) * 4000;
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
            ImGui::TextDisabled("No earlier chats in this game yet.");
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
            "The game on the right works without it.");
        y += layout_markdown(blocks, ImVec2(pos.x, y), width, default_markdown_style(), true);
        return;
    }
    const std::vector<MdBlock> blocks = parse_markdown(
        "**Describe a change to your game.** Claude Code edits the files of this game and the game on the right "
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
    if (controller_.send(text, attachments_, now)) {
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
        float x = pos.x + 16.0f;
        for (std::size_t i = 0; i < attachments_.size(); ++i) {
            const std::string name = fit_text(std::filesystem::path(attachments_[i]).filename().string(), kSmallSize, 120.0f);
            const float w = text_width(name, kSmallSize) + 34.0f;
            if (x + w > pos.x + size.x - 12.0f) break;
            dl->AddRectFilled(ImVec2(x, pos.y + 10.0f), ImVec2(x + w, pos.y + 32.0f), t.bubble, 11.0f);
            draw_text(dl, ImVec2(x + 10.0f, pos.y + 13.0f), t.muted, name, kSmallSize);
            ImGui::SetCursorScreenPos(ImVec2(x + w - 22.0f, pos.y + 10.0f));
            ImGui::PushID(static_cast<int>(i));
            ImGui::InvisibleButton("##rm", ImVec2(22.0f, 22.0f));
            const bool hov = ImGui::IsItemHovered();
            const bool clicked = ImGui::IsItemClicked();
            ImGui::PopID();
            ui::draw_icon(dl, ui::Icon::Close, ImVec2(x + w - 11.0f, pos.y + 21.0f), 11.0f, hov ? t.text : t.faint, 1.4f);
            if (clicked) {
                attachments_.erase(attachments_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
            x += w + 6.0f;
        }
        text_y += 26.0f;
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
                attachments_.push_back(p);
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
    const float input_h = kInputHeight;
    const ImVec2 input_pos(pos.x + kPad - 2.0f, pos.y + size.y - input_h - kPad + 2.0f);
    const ImVec2 input_size(size.x - 2.0f * kPad + 4.0f, input_h);
    draw_messages(ImVec2(pos.x, pos.y + kHeaderHeight), ImVec2(size.x, input_pos.y - pos.y - kHeaderHeight - 4.0f), now);
    draw_input(input_pos, input_size, now);
    ImGui::End();
}

}  // namespace engine::editor
