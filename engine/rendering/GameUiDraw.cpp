// The game UI's fonts, images and drawing (DebugOverlay::build_game_ui): the draw commands
// of a ui::UiFrame (engine/ui/UiContext.h) become ImGui draw-list primitives in the
// background draw list, so the HUD text and the debug windows stay on top.

#include <algorithm>
#include <cmath>
#include <cstring>

#include <imgui.h>
#include <imgui_internal.h>

#include "assets/TextureLoader.h"
#include "core/Log.h"
#include "platform/FileSystem.h"
#include "rendering/DebugOverlay.h"

namespace engine {
namespace {

// Latin, Latin-1 (Spanish, French, German...), Latin Extended-A, general punctuation,
// arrows and geometric shapes.
const ImWchar kGameRanges[] = {0x0020, 0x00FF, 0x0100, 0x017F, 0x2010, 0x205E, 0x2190, 0x21FF, 0x25A0, 0x25FF, 0};

ImU32 to_u32(const ui::Color& c) {
    const auto b = [](float v) { return static_cast<ImU32>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
    return IM_COL32(b(c.r), b(c.g), b(c.b), b(c.a));
}

ImTextureID to_imgui_id(rhi::TextureHandle h) {
    return (static_cast<ImTextureID>(h.index) << 32) | static_cast<ImTextureID>(h.generation);
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Inline color markup in text: "{#rrggbb}" or "{#rrggbbaa}" switches the color, "{}" goes back
// to the text's own color. Returns the length of the tag at `p` (0 = not a tag) and the color.
std::size_t parse_tag(std::string_view s, std::size_t p, bool& reset, ImU32& color) {
    if (s[p] != '{') return 0;
    if (p + 1 < s.size() && s[p + 1] == '}') {
        reset = true;
        return 2;
    }
    if (p + 1 >= s.size() || s[p + 1] != '#') return 0;
    std::size_t end = p + 2;
    while (end < s.size() && hex_digit(s[end]) >= 0) ++end;
    const std::size_t digits = end - (p + 2);
    if (end >= s.size() || s[end] != '}' || (digits != 6 && digits != 8)) return 0;
    std::uint32_t v[4] = {0, 0, 0, 255};
    for (std::size_t i = 0; i < digits / 2; ++i) {
        v[i] = static_cast<std::uint32_t>(hex_digit(s[p + 2 + 2 * i]) * 16 + hex_digit(s[p + 3 + 2 * i]));
    }
    reset = false;
    color = IM_COL32(v[0], v[1], v[2], v[3]);
    return end + 1 - p;
}

bool has_markup(std::string_view s) {
    for (std::size_t i = 0; i < s.size(); ++i) {
        bool reset = false;
        ImU32 c = 0;
        if (parse_tag(s, i, reset, c) > 0) return true;
    }
    return false;
}

// Width of one line without its markup.
float line_width(ImFont* font, float size, std::string_view line) {
    float w = 0.0f;
    std::size_t run = 0;
    for (std::size_t i = 0; i <= line.size(); ++i) {
        bool reset = false;
        ImU32 c = 0;
        const std::size_t tag = i < line.size() ? parse_tag(line, i, reset, c) : 0;
        if (i == line.size() || tag > 0) {
            if (i > run) w += font->CalcTextSizeA(size, FLT_MAX, 0.0f, line.data() + run, line.data() + i).x;
            if (tag > 0) {
                i += tag - 1;
                run = i + 1;
            }
        }
    }
    return w;
}

// Draws one line with markup; `base` is the line's own color, `alpha` scales the tag colors.
void draw_line(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, std::string_view line, ImU32 base, float alpha,
               bool plain_color) {
    ImU32 color = base;
    std::size_t run = 0;
    for (std::size_t i = 0; i <= line.size(); ++i) {
        bool reset = false;
        ImU32 c = 0;
        const std::size_t tag = i < line.size() ? parse_tag(line, i, reset, c) : 0;
        if (i == line.size() || tag > 0) {
            if (i > run) {
                const char* b = line.data() + run;
                const char* e = line.data() + i;
                dl->AddText(font, size, pos, color, b, e);
                pos.x += font->CalcTextSizeA(size, FLT_MAX, 0.0f, b, e).x;
            }
            if (tag > 0) {
                if (!plain_color) {
                    if (reset) {
                        color = base;
                    } else {
                        const float a = static_cast<float>((c >> IM_COL32_A_SHIFT) & 0xFF) * alpha;
                        color = (c & ~IM_COL32_A_MASK) | (static_cast<ImU32>(std::clamp(a, 0.0f, 255.0f)) << IM_COL32_A_SHIFT);
                    }
                }
                i += tag - 1;
                run = i + 1;
            }
        }
    }
}

}  // namespace

bool DebugOverlay::load_game_ui(const GameUiAssets& assets, float scale) {
    ImGuiIO& io = ImGui::GetIO();
    game_fonts_.clear();
    game_fonts_.resize(assets.fonts.size());
    for (std::size_t i = 0; i < assets.fonts.size(); ++i) {
        const GameUiFont& f = assets.fonts[i];
        std::error_code ec;
        const bool exists = std::filesystem::is_regular_file(f.path, ec);
        if (!exists) ENGINE_LOG_WARN("Game UI font '{}': {} not found; using the built-in font", f.name, f.path.string());
        std::vector<float> sizes = f.sizes;
        if (sizes.empty()) sizes = {16.0f, 26.0f, 42.0f};
        std::sort(sizes.begin(), sizes.end());
        for (float points : sizes) {
            ImFontConfig cfg;
            cfg.SizePixels = std::round(std::clamp(points, 6.0f, 200.0f) * scale);
            cfg.GlyphRanges = kGameRanges;
            ImFont* font = nullptr;
            if (exists) font = io.Fonts->AddFontFromFileTTF(f.path.string().c_str(), cfg.SizePixels, &cfg, kGameRanges);
            if (font == nullptr) {
                cfg.GlyphRanges = nullptr;
                font = io.Fonts->AddFontDefault(&cfg);
            }
            game_fonts_[i].push_back({font, cfg.SizePixels});
        }
    }
    return true;
}

bool DebugOverlay::upload_game_ui_images(const GameUiAssets& assets) {
    std::size_t bytes = 0;
    for (const GameUiImage& img : assets.images) {
        std::string error;
        auto data = fs::read_text_file(img.path, error);  // the bytes, as a string
        if (!data) {
            ENGINE_LOG_WARN("Game UI image {}: {}", img.key, error);
            continue;
        }
        TextureData tex;
        if (!decode_texture(std::as_bytes(std::span(data->data(), data->size())), true, TranscodeTarget::RGBA8, tex, error)) {
            ENGINE_LOG_WARN("Game UI image {}: {}", img.key, error);
            continue;
        }
        rhi::TextureDesc td;
        td.width = tex.width;
        td.height = tex.height;
        td.mip_levels = static_cast<std::uint32_t>(tex.mips.size());
        td.format = tex.format;
        td.usage = rhi::TextureUsage::Sampled;
        td.debug_name = "Game UI image";
        std::vector<rhi::TextureMipData> mips;
        for (const auto& m : tex.mips) mips.push_back({m.data(), 0});
        const rhi::TextureHandle h = device_->create_texture(td, mips);
        if (!h.valid()) {
            ENGINE_LOG_WARN("Game UI image {}: the texture could not be created", img.key);
            continue;
        }
        bytes += tex.byte_size();
        ui_images_[img.key] = h;
    }
    if (!assets.images.empty()) {
        ENGINE_LOG_INFO("Game UI: {} images ({:.1f} MB), {} fonts", ui_images_.size(),
                        static_cast<double>(bytes) / (1024.0 * 1024.0), assets.fonts.size());
    }
    return true;
}

void* DebugOverlay::game_font(std::uint8_t index, float pixels) const {
    if (game_fonts_.empty()) {
        // No game fonts: the overlay's two built-in bakes (13 and 26 points).
        ImGuiIO& io = ImGui::GetIO();
        return pixels > 16.0f * content_scale_ && hud_font_ != nullptr ? hud_font_ : io.Fonts->Fonts[0];
    }
    const auto& bakes = game_fonts_[index < game_fonts_.size() ? index : 0];
    if (bakes.empty()) return ImGui::GetIO().Fonts->Fonts[0];
    // The smallest bake at least this large (downscaling stays sharp), else the largest.
    for (const FontBake& b : bakes) {
        if (b.pixels >= pixels * 0.92f) return b.font;
    }
    return bakes.back().font;
}

void DebugOverlay::build_game_ui(const ui::UiFrame& frame) {
    if (frame.empty() || context_ == nullptr) return;
    const ImGuiIO& io = ImGui::GetIO();
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const bool in_rect = game_rect_[2] > 0.0f;
    const ImVec2 origin(in_rect ? game_rect_[0] : 0.0f, in_rect ? game_rect_[1] : 0.0f);
    const ImVec2 view_max(origin.x + (in_rect ? game_rect_[2] : io.DisplaySize.x),
                          origin.y + (in_rect ? game_rect_[3] : io.DisplaySize.y));
    const float density = std::max(io.DisplayFramebufferScale.x, 1.0f);
    const auto snap = [density](float v) { return std::round(v * density) / density; };
    const auto p0 = [&](const ui::Rect& r) { return ImVec2(origin.x + r.x, origin.y + r.y); };
    const auto p1 = [&](const ui::Rect& r) { return ImVec2(origin.x + r.x + r.w, origin.y + r.y + r.h); };

    dl->PushClipRect(origin, view_max, true);
    int clips = 0;
    for (const ui::DrawCmd& c : frame.cmds) {
        switch (c.type) {
            case ui::CmdType::Rect: {
                const ImVec2 a = p0(c.rect), b = p1(c.rect);
                const float radius = std::min(c.radius, std::min(c.rect.w, c.rect.h) * 0.5f);
                if (c.shadow > 0.0f && c.shadow_color.a > 0.0f) {
                    // Soft shadow: rounded rectangles growing outward, fading out.
                    constexpr int kLayers = 5;
                    const float drop = c.shadow * 0.35f;
                    for (int i = kLayers; i >= 1; --i) {
                        const float g = c.shadow * static_cast<float>(i) / kLayers;
                        ui::Color sc = c.shadow_color;
                        sc.a *= 0.22f * (1.0f - static_cast<float>(i - 1) / kLayers);
                        dl->AddRectFilled(ImVec2(a.x - g, a.y - g + drop), ImVec2(b.x + g, b.y + g + drop), to_u32(sc),
                                          radius + g);
                    }
                }
                if (c.fill.a > 0.0f) {
                    const int start = dl->VtxBuffer.Size;
                    dl->AddRectFilled(a, b, to_u32(c.fill), radius);
                    if (c.fill2.a >= 0.0f) {
                        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, start, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y),
                                                                      to_u32(c.fill), to_u32(c.fill2));
                    }
                }
                if (c.border_width > 0.0f && c.border.a > 0.0f) {
                    const float h = c.border_width * 0.5f;
                    dl->AddRect(ImVec2(a.x + h, a.y + h), ImVec2(b.x - h, b.y - h), to_u32(c.border),
                                std::max(0.0f, radius - h), 0, c.border_width);
                }
                break;
            }
            case ui::CmdType::Text: {
                const std::string_view text = frame.str(c);
                if (text.empty() || c.font_size <= 0.0f) break;
                auto* font = static_cast<ImFont*>(game_font(c.font, c.font_size * density));
                const float size = c.font_size;
                const float line_h = size * 1.2f;
                const bool markup = has_markup(text);
                if (c.wrap > 0.0f && !markup) {
                    // Wrapped text: left-aligned in its box, vertically aligned as a block.
                    const ImVec2 ts = font->CalcTextSizeA(size, FLT_MAX, c.wrap, text.data(), text.data() + text.size());
                    const ImVec2 pos(snap(origin.x + c.rect.x),
                                     snap(origin.y + c.rect.y + (c.rect.h - ts.y) * c.align.y));
                    if (c.shadow > 0.0f) {
                        dl->AddText(font, size, ImVec2(pos.x + c.shadow, pos.y + c.shadow), to_u32(c.shadow_color),
                                    text.data(), text.data() + text.size(), c.wrap);
                    }
                    dl->AddText(font, size, pos, to_u32(c.fill), text.data(), text.data() + text.size(), c.wrap);
                    break;
                }
                int lines = 1;
                for (char ch : text) lines += ch == '\n' ? 1 : 0;
                const float block_h = line_h * static_cast<float>(lines) - (line_h - size);
                float y = origin.y + c.rect.y + (c.rect.h - block_h) * c.align.y;
                const ImU32 col = to_u32(c.fill);
                const ImU32 shadow_col = to_u32(c.shadow_color);
                std::size_t begin = 0;
                while (begin <= text.size()) {
                    std::size_t end = text.find('\n', begin);
                    if (end == std::string_view::npos) end = text.size();
                    const std::string_view line = text.substr(begin, end - begin);
                    const float w = markup ? line_width(font, size, line)
                                           : font->CalcTextSizeA(size, FLT_MAX, 0.0f, line.data(), line.data() + line.size()).x;
                    const ImVec2 pos(snap(origin.x + c.rect.x + (c.rect.w - w) * c.align.x), snap(y));
                    if (c.outline > 0.0f) {
                        const float o = c.outline;
                        static const float kDirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                                          {0.7f, 0.7f}, {-0.7f, 0.7f}, {0.7f, -0.7f}, {-0.7f, -0.7f}};
                        for (const auto& d : kDirs) {
                            draw_line(dl, font, size, ImVec2(pos.x + d[0] * o, pos.y + d[1] * o), line, shadow_col,
                                      c.fill.a, true);
                        }
                    }
                    if (c.shadow > 0.0f) {
                        draw_line(dl, font, size, ImVec2(pos.x + c.shadow, pos.y + c.shadow), line, shadow_col, c.fill.a,
                                  true);
                    }
                    draw_line(dl, font, size, pos, line, col, c.fill.a, false);
                    y += line_h;
                    begin = end + 1;
                }
                break;
            }
            case ui::CmdType::Image: {
                const std::string key(frame.str(c));
                const auto it = ui_images_.find(key);
                const ImVec2 a = p0(c.rect), b = p1(c.rect);
                if (it == ui_images_.end()) {
                    if (std::find(missing_images_.begin(), missing_images_.end(), key) == missing_images_.end()) {
                        ENGINE_LOG_WARN("Game UI: no image '{}' (images load at startup from game.json ui.images)", key);
                        missing_images_.push_back(key);
                    }
                    dl->AddRectFilled(a, b, IM_COL32(200, 40, 160, 120), c.radius);
                    break;
                }
                const ImTextureRef tex(to_imgui_id(it->second));
                if (c.radius > 0.0f) {
                    dl->AddImageRounded(tex, a, b, ImVec2(0, 0), ImVec2(1, 1), to_u32(c.fill), c.radius);
                } else {
                    dl->AddImage(tex, a, b, ImVec2(0, 0), ImVec2(1, 1), to_u32(c.fill));
                }
                break;
            }
            case ui::CmdType::Circle: {
                const ImVec2 a = p0(c.rect), b = p1(c.rect);
                const ImVec2 center((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
                const float r = std::min(c.rect.w, c.rect.h) * 0.5f;
                if (c.fill.a > 0.0f) dl->AddCircleFilled(center, r, to_u32(c.fill));
                if (c.border_width > 0.0f && c.border.a > 0.0f) {
                    dl->AddCircle(center, r - c.border_width * 0.5f, to_u32(c.border), 0, c.border_width);
                }
                break;
            }
            case ui::CmdType::Pie: {
                const ImVec2 a = p0(c.rect), b = p1(c.rect);
                const ImVec2 center((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
                const float r = std::min(c.rect.w, c.rect.h) * 0.5f;
                const float start = -IM_PI * 0.5f;
                const float end = start + 2.0f * IM_PI * c.amount;
                // Convex pieces of at most a quarter turn, without anti-aliased seams between them.
                const ImDrawListFlags flags = dl->Flags;
                dl->Flags &= ~ImDrawListFlags_AntiAliasedFill;
                for (float a0 = start; a0 < end - 1e-4f; a0 += IM_PI * 0.5f) {
                    const float a1 = std::min(end, a0 + IM_PI * 0.5f);
                    dl->PathLineTo(center);
                    dl->PathArcTo(center, r, a0, a1, std::max(2, static_cast<int>((a1 - a0) / (IM_PI * 2.0f) * 64.0f)));
                    dl->PathFillConvex(to_u32(c.fill));
                }
                dl->Flags = flags;
                break;
            }
            case ui::CmdType::PushClip:
                dl->PushClipRect(p0(c.rect), p1(c.rect), true);
                ++clips;
                break;
            case ui::CmdType::PopClip:
                if (clips > 0) {
                    dl->PopClipRect();
                    --clips;
                }
                break;
        }
    }
    while (clips-- > 0) dl->PopClipRect();
    dl->PopClipRect();
}

}  // namespace engine
