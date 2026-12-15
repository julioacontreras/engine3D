#include "rendering/DebugOverlay.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <imgui.h>

#include "assets/Image.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "platform/Input.h"
#include "platform/Platform.h"
#include "rendering/RenderQuality.h"

namespace engine {
namespace {

ImTextureID to_imgui(rhi::TextureHandle h) {
    return (static_cast<ImTextureID>(h.index) << 32) | static_cast<ImTextureID>(h.generation);
}

rhi::TextureHandle from_imgui(ImTextureID id) {
    return rhi::TextureHandle{static_cast<std::uint32_t>(id >> 32), static_cast<std::uint32_t>(id & 0xFFFFFFFFu)};
}

ImGuiContext* ctx(void* p) { return static_cast<ImGuiContext*>(p); }

// Clipboard for the editor's chat (the text lives until the next call).
const char* get_clipboard(ImGuiContext*) {
    static std::string text;
    text = Platform::clipboard_text();
    return text.c_str();
}
void set_clipboard(ImGuiContext*, const char* text) { Platform::set_clipboard_text(text != nullptr ? text : ""); }

struct KeyMap {
    Key key;
    ImGuiKey imgui;
};
// The keys a text field needs: navigation, editing, and the letters behind the shortcuts
// (select all, copy, paste, cut, undo).
constexpr KeyMap kKeyMap[] = {
    {Key::Tab, ImGuiKey_Tab},         {Key::Left, ImGuiKey_LeftArrow},   {Key::Right, ImGuiKey_RightArrow},
    {Key::Up, ImGuiKey_UpArrow},      {Key::Down, ImGuiKey_DownArrow},   {Key::PageUp, ImGuiKey_PageUp},
    {Key::PageDown, ImGuiKey_PageDown}, {Key::Home, ImGuiKey_Home},      {Key::End, ImGuiKey_End},
    {Key::Delete, ImGuiKey_Delete},   {Key::Backspace, ImGuiKey_Backspace}, {Key::Enter, ImGuiKey_Enter},
    {Key::KeypadEnter, ImGuiKey_KeypadEnter}, {Key::Escape, ImGuiKey_Escape}, {Key::Space, ImGuiKey_Space},
    {Key::A, ImGuiKey_A}, {Key::C, ImGuiKey_C}, {Key::V, ImGuiKey_V}, {Key::X, ImGuiKey_X},
    {Key::Y, ImGuiKey_Y}, {Key::Z, ImGuiKey_Z},
};

}  // namespace

// ---- FrameHistory -------------------------------------------------------------------------

void FrameHistory::push(float cpu_ms, float gpu_ms) {
    cpu_[next_] = cpu_ms;
    gpu_[next_] = gpu_ms;
    next_ = (next_ + 1) % kSize;
    count_ = std::min(count_ + 1, kSize);
}

float FrameHistory::average(const std::array<float, kSize>& a) const {
    float sum = 0.0f;
    std::size_t n = 0;
    for (std::size_t i = 0; i < count_; ++i) {
        if (a[i] >= 0.0f) {
            sum += a[i];
            ++n;
        }
    }
    return n > 0 ? sum / static_cast<float>(n) : -1.0f;
}

float FrameHistory::worst(const std::array<float, kSize>& a) const {
    float w = -1.0f;
    for (std::size_t i = 0; i < count_; ++i) w = std::max(w, a[i]);
    return w;
}

// ---- DebugOverlay -------------------------------------------------------------------------

DebugOverlay::~DebugOverlay() { shutdown(); }

bool DebugOverlay::init(rhi::Device& device, rhi::Format color_format, rhi::Format depth_format,
                        float content_scale, const std::vector<UiFont>& ui_fonts, const GameUiAssets& game_ui) {
    device_ = &device;
    IMGUI_CHECKVERSION();
    ImGuiContext* context = ImGui::CreateContext();
    context_ = context;
    ImGui::SetCurrentContext(context);
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini in the working directory
    io.LogFilename = nullptr;
    io.BackendPlatformName = "engine";
    io.BackendRendererName = "engine_rhi";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;

    // Font atlas baked once at the display's pixel density and drawn at 13 points.
    // (ImGuiBackendFlags_RendererHasTextures is not set: the atlas never changes after init,
    // so no texture work happens in the frame loop.)
    const float scale = std::max(content_scale, 1.0f);
    ImFontConfig font;
    font.SizePixels = std::round(13.0f * scale);
    io.Fonts->AddFontDefault(&font);
    // HUD font: the same face baked at 26 points, so large game text stays crisp.
    ImFontConfig hud;
    hud.SizePixels = std::round(26.0f * scale);
    hud_font_ = io.Fonts->AddFontDefault(&hud);
    // Editor fonts (indices 2...): Latin, general punctuation, arrows and geometric shapes.
    static const ImWchar kRanges[] = {0x0020, 0x00FF, 0x0100, 0x017F, 0x2010, 0x205E, 0x2190, 0x21FF, 0x25A0, 0x25FF, 0};
    for (const UiFont& f : ui_fonts) {
        ImFontConfig cfg;
        cfg.SizePixels = std::round(f.size_points * scale);
        cfg.GlyphRanges = kRanges;
        ImFont* loaded = nullptr;
        std::error_code ec;
        if (std::filesystem::exists(f.path, ec)) {
            loaded = io.Fonts->AddFontFromFileTTF(f.path.string().c_str(), cfg.SizePixels, &cfg, kRanges);
        }
        if (loaded == nullptr) {
            ENGINE_LOG_WARN("Editor font {} not found; using the built-in font", f.path.string());
            cfg.GlyphRanges = nullptr;
            io.Fonts->AddFontDefault(&cfg);
        }
    }
    content_scale_ = scale;
    load_game_ui(game_ui, scale);
    if (!ui_fonts.empty()) {
        ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
        pio.Platform_GetClipboardTextFn = get_clipboard;
        pio.Platform_SetClipboardTextFn = set_clipboard;
    }
    ImGui::GetStyle().FontScaleMain = 1.0f / scale;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().WindowRounding = 4.0f;

    unsigned char* pixels = nullptr;
    int w = 0, h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    rhi::TextureDesc td;
    td.width = static_cast<std::uint32_t>(w);
    td.height = static_cast<std::uint32_t>(h);
    td.format = rhi::Format::RGBA8Unorm;
    td.usage = rhi::TextureUsage::Sampled;
    td.debug_name = "ImGui font atlas";
    const rhi::TextureMipData mip{pixels, 0};
    font_texture_ = device.create_texture(td, std::span(&mip, 1));
    if (!font_texture_.valid()) return false;
    io.Fonts->SetTexID(to_imgui(font_texture_));

    rhi::SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::ClampToEdge;
    sd.mip_filter = rhi::Filter::Nearest;
    sd.debug_name = "ImGui sampler";
    sampler_ = device.create_sampler(sd);

    if (!upload_game_ui_images(game_ui)) return false;

    shaders_ = device.load_shader_library("imgui");
    if (!shaders_.valid() || !sampler_.valid()) return false;

    rhi::GraphicsPipelineDesc pd;
    pd.debug_name = "ImGui";
    pd.vertex = {shaders_, "vertexMain"};
    pd.fragment = {shaders_, "fragmentMain"};
    pd.vertex_layout.buffer_count = 1;
    pd.vertex_layout.buffers[0] = {sizeof(ImDrawVert), rhi::VertexStepRate::PerVertex};
    pd.vertex_layout.attribute_count = 3;
    pd.vertex_layout.attributes[0] = {0, 0, rhi::Format::RG32Float, offsetof(ImDrawVert, pos)};
    pd.vertex_layout.attributes[1] = {1, 0, rhi::Format::RG32Float, offsetof(ImDrawVert, uv)};
    pd.vertex_layout.attributes[2] = {2, 0, rhi::Format::RGBA8Unorm, offsetof(ImDrawVert, col)};
    pd.cull_mode = rhi::CullMode::None;
    pd.depth = {false, false, rhi::CompareOp::Always};
    pd.color_count = 1;
    pd.color_formats[0] = color_format;
    pd.blend[0] = rhi::BlendState::alpha_blend();
    pd.depth_format = depth_format;
    pipeline_ = device.create_graphics_pipeline(pd);
    if (!pipeline_.valid()) return false;

    vertex_stride_ = sizeof(ImDrawVert);
    index_size_ = sizeof(ImDrawIdx);
    rhi::BufferDesc vb;
    vb.size = kMaxVertices * vertex_stride_ * device.frames_in_flight();
    vb.usage = rhi::BufferUsage::Vertex;
    vb.memory = rhi::MemoryType::Upload;
    vb.debug_name = "ImGui vertices";
    vertex_buffer_ = device.create_buffer(vb);
    rhi::BufferDesc ib = vb;
    ib.size = kMaxIndices * index_size_ * device.frames_in_flight();
    ib.usage = rhi::BufferUsage::Index;
    ib.debug_name = "ImGui indices";
    index_buffer_ = device.create_buffer(ib);
    if (!vertex_buffer_.valid() || !index_buffer_.valid()) return false;

    // Build one frame so ImGui's own buffers reach their working size before the loop.
    io.DisplaySize = ImVec2(1.0f, 1.0f);
    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    ImGui::EndFrame();
    return true;
}

std::uint64_t DebugOverlay::create_image(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba) {
    if (device_ == nullptr || rgba == nullptr || width == 0 || height == 0) return 0;
    ImageRgba8 image;
    image.width = width;
    image.height = height;
    image.mips.emplace_back(rgba, rgba + static_cast<std::size_t>(width) * height * 4);
    generate_mips(image, true);  // thumbnails are drawn much smaller than the image
    rhi::TextureDesc td;
    td.width = width;
    td.height = height;
    td.mip_levels = static_cast<std::uint32_t>(image.mips.size());
    td.format = rhi::Format::RGBA8Srgb;
    td.usage = rhi::TextureUsage::Sampled;
    td.debug_name = "Editor image";
    std::vector<rhi::TextureMipData> mips;
    for (const auto& m : image.mips) mips.push_back({m.data(), 0});
    const rhi::TextureHandle h = device_->create_texture(td, mips);
    if (!h.valid()) return 0;
    editor_images_.push_back(h);
    return to_imgui(h);
}

void DebugOverlay::destroy_image(std::uint64_t id) {
    if (device_ == nullptr || id == 0) return;
    const rhi::TextureHandle h = from_imgui(id);
    const auto it = std::find_if(editor_images_.begin(), editor_images_.end(),
                                 [&](rhi::TextureHandle t) { return t.index == h.index && t.generation == h.generation; });
    if (it == editor_images_.end()) return;
    device_->destroy(*it);
    editor_images_.erase(it);
}

void DebugOverlay::shutdown() {
    if (context_ != nullptr) {
        ImGui::DestroyContext(ctx(context_));
        context_ = nullptr;
    }
    if (device_ != nullptr) {
        if (pipeline_.valid()) device_->destroy(pipeline_);
        if (shaders_.valid()) device_->destroy(shaders_);
        if (font_texture_.valid()) device_->destroy(font_texture_);
        for (auto& [key, tex] : ui_images_) device_->destroy(tex);
        ui_images_.clear();
        for (rhi::TextureHandle tex : editor_images_) device_->destroy(tex);
        editor_images_.clear();
        game_fonts_.clear();
        if (sampler_.valid()) device_->destroy(sampler_);
        if (vertex_buffer_.valid()) device_->destroy(vertex_buffer_);
        if (index_buffer_.valid()) device_->destroy(index_buffer_);
        pipeline_ = {};
        shaders_ = {};
        font_texture_ = {};
        sampler_ = {};
        vertex_buffer_ = {};
        index_buffer_ = {};
        device_ = nullptr;
    }
}

void DebugOverlay::begin_frame(const Input& input, float dt, float width_points, float height_points,
                               float width_pixels, float height_pixels) {
    ENGINE_PROFILE_SCOPE("DebugOverlay::begin_frame");
    ImGui::SetCurrentContext(ctx(context_));
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(std::max(width_points, 1.0f), std::max(height_points, 1.0f));
    io.DisplayFramebufferScale = ImVec2(width_points > 0.0f ? width_pixels / width_points : 1.0f,
                                        height_points > 0.0f ? height_pixels / height_points : 1.0f);
    io.DeltaTime = dt > 0.0f ? dt : 1.0f / 120.0f;

    const Vec2f mouse = input.mouse_position();
    io.AddMousePosEvent(mouse.x, mouse.y);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, input.mouse_down(MouseButton::Left));
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, input.mouse_down(MouseButton::Right));
    io.AddMouseButtonEvent(ImGuiMouseButton_Middle, input.mouse_down(MouseButton::Middle));
    const Vec2f wheel = input.mouse_wheel();
    if (wheel.x != 0.0f || wheel.y != 0.0f) io.AddMouseWheelEvent(wheel.x, wheel.y);
    if (keyboard_enabled_) {
        io.AddKeyEvent(ImGuiMod_Ctrl, input.key_down(Key::LeftCtrl) || input.key_down(Key::RightCtrl));
        io.AddKeyEvent(ImGuiMod_Shift, input.key_down(Key::LeftShift) || input.key_down(Key::RightShift));
        io.AddKeyEvent(ImGuiMod_Alt, input.key_down(Key::LeftAlt) || input.key_down(Key::RightAlt));
        io.AddKeyEvent(ImGuiMod_Super, input.key_down(Key::LeftSuper) || input.key_down(Key::RightSuper));
        for (const KeyMap& m : kKeyMap) {
            if (input.key_pressed(m.key)) io.AddKeyEvent(m.imgui, true);
            if (!input.key_down(m.key) && (input.key_pressed(m.key) || input.key_released(m.key))) {
                io.AddKeyEvent(m.imgui, false);
            } else if (input.key_down(m.key)) {
                io.AddKeyEvent(m.imgui, true);
            }
        }
        const std::string_view text = input.text_input();
        if (!text.empty()) io.AddInputCharactersUTF8(std::string(text).c_str());
    }

    ImGui::NewFrame();
    frame_ready_ = false;
}

bool DebugOverlay::wants_mouse() const { return context_ != nullptr && ImGui::GetIO().WantCaptureMouse; }

void DebugOverlay::build_hud(std::string_view text, bool debug_windows) {
    if (text.empty()) return;
    const ImGuiIO& io = ImGui::GetIO();
    auto* font = static_cast<ImFont*>(hud_font_);
    ImGui::PushFont(font, font != nullptr ? font->LegacySize : 0.0f);
    // Panel width from the text, to decide whether it clears the stats window.
    const ImVec2 text_size = ImGui::CalcTextSize(text.data(), text.data() + text.size());
    const ImVec2 padding(18.0f, 8.0f);
    const float width = text_size.x + 2.0f * padding.x;
    const float left = (game_rect_[2] > 0.0f ? game_rect_[0] + game_rect_[2] * 0.5f : io.DisplaySize.x * 0.5f) - width * 0.5f;
    float top = 14.0f + (game_rect_[2] > 0.0f ? game_rect_[1] : 0.0f);
    if (debug_windows && stats_visible_ && left < stats_right_ + 10.0f) top = stats_bottom_ + 10.0f;

    const bool in_rect = game_rect_[2] > 0.0f;
    const float centre_x = in_rect ? game_rect_[0] + game_rect_[2] * 0.5f : io.DisplaySize.x * 0.5f;
    ImGui::SetNextWindowPos(ImVec2(centre_x, top), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.35f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoInputs;
    if (ImGui::Begin("Game HUD", nullptr, flags)) {
        // Centre each line in the panel.
        const char* begin = text.data();
        const char* end = text.data() + text.size();
        while (begin < end) {
            const char* line_end = begin;
            while (line_end < end && *line_end != '\n') ++line_end;
            const float line_width = ImGui::CalcTextSize(begin, line_end).x;
            ImGui::SetCursorPosX(padding.x + (text_size.x - line_width) * 0.5f);
            ImGui::TextUnformatted(begin, line_end);
            begin = line_end + 1;
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(3);
    ImGui::PopFont();
}

void DebugOverlay::build_physics_label(std::size_t lines, std::size_t drawn, bool truncated,
                                       const DebugLineStats& stats, std::string_view legend) {
    const ImGuiIO& io = ImGui::GetIO();
    const float rect_bottom = game_rect_[2] > 0.0f ? game_rect_[1] + game_rect_[3] : io.DisplaySize.y;
    ImGui::SetNextWindowPos(ImVec2(10.0f + game_rect_[0], rect_bottom - 10.0f), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoInputs;
    if (ImGui::Begin("Physics view", nullptr, flags)) {
        if (drawn < lines) {
            ImGui::Text("Physics view (U): %zu of %zu%s lines", drawn, lines, truncated ? "+" : "");
        } else if (truncated) {
            ImGui::Text("Physics view (U): %zu lines (capped)", lines);
        } else {
            ImGui::Text("Physics view (U): %zu lines", lines);
        }
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.78f, 0.80f, 0.84f, 1.0f));
        ImGui::Text("bodies %u (%u lines)   static: %u lines, %u triangles within %.0f m", stats.priority_bodies,
                    stats.priority_lines, stats.static_lines, stats.static_triangles,
                    static_cast<double>(stats.static_radius));
        if (stats.static_triangles_over_budget > 0) {
            ImGui::Text("%u near static triangles over the budget", stats.static_triangles_over_budget);
        }
        ImGui::Text("contacts %u   queries %u   build %.2f ms", stats.contacts, stats.queries,
                    static_cast<double>(stats.build_ms));
        ImGui::PopStyleColor();
        if (!legend.empty()) {
            ImGui::Separator();
            const char* begin = legend.data();
            const char* const end = begin + legend.size();
            while (begin < end) {
                const char* line_end = begin;
                while (line_end < end && *line_end != '\n') ++line_end;
                ImGui::TextUnformatted(begin, line_end);
                begin = line_end + 1;
            }
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
}

void DebugOverlay::build_stats_window(const FrameHistory& history, const OverlayInfo& info) {
    ImGui::SetNextWindowPos(ImVec2(10.0f + game_rect_[0], 10.0f + game_rect_[1]), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.65f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
    stats_visible_ = false;
    if (ImGui::Begin("Frame stats", nullptr, flags)) {
        const float cpu_avg = history.cpu_average();
        ImGui::Text("%s | %s", info.backend, info.device);
        ImGui::Text("Output %u x %u px | render %u x %u px | %s", info.width, info.height, info.render_width,
                    info.render_height, info.anti_aliasing);
        if (info.present[0] != '\0') ImGui::Text("Present %s", info.present);
        ImGui::Text("%u triangles | %u draws | %u shadow draws | %s", info.triangles, info.draws, info.shadow_draws,
                    info.camera);
        ImGui::Text("Culling %s: %u objects, %u instances drawn, %u in shadows", info.culling, info.cull_objects,
                    info.instances, info.shadow_instances);
        if (info.vgeo) {
            ImGui::Text("Clusters: %u objects, %u of %u drawn (%.2f M tri), %.2f M tri in shadows, %u retried | %.0f MB%s",
                        info.vgeo_objects, info.vgeo_clusters, info.vgeo_tested,
                        static_cast<double>(info.vgeo_triangles) * 1e-6, static_cast<double>(info.vgeo_shadow_triangles) * 1e-6,
                        info.vgeo_retried, static_cast<double>(info.vgeo_mb), info.vgeo_dropped > 0 ? " | lists full" : "");
            if (info.vgeo_visibility) {
                ImGui::Text("Visibility buffer: %u clusters (%.2f M tri) in software", info.vgeo_soft_clusters,
                            static_cast<double>(info.vgeo_soft_triangles) * 1e-6);
            }
        }
        if (info.particle_effects > 0) {
            ImGui::Text("Particles %u / %u | %u effects, %u emitters | %u dropped", info.particles_alive,
                        info.particle_pool, info.particle_instances, info.particle_emitters, info.particle_dropped);
            if (!info.particle_profile.empty()) {
                ImGui::TextUnformatted("Particle GPU time per effect (draw measured, sim by alive share):");
                ImGui::TextUnformatted(info.particle_profile.data(), info.particle_profile.data() + info.particle_profile.size());
            }
        }
        if (info.generated_models > 0) {
            ImGui::Text("Destruction: %u chunks drawn | %u generated models (%.1f MB)", info.chunk_instances,
                        info.generated_models, info.generated_mb);
        }
        if (info.model[0] != '\0') ImGui::Text("%s", info.model);
        if (info.environment[0] != '\0') ImGui::Text("Environment: %s", info.environment);
        ImGui::Text("GPU memory %.0f MB (material textures %.0f MB, %s)", info.gpu_memory_mb,
                    info.texture_memory_mb, info.texture_format);
        ImGui::Separator();
        ImGui::Text("FPS %.1f", cpu_avg > 0.0f ? 1000.0f / cpu_avg : 0.0f);
        ImGui::Text("Frame  avg %6.2f ms  worst %6.2f ms", cpu_avg, history.cpu_worst());
        const float gpu_avg = history.gpu_average();
        if (gpu_avg >= 0.0f) {
            ImGui::Text("GPU    avg %6.2f ms  worst %6.2f ms", gpu_avg, history.gpu_worst());
        } else {
            ImGui::TextUnformatted("GPU    (measuring)");
        }
        if (info.pass_count > 0) {
            for (std::size_t i = 0; i < info.pass_count; ++i) {
                if (i > 0) ImGui::SameLine();
                if (info.pass_ms[i] >= 0.0f) {
                    ImGui::TextDisabled("%s %.2f", info.pass_names[i], info.pass_ms[i]);
                } else {
                    ImGui::TextDisabled("%s -", info.pass_names[i]);  // not measured (no draws)
                }
            }
        }

        // Frame-time graph, 0..33.3 ms, with a line at the 16.6 ms target.
        constexpr float kMaxMs = 33.3f;
        const ImVec2 size(300.0f, 70.0f);
        // Until the ring is full, plot only the samples written so far.
        const bool full = history.count() == FrameHistory::kSize;
        ImGui::PlotLines("##frametime", history.cpu_samples(), static_cast<int>(history.count()),
                         full ? static_cast<int>(history.offset()) : 0, "frame time (last 240)", 0.0f, kMaxMs, size);
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        const float y = max.y - (max.y - min.y) * (16.6f / kMaxMs);
        ImGui::GetWindowDrawList()->AddLine(ImVec2(min.x, y), ImVec2(max.x, y), IM_COL32(255, 80, 80, 160));
        ImGui::TextDisabled("red line: 16.6 ms   F1: hide overlay");
        ImGui::TextDisabled("orbit camera: drag, wheel, WASDQE, F frame   F2: debug camera (debug builds)");
        const ImVec2 pos = ImGui::GetWindowPos(), extent = ImGui::GetWindowSize();
        stats_right_ = pos.x + extent.x;
        stats_bottom_ = pos.y + extent.y;
        stats_visible_ = true;
    }
    ImGui::End();
}

void DebugOverlay::build_settings_window(RenderSettings& s) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - 10.0f, 10.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.7f);
    ImGui::SetNextWindowCollapsed(true, ImGuiCond_FirstUseEver);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoMove;
    if (ImGui::Begin("Rendering", nullptr, flags)) {
        ImGui::PushItemWidth(180.0f);
        // The quality preset (RenderQuality.h): choosing one re-applies all its settings.
        static const char* kQualities[] = {"Low", "Medium (60 fps)", "High"};
        int quality = std::clamp(s.quality, 0, 2);
        if (ImGui::Combo("Quality", &quality, kQualities, 3)) apply_render_quality(s, static_cast<RenderQuality>(quality));
        ImGui::SeparatorText("Camera");
        ImGui::SliderFloat("Exposure (EV)", &s.exposure_ev, -6.0f, 6.0f, "%+.2f");
        ImGui::Checkbox("Automatic exposure", &s.auto_exposure);
        if (s.auto_exposure) {
            if (s.auto_exposure_measured) {
                ImGui::TextDisabled("  adapting %+.2f EV, metered %.3f", s.auto_exposure_adaptation,
                                    s.auto_exposure_metered);
            } else {
                ImGui::TextDisabled("  adapting (no measurement yet)");
            }
            ImGui::SliderFloat("Auto min (EV)", &s.auto_exposure_min_ev, -8.0f, 8.0f, "%+.2f");
            ImGui::SliderFloat("Auto max (EV)", &s.auto_exposure_max_ev, -8.0f, 8.0f, "%+.2f");
            ImGui::SliderFloat("Auto target", &s.auto_exposure_target, 0.01f, 1.0f, "%.3f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Speed up (1/s)", &s.auto_exposure_speed_up, 0.1f, 20.0f, "%.2f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Speed down (1/s)", &s.auto_exposure_speed_down, 0.1f, 20.0f, "%.2f",
                               ImGuiSliderFlags_Logarithmic);
        }
        ImGui::Checkbox("AgX punchy look", &s.punchy_look);
        {
            static const char* kPresent[] = {"Auto (steady divisor when the GPU is short)", "Every refresh",
                                             "Fixed rate"};
            ImGui::Combo("Present rate", &s.present_rate, kPresent, 3);
        }
        ImGui::SeparatorText("Anti-aliasing");
        {
            // Combo index: 0 off, 1 TAA, 2 temporal upscaler (only listed when available).
            static const char* kModes[] = {"Off", "TAA (native)", "MetalFX upscaling"};
            int mode = s.anti_aliasing == AntiAliasing::Auto
                           ? (s.upscaler_available ? 2 : 1)
                           : static_cast<int>(s.anti_aliasing);
            if (ImGui::Combo("Mode", &mode, kModes, s.upscaler_available ? 3 : 2)) {
                s.anti_aliasing = static_cast<AntiAliasing>(mode);
            }
            // Presets instead of a slider: each change recreates the render targets.
            static constexpr float kScales[] = {0.5f, 0.59f, 0.67f, 0.75f, 0.85f, 1.0f};
            static const char* kScaleNames[] = {"0.50 (2.0x)", "0.59 (1.7x)", "0.67 (1.5x)", "0.75 (1.33x)",
                                                "0.85 (1.18x)", "1.00 (1x)"};
            float& edited = mode == 2 ? s.render_scale : s.taa_render_scale;
            int scale = mode == 2 ? 2 : 5;
            for (int i = 0; i < 6; ++i) {
                if (std::abs(edited - kScales[i]) < 0.005f) scale = i;
            }
            if (mode != 0 && ImGui::Combo("Render scale", &scale, kScaleNames, 6)) edited = kScales[scale];
            ImGui::SliderFloat("Sharpen", &s.sharpen, 0.0f, 1.0f, "%.2f");
            if (mode == 1) {
                ImGui::SliderFloat("TAA weight still", &s.taa_min_weight, 0.02f, 0.5f, "%.3f");
                ImGui::SliderFloat("TAA weight moving", &s.taa_max_weight, 0.02f, 1.0f, "%.3f");
                ImGui::SliderFloat("TAA clip gamma", &s.taa_clip_gamma, 0.5f, 3.0f, "%.2f");
                ImGui::SliderFloat("TAA anti-flicker", &s.taa_anti_flicker, 0.0f, 2.0f, "%.2f");
            }
            ImGui::Checkbox("Camera motion test", &s.camera_motion_test);
        }
        ImGui::SeparatorText("Post-processing");
        ImGui::Checkbox("Bloom", &s.bloom);
        ImGui::SameLine();
        ImGui::SliderFloat("Bloom intensity", &s.bloom_intensity, 0.0f, 0.3f, "%.3f");
        ImGui::Checkbox("SSAO", &s.ssao);
        ImGui::SameLine();
        ImGui::SliderFloat("SSAO strength", &s.ssao_strength, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("SSAO radius", &s.ssao_radius, 0.005f, 3.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
        ImGui::SeparatorText("Phase 6");
        ImGui::Checkbox("Volumetric fog", &s.fog);
        ImGui::SliderFloat("Fog density", &s.fog_density, 0.0f, 0.1f, "%.4f /m", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Fog anisotropy", &s.fog_anisotropy, -0.9f, 0.9f, "%.2f");
        ImGui::SliderFloat("Fog range", &s.fog_range, 8.0f, 200.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::Checkbox("Screen-space reflections", &s.ssr);
        ImGui::SliderFloat("SSR max roughness", &s.ssr_max_roughness, 0.05f, 1.0f, "%.2f");
        ImGui::SliderFloat("SSR intensity", &s.ssr_intensity, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("SSR thickness", &s.ssr_thickness, 0.01f, 2.0f, "%.2f m", ImGuiSliderFlags_Logarithmic);
        ImGui::Checkbox("Particles", &s.particles);
        ImGui::SameLine();
        ImGui::Checkbox("Emitter gizmos", &s.particle_gizmos);
        ImGui::SameLine();
        ImGui::Checkbox("GPU time per effect", &s.particle_profile);
        ImGui::Checkbox("Vegetation", &s.vegetation);
        ImGui::SameLine();
        ImGui::Checkbox("Grass", &s.grass);
        ImGui::SameLine();
        ImGui::Checkbox("Impostors", &s.impostors);
        ImGui::SliderFloat("Grass shadow distance scale", &s.grass_shadow_scale, 0.0f, 3.0f, "%.2f");
        ImGui::SameLine();
        ImGui::Checkbox("Clouds", &s.clouds);
        ImGui::SeparatorText("Lighting");
        ImGui::SliderFloat("IBL intensity", &s.ibl_intensity, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Sun intensity", &s.sun_intensity, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Sun elevation offset", &s.sun_elevation_offset, -60.0f, 60.0f, "%.0f deg");
        ImGui::SliderFloat("Sun azimuth offset", &s.sun_azimuth_offset, -180.0f, 180.0f, "%.0f deg");
        ImGui::SeparatorText("Light probes (Phase 10a)");
        ImGui::Checkbox("Probe volume", &s.light_probes);
        ImGui::SameLine();
        ImGui::Checkbox("Reflection probes", &s.reflection_probes);
        ImGui::Checkbox("Show probes", &s.show_probes);
        ImGui::SameLine();
        static const char* kSphereModes[] = {"Irradiance", "Distance", "State"};
        ImGui::Combo("Sphere color", &s.probe_sphere_mode, kSphereModes, IM_ARRAYSIZE(kSphereModes));
        ImGui::SliderFloat("Probe update budget", &s.probe_budget_scale, 0.0f, 4.0f, "x%.2f");
        ImGui::Checkbox("Recapture reflection probes continuously", &s.probe_recapture);
        ImGui::SeparatorText("Baked lightmaps (Phase 10b)");
        if (s.lightmap_pages > 0) {
            ImGui::TextDisabled("%u page(s) of %u, %u of %u instances lightmapped, %s mode%s", s.lightmap_pages,
                                s.lightmap_size, s.lightmap_instances, s.lightmap_records,
                                s.lightmap_full ? "full" : "indirect", s.lightmap_probes_baked ? ", probes baked" : "");
            ImGui::Checkbox("Lightmaps", &s.lightmaps);
            ImGui::SameLine();
            ImGui::Checkbox("Directional", &s.lightmap_directional);
            ImGui::SliderFloat("Lightmap intensity", &s.lightmap_intensity, 0.0f, 4.0f, "%.2f");
        } else {
            ImGui::TextDisabled("no bake for this scene (engine <game> --bake-lighting)");
        }
        ImGui::SeparatorText("Shadows");
        ImGui::Checkbox("Shadows", &s.shadows);
        ImGui::SameLine();
        ImGui::Checkbox("Show cascades", &s.show_cascades);
        static const char* kShadowSizes[] = {"1024", "2048", "4096"};
        int shadow_size = s.shadow_resolution <= 1024 ? 0 : s.shadow_resolution <= 2048 ? 1 : 2;
        if (ImGui::Combo("Shadow map", &shadow_size, kShadowSizes, 3)) s.shadow_resolution = 1024 << shadow_size;
        ImGui::SliderFloat("Distance", &s.shadow_distance, 1.0f, 200.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Split lambda", &s.split_lambda, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Cascade blend", &s.cascade_blend, 0.0f, 0.5f, "%.2f");
        ImGui::SliderFloat("Normal offset", &s.normal_offset, 0.0f, 5.0f, "%.2f texels");
        ImGui::SliderFloat("Depth bias", &s.depth_bias, -20.0f, 0.0f, "%.1f");
        ImGui::SliderFloat("Slope bias", &s.slope_bias, -10.0f, 0.0f, "%.2f");
        ImGui::Checkbox("Cache far cascades", &s.shadow_cache);
        ImGui::SameLine();
        ImGui::Checkbox("Contact shadows", &s.contact_shadows);
        ImGui::SliderFloat("Contact length", &s.contact_shadow_length, 0.02f, 1.0f, "%.2f m");
        ImGui::SliderFloat("Contact thickness", &s.contact_shadow_thickness, 0.01f, 1.0f, "%.2f m");
        ImGui::SeparatorText("Point and spot light shadows");
        ImGui::Checkbox("Fluid shadows", &s.fluid_shadows);
        ImGui::Combo("Fluid surface", &s.fluid_resolution, "Scene's choice\0Full resolution\0Half resolution\0");
        ImGui::Checkbox("Terrain shadows beyond the cascades", &s.terrain_far_shadows);
        ImGui::Checkbox("Light shadows", &s.local_shadows);
        ImGui::SameLine();
        ImGui::Checkbox("Cache", &s.local_shadow_cache);
        ImGui::SliderInt("Shadowed lights", &s.local_shadow_lights, 0, 8);
        ImGui::SliderInt("Views per frame", &s.local_shadow_views_per_frame, 1, 12);
        ImGui::SliderFloat("Light normal offset", &s.local_normal_offset, 0.0f, 5.0f, "%.2f texels");
        ImGui::SliderFloat("Light depth bias", &s.local_depth_bias, -20.0f, 0.0f, "%.1f");
        ImGui::SliderFloat("Light slope bias", &s.local_slope_bias, -10.0f, 0.0f, "%.2f");
        ImGui::Text("%u lights shadowed, %u layers, %u views rendered", s.local_shadow_lights_shown,
                    s.local_shadow_layers_shown, s.local_shadow_views_shown);
        ImGui::SeparatorText("Culling and LOD");
        ImGui::Checkbox("GPU culling", &s.gpu_culling);
        ImGui::SameLine();
        ImGui::Checkbox("Occlusion", &s.occlusion_culling);
        ImGui::SameLine();
        ImGui::Checkbox("LOD", &s.lod);
        ImGui::SameLine();
        ImGui::Checkbox("LOD cross-fade", &s.lod_crossfade);
        ImGui::Checkbox("Virtual geometry", &s.virtual_geometry);
        ImGui::SameLine();
        ImGui::SliderFloat("Cluster error", &s.vgeo_pixel_error, 0.25f, 8.0f, "%.2f px");
        ImGui::Checkbox("Visibility buffer", &s.vgeo_visibility_buffer);
        ImGui::SameLine();
        ImGui::Checkbox("Software raster", &s.vgeo_software_raster);
        ImGui::SameLine();
        ImGui::SliderFloat("Software below", &s.vgeo_software_pixels, 4.0f, 96.0f, "%.0f px");
        ImGui::SliderFloat("LOD bias", &s.lod_bias, -3.0f, 4.0f, "%.1f");
        ImGui::SliderFloat("LOD hysteresis", &s.lod_hysteresis, 0.0f, 0.75f, "%.2f");
        ImGui::SeparatorText("Debug");
        static const char* kViews[] = {"Lit",        "Base color", "Normals",     "Roughness / metallic",
                                       "Material AO", "Sun shadow", "SSAO",       "Combined AO",
                                       "Motion vectors", "Screen-space reflections", "Level of detail",
                                       "Contact shadows", "Probe irradiance", "Probe visibility",
                                       "Specular environment", "Probe coverage", "Lightmap only",
                                       "Lightmap UV checker", "Lightmap texel density", "Virtual geometry clusters"};
        ImGui::Combo("View", &s.debug_view, kViews, IM_ARRAYSIZE(kViews));
        ImGui::Checkbox("Frustum culling", &s.frustum_culling);
        ImGui::SameLine();
        ImGui::Checkbox("NaN check", &s.nan_check);
        ImGui::Checkbox("Physics lines depth-tested", &s.physics_lines_depth_tested);
        ImGui::Checkbox("Alias transient targets", &s.alias_transients);
        ImGui::SliderFloat("Physics line width", &s.physics_line_width, 1.0f, 4.0f, "%.1f px");
        ImGui::PopItemWidth();
    }
    ImGui::End();
}

void DebugOverlay::prepare(std::uint32_t frame_index, UniformRing& uniforms) {
    ENGINE_PROFILE_SCOPE("DebugOverlay::prepare");
    ImGui::Render();
    frame_index_ = frame_index;
    const ImDrawData* dd = ImGui::GetDrawData();
    if (dd == nullptr || dd->TotalVtxCount == 0) return;

    auto* vtx = static_cast<std::uint8_t*>(device_->mapped_data(vertex_buffer_)) +
                frame_index * kMaxVertices * vertex_stride_;
    auto* idx = static_cast<std::uint8_t*>(device_->mapped_data(index_buffer_)) +
                frame_index * kMaxIndices * index_size_;
    std::size_t vcount = 0, icount = 0;
    for (const ImDrawList* list : dd->CmdLists) {
        const auto nv = static_cast<std::size_t>(list->VtxBuffer.Size);
        const auto ni = static_cast<std::size_t>(list->IdxBuffer.Size);
        if (vcount + nv > kMaxVertices || icount + ni > kMaxIndices) {
            if (!overflow_logged_) {
                ENGINE_LOG_WARN("Debug overlay: more than {} vertices or {} indices; some UI is not drawn",
                                kMaxVertices, kMaxIndices);
                overflow_logged_ = true;
            }
            break;
        }
        std::memcpy(vtx + vcount * vertex_stride_, list->VtxBuffer.Data, nv * vertex_stride_);
        std::memcpy(idx + icount * index_size_, list->IdxBuffer.Data, ni * index_size_);
        vcount += nv;
        icount += ni;
    }

    // Points -> clip space (y up).
    const float sx = 2.0f / dd->DisplaySize.x, sy = -2.0f / dd->DisplaySize.y;
    struct {
        float scale_translate[4];
    } data{{sx, sy, -1.0f - dd->DisplayPos.x * sx, 1.0f - dd->DisplayPos.y * sy}};
    projection_ = uniforms.push(data);
    frame_ready_ = static_cast<bool>(projection_);
}

void DebugOverlay::record(rhi::CommandList& cmd) {
    if (!frame_ready_) return;
    ENGINE_PROFILE_SCOPE("DebugOverlay::record");
    const ImDrawData* dd = ImGui::GetDrawData();
    const ImVec2 clip_off = dd->DisplayPos;
    const ImVec2 clip_scale = dd->FramebufferScale;
    const float fb_w = dd->DisplaySize.x * clip_scale.x, fb_h = dd->DisplaySize.y * clip_scale.y;

    cmd.push_debug_group("Debug overlay");
    cmd.set_pipeline(pipeline_);
    cmd.set_vertex_buffer(0, vertex_buffer_, frame_index_ * kMaxVertices * vertex_stride_);
    cmd.set_index_buffer(index_buffer_, index_size_ == 2 ? rhi::IndexType::Uint16 : rhi::IndexType::Uint32,
                         frame_index_ * kMaxIndices * index_size_);
    cmd.set_uniform_buffer(0, projection_.buffer, projection_.offset);
    cmd.set_sampler(0, sampler_);

    std::size_t vbase = 0, ibase = 0;
    ImTextureID bound = ImTextureID_Invalid;
    for (const ImDrawList* list : dd->CmdLists) {
        if (vbase + static_cast<std::size_t>(list->VtxBuffer.Size) > kMaxVertices ||
            ibase + static_cast<std::size_t>(list->IdxBuffer.Size) > kMaxIndices) {
            break;  // was not copied in prepare()
        }
        for (const ImDrawCmd& dc : list->CmdBuffer) {
            if (dc.UserCallback != nullptr) continue;  // the engine overlay uses no callbacks
            const float x0 = std::max((dc.ClipRect.x - clip_off.x) * clip_scale.x, 0.0f);
            const float y0 = std::max((dc.ClipRect.y - clip_off.y) * clip_scale.y, 0.0f);
            const float x1 = std::min((dc.ClipRect.z - clip_off.x) * clip_scale.x, fb_w);
            const float y1 = std::min((dc.ClipRect.w - clip_off.y) * clip_scale.y, fb_h);
            if (x1 <= x0 || y1 <= y0) continue;
            cmd.set_scissor({static_cast<std::int32_t>(x0), static_cast<std::int32_t>(y0),
                             static_cast<std::uint32_t>(x1 - x0), static_cast<std::uint32_t>(y1 - y0)});
            const ImTextureID tex = dc.GetTexID();
            if (tex != bound) {
                cmd.set_texture(0, from_imgui(tex));
                bound = tex;
            }
            cmd.draw_indexed(dc.ElemCount, 1, static_cast<std::uint32_t>(ibase + dc.IdxOffset),
                             static_cast<std::int32_t>(vbase + dc.VtxOffset), 0);
        }
        vbase += static_cast<std::size_t>(list->VtxBuffer.Size);
        ibase += static_cast<std::size_t>(list->IdxBuffer.Size);
    }
    // Leave the scissor covering the whole target for anything drawn after the overlay.
    cmd.set_scissor({0, 0, static_cast<std::uint32_t>(fb_w), static_cast<std::uint32_t>(fb_h)});
    cmd.pop_debug_group();
}

}  // namespace engine
