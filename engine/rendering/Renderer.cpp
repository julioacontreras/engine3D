#include "rendering/Renderer.h"

#include <algorithm>
#include <array>
#include <cstring>

#include <glm/gtc/matrix_transform.hpp>

#include "core/Log.h"
#include "core/Profiler.h"
#include "platform/FileSystem.h"
#include "platform/Input.h"
#include "platform/Window.h"
#include "rendering/GltfLoader.h"
#include "rendering/Image.h"

namespace engine {
namespace {

// Matches FrameData in shaders/mesh.slang.
struct FrameData {
    glm::mat4 view_proj;
    glm::vec4 camera_position;
    glm::vec4 light_direction;
    glm::vec4 light_color;
    glm::vec4 sky_color;
    glm::vec4 ground_color;
};

// Matches ObjectData in shaders/mesh.slang.
struct ObjectData {
    glm::mat4 model;
    glm::mat4 normal_matrix;
    glm::vec4 base_color_factor;
};

// Matches VSInput in shaders/triangle.slang.
struct TriangleVertex {
    float position[2];
    float color[3];
};

constexpr std::size_t kUniformBytesPerFrame = 256 * 1024;
constexpr rhi::ClearColor kClearColor{0.018f, 0.022f, 0.030f, 1.0f};  // linear

}  // namespace

Renderer::Renderer() = default;
Renderer::~Renderer() { shutdown(); }

bool Renderer::init(Window& window, const RendererDesc& desc) {
    ENGINE_PROFILE_FUNCTION();
    window_ = &window;
    vsync_ = desc.vsync;
    allow_screenshots_ = desc.allow_screenshots;

    rhi::DeviceDesc dd;
    dd.shader_dir = fs::executable_directory() / "shaders";
    dd.frames_in_flight = 3;
    device_ = rhi::create_device(dd);
    if (!device_) return false;

    void* layer = window.metal_layer();
    if (layer == nullptr) return false;
    const Extent2D px = window.pixel_size();
    const Extent2D pt = window.size();
    const float scale = pt.width > 0 ? static_cast<float>(px.width) / static_cast<float>(pt.width) : 1.0f;
    rhi::SwapchainDesc sd;
    sd.native_surface = layer;
    sd.width = static_cast<std::uint32_t>(px.width);
    sd.height = static_cast<std::uint32_t>(px.height);
    sd.content_scale = scale;
    sd.format = color_format_;
    sd.vsync = vsync_;
    sd.allow_readback = allow_screenshots_;
    if (!device_->create_swapchain(sd)) return false;

    if (!uniforms_.init(*device_, kUniformBytesPerFrame)) return false;
    if (!create_depth_buffer(sd.width, sd.height)) return false;
    if (!create_pipelines()) return false;
    if (!overlay_.init(*device_, color_format_, depth_format_, scale)) {
        ENGINE_LOG_ERROR("Debug overlay initialization failed");
        return false;
    }

    // 1x1 white texture for materials without a base color texture.
    rhi::TextureDesc wt;
    wt.format = rhi::Format::RGBA8Srgb;
    wt.debug_name = "White";
    const std::uint32_t white = 0xFFFFFFFFu;
    const rhi::TextureMipData white_mip{&white, 0};
    white_texture_ = device_->create_texture(wt, std::span(&white_mip, 1));

    rhi::SamplerDesc ms;
    ms.max_anisotropy = 8.0f;
    ms.debug_name = "Material sampler";
    material_sampler_ = device_->create_sampler(ms);
    if (!white_texture_.valid() || !material_sampler_.valid()) return false;

    if (!desc.preview_model.empty()) {
        if (load_model(desc.preview_model)) {
            has_model_ = true;
        } else {
            ENGINE_LOG_WARN("Showing the test triangle instead of the preview model");
        }
    }
    if (!has_model_ && !create_triangle()) return false;

    const rhi::DeviceInfo info = device_->info();
    overlay_info_.backend = info.backend.data();
    overlay_info_.device = info.device_name.data();
    overlay_info_.model = model_label_.c_str();
    overlay_info_.triangles = triangle_count_;
    return true;
}

void Renderer::shutdown() {
    if (!device_) return;
    device_->wait_idle();
    overlay_.shutdown();
    uniforms_.shutdown(*device_);
    for (rhi::TextureHandle t : textures_) device_->destroy(t);
    textures_.clear();
    primitives_.clear();
    auto destroy = [&](auto& h) {
        if (h.valid()) device_->destroy(h);
        h = {};
    };
    destroy(vertex_buffer_);
    destroy(index_buffer_);
    destroy(white_texture_);
    destroy(material_sampler_);
    destroy(depth_);
    destroy(mesh_pipeline_);
    destroy(triangle_pipeline_);
    destroy(mesh_shaders_);
    destroy(triangle_shaders_);
    device_.reset();
    window_ = nullptr;
}

bool Renderer::create_depth_buffer(std::uint32_t width, std::uint32_t height) {
    if (depth_.valid()) device_->destroy(depth_);
    rhi::TextureDesc td;
    td.width = width;
    td.height = height;
    td.format = depth_format_;
    // Nobody samples depth in Phase 2: keep it in tile memory only.
    td.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Transient;
    td.debug_name = "Depth";
    depth_ = device_->create_texture(td);
    depth_width_ = width;
    depth_height_ = height;
    return depth_.valid();
}

bool Renderer::create_pipelines() {
    ENGINE_PROFILE_FUNCTION();
    mesh_shaders_ = device_->load_shader_library("mesh");
    triangle_shaders_ = device_->load_shader_library("triangle");
    if (!mesh_shaders_.valid() || !triangle_shaders_.valid()) return false;

    rhi::GraphicsPipelineDesc mesh;
    mesh.debug_name = "Mesh (Phase 2)";
    mesh.vertex = {mesh_shaders_, "vertexMain"};
    mesh.fragment = {mesh_shaders_, "fragmentMain"};
    mesh.vertex_layout.buffer_count = 1;
    mesh.vertex_layout.buffers[0] = {sizeof(MeshVertex), rhi::VertexStepRate::PerVertex};
    mesh.vertex_layout.attribute_count = 3;
    mesh.vertex_layout.attributes[0] = {0, 0, rhi::Format::RGB32Float, offsetof(MeshVertex, position)};
    mesh.vertex_layout.attributes[1] = {1, 0, rhi::Format::RGB32Float, offsetof(MeshVertex, normal)};
    mesh.vertex_layout.attributes[2] = {2, 0, rhi::Format::RG32Float, offsetof(MeshVertex, uv)};
    mesh.cull_mode = rhi::CullMode::Back;
    mesh.front_face = rhi::FrontFace::CounterClockwise;
    mesh.depth = {true, true, rhi::CompareOp::GreaterEqual};  // reverse Z
    mesh.color_count = 1;
    mesh.color_formats[0] = color_format_;
    mesh.depth_format = depth_format_;
    mesh_pipeline_ = device_->create_graphics_pipeline(mesh);

    rhi::GraphicsPipelineDesc tri;
    tri.debug_name = "Test triangle";
    tri.vertex = {triangle_shaders_, "vertexMain"};
    tri.fragment = {triangle_shaders_, "fragmentMain"};
    tri.vertex_layout.buffer_count = 1;
    tri.vertex_layout.buffers[0] = {sizeof(TriangleVertex), rhi::VertexStepRate::PerVertex};
    tri.vertex_layout.attribute_count = 2;
    tri.vertex_layout.attributes[0] = {0, 0, rhi::Format::RG32Float, offsetof(TriangleVertex, position)};
    tri.vertex_layout.attributes[1] = {1, 0, rhi::Format::RGB32Float, offsetof(TriangleVertex, color)};
    tri.cull_mode = rhi::CullMode::None;
    tri.depth = {false, false, rhi::CompareOp::Always};
    tri.color_count = 1;
    tri.color_formats[0] = color_format_;
    tri.depth_format = depth_format_;
    triangle_pipeline_ = device_->create_graphics_pipeline(tri);

    return mesh_pipeline_.valid() && triangle_pipeline_.valid();
}

bool Renderer::load_model(const std::filesystem::path& path) {
    ENGINE_PROFILE_FUNCTION();
    ModelData model;
    std::string error;
    if (!load_gltf_model(path, model, error)) {
        ENGINE_LOG_ERROR("Preview model {}: {}", path.string(), error);
        return false;
    }

    rhi::BufferDesc vb;
    vb.size = model.vertices.size() * sizeof(MeshVertex);
    vb.usage = rhi::BufferUsage::Vertex;
    vb.debug_name = "Model vertices";
    vertex_buffer_ = device_->create_buffer(vb, model.vertices.data());
    rhi::BufferDesc ib;
    ib.size = model.indices.size() * sizeof(std::uint32_t);
    ib.usage = rhi::BufferUsage::Index;
    ib.debug_name = "Model indices";
    index_buffer_ = device_->create_buffer(ib, model.indices.data());
    if (!vertex_buffer_.valid() || !index_buffer_.valid()) return false;

    textures_.reserve(model.images.size());
    for (const ImageRgba8& image : model.images) {
        rhi::TextureDesc td;
        td.width = image.width;
        td.height = image.height;
        td.mip_levels = static_cast<std::uint32_t>(image.mips.size());
        td.format = rhi::Format::RGBA8Srgb;
        td.usage = rhi::TextureUsage::Sampled;
        td.debug_name = "Base color";
        std::vector<rhi::TextureMipData> mips;
        for (const auto& mip : image.mips) mips.push_back({mip.data(), 0});
        const rhi::TextureHandle t = device_->create_texture(td, mips);
        textures_.push_back(t.valid() ? t : white_texture_);
    }

    primitives_.reserve(model.primitives.size());
    for (const ModelPrimitive& p : model.primitives) {
        const ModelMaterial& m = model.materials[p.material];
        GpuPrimitive g;
        g.first_index = p.first_index;
        g.index_count = p.index_count;
        g.base_color = m.base_color_image ? textures_[*m.base_color_image] : white_texture_;
        std::memcpy(g.base_color_factor, &m.base_color_factor[0], sizeof(g.base_color_factor));
        primitives_.push_back(g);
    }
    triangle_count_ = static_cast<std::uint32_t>(model.indices.size() / 3);
    camera_.frame_bounds(model.bounds_min, model.bounds_max);
    model_label_ = path.filename().string();
    return true;
}

bool Renderer::create_triangle() {
    const std::array<TriangleVertex, 3> verts = {{
        {{0.0f, 0.6f}, {1.0f, 0.2f, 0.2f}},
        {{-0.6f, -0.5f}, {0.2f, 1.0f, 0.2f}},
        {{0.6f, -0.5f}, {0.2f, 0.3f, 1.0f}},
    }};
    rhi::BufferDesc vb;
    vb.size = sizeof(verts);
    vb.usage = rhi::BufferUsage::Vertex;
    vb.debug_name = "Triangle vertices";
    vertex_buffer_ = device_->create_buffer(vb, verts.data());
    triangle_count_ = 1;
    model_label_ = "test triangle (no preview_model in game.json)";
    return vertex_buffer_.valid();
}

void Renderer::resize(std::uint32_t width, std::uint32_t height, float content_scale) {
    if (!device_ || width == 0 || height == 0) return;
    device_->resize_swapchain(width, height, content_scale);
}

void Renderer::request_screenshot(const std::filesystem::path& path) {
    if (!allow_screenshots_) {
        ENGINE_LOG_ERROR("Screenshot requested, but the renderer was not created with screenshots enabled");
        screenshot_failed_ = true;
        return;
    }
    screenshot_path_ = path;
    screenshot_pending_ = true;
}

GpuTimeSummary Renderer::take_gpu_summary() {
    GpuTimeSummary s;
    if (gpu_frames_ > 0) {
        s.average_ms = gpu_sum_ms_ / gpu_frames_;
        s.worst_ms = gpu_worst_ms_;
        s.frames = gpu_frames_;
    }
    gpu_sum_ms_ = 0.0;
    gpu_worst_ms_ = -1.0;
    gpu_frames_ = 0;
    return s;
}

void Renderer::record_scene(rhi::CommandList& cmd, float aspect) {
    ENGINE_PROFILE_SCOPE("Record scene");
    if (!has_model_) {
        cmd.push_debug_group("Test triangle");
        cmd.set_pipeline(triangle_pipeline_);
        cmd.set_vertex_buffer(0, vertex_buffer_);
        cmd.draw(3);
        cmd.pop_debug_group();
        return;
    }

    FrameData frame;
    frame.view_proj = camera_.projection(aspect) * camera_.view();
    frame.camera_position = glm::vec4(camera_.position(), 1.0f);
    frame.light_direction = glm::vec4(glm::normalize(glm::vec3(-0.45f, -0.8f, -0.4f)), 0.0f);
    frame.light_color = glm::vec4(0.95f, 0.92f, 0.86f, 0.0f);
    frame.sky_color = glm::vec4(0.30f, 0.33f, 0.38f, 0.0f);
    frame.ground_color = glm::vec4(0.10f, 0.09f, 0.08f, 0.0f);
    const UniformRing::Allocation frame_alloc = uniforms_.push(frame);
    if (!frame_alloc) return;

    cmd.push_debug_group("Preview model");
    cmd.set_pipeline(mesh_pipeline_);
    cmd.set_vertex_buffer(0, vertex_buffer_);
    cmd.set_index_buffer(index_buffer_, rhi::IndexType::Uint32);
    cmd.set_uniform_buffer(0, frame_alloc.buffer, frame_alloc.offset);
    cmd.set_sampler(0, material_sampler_);
    for (const GpuPrimitive& p : primitives_) {
        ObjectData object;
        object.model = glm::mat4(1.0f);  // node transforms are baked into the vertices
        object.normal_matrix = glm::mat4(1.0f);
        object.base_color_factor =
            glm::vec4(p.base_color_factor[0], p.base_color_factor[1], p.base_color_factor[2], p.base_color_factor[3]);
        const UniformRing::Allocation obj = uniforms_.push(object);
        if (!obj) break;
        cmd.set_uniform_buffer(1, obj.buffer, obj.offset);
        cmd.set_texture(0, p.base_color);
        cmd.draw_indexed(p.index_count, 1, p.first_index, 0, 0);
    }
    cmd.pop_debug_group();
}

void Renderer::render(const Input& input, float dt, float cpu_frame_ms) {
    ENGINE_PROFILE_SCOPE("Renderer::render");
    if (!device_) return;

    {
        ENGINE_PROFILE_SCOPE("Build UI and camera");
        const Extent2D pt = window_->size();
        overlay_.begin_frame(input, dt, static_cast<float>(pt.width), static_cast<float>(pt.height),
                             static_cast<float>(device_->swapchain_width()),
                             static_cast<float>(device_->swapchain_height()));
        camera_.update(input, dt, overlay_.wants_mouse());
        overlay_info_.width = device_->swapchain_width();
        overlay_info_.height = device_->swapchain_height();
        overlay_.build_stats_window(history_, overlay_info_);
    }

    rhi::CommandList& cmd = device_->begin_frame();
    const double gpu_ms = device_->last_gpu_frame_ms();
    history_.push(cpu_frame_ms, static_cast<float>(gpu_ms));
    if (gpu_ms >= 0.0) {
        gpu_sum_ms_ += gpu_ms;
        gpu_worst_ms_ = std::max(gpu_worst_ms_, gpu_ms);
        ++gpu_frames_;
    }
    ENGINE_PROFILE_PLOT("GPU frame ms", gpu_ms);
    uniforms_.begin_frame(device_->frame_index());
    overlay_.prepare(device_->frame_index(), uniforms_);

    // Acquire as late as possible: this is where the loop waits for the display.
    const rhi::TextureHandle backbuffer = device_->acquire_swapchain_texture();
    if (!backbuffer.valid()) {
        device_->end_frame();
        return;
    }
    const std::uint32_t width = device_->swapchain_width(), height = device_->swapchain_height();
    if (width != depth_width_ || height != depth_height_) {
        // Window resized: not steady state, so recreating (allocating) here is acceptable.
        create_depth_buffer(width, height);
    }

    {
        ENGINE_PROFILE_SCOPE("Record frame");
        cmd.barrier(backbuffer, rhi::ResourceState::Undefined, rhi::ResourceState::RenderTarget);
        cmd.barrier(depth_, rhi::ResourceState::Undefined, rhi::ResourceState::DepthWrite);

        rhi::RenderPassDesc pass;
        pass.label = "Forward";
        pass.color_count = 1;
        pass.colors[0] = {backbuffer, rhi::LoadOp::Clear, rhi::StoreOp::Store, kClearColor};
        pass.depth = {depth_, rhi::LoadOp::Clear, rhi::StoreOp::DontCare, 0.0f};
        cmd.begin_render_pass(pass);
        record_scene(cmd, height > 0 ? static_cast<float>(width) / static_cast<float>(height) : 1.0f);
        overlay_.record(cmd);
        cmd.end_render_pass();
    }

    if (screenshot_pending_) {
        save_screenshot(cmd, backbuffer);  // records the copy, submits, waits, writes the file
        return;
    }
    cmd.barrier(backbuffer, rhi::ResourceState::RenderTarget, rhi::ResourceState::Present);
    device_->end_frame();
}

void Renderer::save_screenshot(rhi::CommandList& cmd, rhi::TextureHandle backbuffer) {
    ENGINE_PROFILE_SCOPE("Screenshot");
    screenshot_pending_ = false;
    const std::uint32_t width = device_->swapchain_width(), height = device_->swapchain_height();
    const std::size_t row_pitch = (std::size_t{width} * 4 + 255) / 256 * 256;
    rhi::BufferDesc bd;
    bd.size = row_pitch * height;
    bd.usage = rhi::BufferUsage::CopyDst;
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Screenshot readback";
    const rhi::BufferHandle readback = device_->create_buffer(bd);
    if (!readback.valid()) {
        screenshot_failed_ = true;
        cmd.barrier(backbuffer, rhi::ResourceState::RenderTarget, rhi::ResourceState::Present);
        device_->end_frame();
        return;
    }

    cmd.barrier(backbuffer, rhi::ResourceState::RenderTarget, rhi::ResourceState::CopySrc);
    cmd.copy_texture_to_buffer(backbuffer, readback, 0, row_pitch);
    cmd.barrier(backbuffer, rhi::ResourceState::CopySrc, rhi::ResourceState::Present);
    device_->end_frame();
    device_->wait_idle();

    // Swapchain pixels are BGRA (sRGB-encoded bytes); PNG wants RGBA.
    const auto* src = static_cast<const std::uint8_t*>(device_->mapped_data(readback));
    std::vector<std::uint8_t> rgba(std::size_t{width} * height * 4);
    const bool bgra = color_format_ == rhi::Format::BGRA8Srgb || color_format_ == rhi::Format::BGRA8Unorm;
    for (std::uint32_t y = 0; y < height; ++y) {
        const std::uint8_t* row = src + y * row_pitch;
        std::uint8_t* out = &rgba[std::size_t{y} * width * 4];
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::uint8_t* p = row + std::size_t{x} * 4;
            out[x * 4 + 0] = bgra ? p[2] : p[0];
            out[x * 4 + 1] = p[1];
            out[x * 4 + 2] = bgra ? p[0] : p[2];
            out[x * 4 + 3] = 255;  // the window is opaque
        }
    }
    device_->destroy(readback);

    std::string error;
    if (write_png_rgba8(screenshot_path_, width, height, rgba.data(), std::size_t{width} * 4, error)) {
        ENGINE_LOG_INFO("Screenshot saved: {} ({}x{}, with debug overlay)", screenshot_path_.string(), width, height);
        screenshot_saved_ = true;
    } else {
        ENGINE_LOG_ERROR("Screenshot failed: {}", error);
        screenshot_failed_ = true;
    }
}

}  // namespace engine
