#include "rendering/DebugLineRenderer.h"

#include <algorithm>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

struct DebugLineParams {
    glm::mat4 view_proj;
    glm::vec4 size;
    glm::vec4 params;
    glm::vec4 depth_size;
};

}  // namespace

bool DebugLineRenderer::init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format color_format) {
    const rhi::ShaderLibraryHandle lib = pipelines.load(device, "debug_lines");
    if (!lib.valid()) return false;
    rhi::GraphicsPipelineDesc d;
    d.debug_name = "Debug lines";
    d.vertex = {lib, "vertexMain"};
    d.fragment = {lib, "fragmentMain"};
    d.vertex_layout.buffer_count = 1;
    d.vertex_layout.buffers[0] = {sizeof(LineVertex), rhi::VertexStepRate::PerInstance};
    d.vertex_layout.attribute_count = 3;
    d.vertex_layout.attributes[0] = {0, 0, rhi::Format::RGB32Float, offsetof(LineVertex, from)};
    d.vertex_layout.attributes[1] = {1, 0, rhi::Format::RGB32Float, offsetof(LineVertex, to)};
    d.vertex_layout.attributes[2] = {2, 0, rhi::Format::RGBA8Unorm, offsetof(LineVertex, color)};
    d.cull_mode = rhi::CullMode::None;
    d.color_count = 1;
    d.color_formats[0] = color_format;
    d.blend[0] = rhi::BlendState::alpha_blend();
    frames_ = device.frames_in_flight();
    if (!pipelines.add(device, d, pipeline_)) return false;

    // Created here, not when the view is first turned on: creating 16 MB of Upload memory
    // in the frame loop cost a ~30 ms frame on the first U press (measured).
    rhi::BufferDesc bd;
    bd.size = std::size_t{kMaxLines} * sizeof(LineVertex) * frames_;
    bd.usage = rhi::BufferUsage::Vertex;
    bd.memory = rhi::MemoryType::Upload;
    bd.debug_name = "Debug lines";
    buffer_ = device.create_buffer(bd);
    if (!buffer_.valid()) {
        ENGINE_LOG_ERROR("Debug lines: could not create the {:.1f} MB line buffer; debug lines are not drawn",
                         static_cast<double>(bd.size) / (1024.0 * 1024.0));
        return true;  // the rest of the renderer works without them
    }
    ENGINE_LOG_DEBUG("Debug lines: {:.1f} MB line buffer ({} lines per frame in flight)",
                     static_cast<double>(bd.size) / (1024.0 * 1024.0), kMaxLines);
    return true;
}

void DebugLineRenderer::shutdown(rhi::Device& device) {
    if (buffer_.valid()) device.destroy(buffer_);
    buffer_ = {};
}

std::uint32_t DebugLineRenderer::prepare(rhi::Device& device, std::uint32_t frame_index,
                                         std::span<const DebugLine> lines,
                                         std::span<const DebugLine> more_lines) {
    count_ = 0;
    dropped_ = 0;
    const std::size_t total = lines.size() + more_lines.size();
    if (total == 0 || !buffer_.valid()) return 0;
    ENGINE_PROFILE_SCOPE("Copy debug lines");
    const auto n = static_cast<std::uint32_t>(std::min<std::size_t>(total, kMaxLines));
    dropped_ = static_cast<std::uint32_t>(total - n);
    if (dropped_ > 0 && !overflow_logged_) {
        ENGINE_LOG_WARN("Debug lines: {} lines in one frame; only the first {} are drawn", total, kMaxLines);
        overflow_logged_ = true;
    }
    offset_ = std::size_t{frame_index} * kMaxLines * sizeof(LineVertex);
    auto* dst = static_cast<LineVertex*>(static_cast<void*>(static_cast<std::uint8_t*>(device.mapped_data(buffer_)) +
                                                            offset_));
    if (dst == nullptr) return 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        const DebugLine& l = i < lines.size() ? lines[i] : more_lines[i - lines.size()];
        LineVertex v;
        v.from[0] = l.from.x;
        v.from[1] = l.from.y;
        v.from[2] = l.from.z;
        v.to[0] = l.to.x;
        v.to[1] = l.to.y;
        v.to[2] = l.to.z;
        v.color = l.color;
        std::memcpy(dst + i, &v, sizeof(v));  // write-combined memory: sequential stores only
    }
    count_ = n;
    return n;
}

void DebugLineRenderer::record(rhi::CommandList& cmd, UniformRing& uniforms, const glm::mat4& view_proj,
                               std::uint32_t output_width, std::uint32_t output_height, rhi::TextureHandle scene_depth,
                               std::uint32_t depth_width, std::uint32_t depth_height, bool depth_tested,
                               float width_pixels) {
    if (count_ == 0 || !buffer_.valid()) return;
    DebugLineParams p;
    p.view_proj = view_proj;
    const float w = static_cast<float>(output_width), h = static_cast<float>(output_height);
    p.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    p.params = glm::vec4(width_pixels, 0.0f, depth_tested ? 1.0f : 0.0f, 0.3f);
    p.depth_size = glm::vec4(static_cast<float>(depth_width), static_cast<float>(depth_height), 0.0f, 0.0f);
    const UniformRing::Allocation a = uniforms.push(p);
    if (!a) return;
    cmd.push_debug_group("Debug lines");
    cmd.set_pipeline(pipeline_);
    cmd.set_uniform_buffer(0, a.buffer, a.offset);
    cmd.set_texture(0, scene_depth);
    cmd.set_vertex_buffer(0, buffer_, offset_);
    cmd.draw(6, count_);
    cmd.pop_debug_group();
}

}  // namespace engine
