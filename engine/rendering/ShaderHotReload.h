#pragma once

// Shader hot reloading (plan §3.4), for debug builds. A worker thread watches the Slang
// sources; when one changes it recompiles that file with slangc for the device's backend
// (MSL for Metal, SPIR-V for Vulkan), loads the result and creates new pipelines from the
// same descriptions the renderer used at load time, all off the render thread. The render
// thread then swaps the handles between frames in apply(), which never waits: it only
// try-locks a mutex the worker holds for microseconds. If compiling or any pipeline
// fails, the error is logged and the old shaders stay in use.
//
// Release builds do not start the watcher and keep using the prebuilt .metallib files.
// The renderer starts it when ENGINE_SHADER_HOT_RELOAD is defined (Debug configuration,
// engine/CMakeLists.txt); the source directory and slangc path come from the build.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "rendering/rhi/Device.h"

namespace engine {

// Every reloadable shader library with the pipelines built from it. Filled by the
// renderer at load time; the pipeline handles live in the renderer (`target`) and are
// replaced in place by ShaderHotReload::apply(). Entry point names and debug names in the
// descriptions must be string literals (they are copied by value).
struct PipelineRegistry {
    struct Library {
        std::string name;  // "pbr" -> pbr.slang / pbr.metallib
        rhi::ShaderLibraryHandle handle;
        bool reloadable = true;  // false: load-time-only shaders
    };
    struct Graphics {
        rhi::GraphicsPipelineDesc desc;
        rhi::GraphicsPipelineHandle* target = nullptr;
    };
    struct Compute {
        rhi::ComputePipelineDesc desc;
        rhi::ComputePipelineHandle* target = nullptr;
    };
    std::vector<Library> libraries;
    std::vector<Graphics> graphics;
    std::vector<Compute> compute;
    std::mutex mutex;  // guards the handles in all three lists once the watcher runs

    // Loads a library from the shader directory and registers it. Load time only.
    rhi::ShaderLibraryHandle load(rhi::Device& device, std::string_view name, bool reloadable = true);
    // Creates a pipeline and registers it for reloading. Load time only.
    bool add(rhi::Device& device, const rhi::GraphicsPipelineDesc& desc, rhi::GraphicsPipelineHandle& target);
    bool add(rhi::Device& device, const rhi::ComputePipelineDesc& desc, rhi::ComputePipelineHandle& target);
    // Destroys every registered pipeline and library.
    void destroy_all(rhi::Device& device);
};

class ShaderHotReload {
public:
    struct Config {
        std::filesystem::path source_dir;  // the .slang files (engine/rendering/shaders)
        std::filesystem::path slangc;
        std::filesystem::path output_dir;  // where recompiled libraries are written
        std::uint32_t poll_ms = 250;
    };

    ShaderHotReload() = default;
    ~ShaderHotReload();
    ShaderHotReload(const ShaderHotReload&) = delete;
    ShaderHotReload& operator=(const ShaderHotReload&) = delete;

    // Starts the watcher thread. `registry` must outlive stop().
    bool start(rhi::Device& device, PipelineRegistry& registry, const Config& config);
    // Stops and joins the watcher; destroys reloads that were never applied.
    void stop();
    bool running() const { return thread_.joinable(); }

    // Render thread, between frames: swaps in finished reloads. Never blocks.
    void apply();

private:
    struct Result {
        std::size_t library = 0;
        rhi::ShaderLibraryHandle new_library;
        std::vector<std::pair<std::size_t, rhi::GraphicsPipelineHandle>> graphics;
        std::vector<std::pair<std::size_t, rhi::ComputePipelineHandle>> compute;
        double compile_ms = 0.0;
    };

    void run();
    void scan(bool initial);
    void reload(std::size_t library);

    rhi::Device* device_ = nullptr;
    PipelineRegistry* registry_ = nullptr;
    Config config_;
    std::string target_flag_;  // "metal" or "spirv"
    std::string extension_;    // ".metal" or ".spv"
    std::thread thread_;
    std::mutex wake_mutex_;
    std::condition_variable wake_;
    std::atomic<bool> stop_{false};

    // Worker-only state: last seen modification times.
    std::vector<std::filesystem::file_time_type> library_times_;
    std::filesystem::file_time_type include_time_{};
    std::vector<bool> pending_;  // changed in the last scan; compiled once the time is stable

    std::vector<Result> ready_;  // guarded by registry_->mutex
};

}  // namespace engine
