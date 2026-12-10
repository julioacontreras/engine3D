#include "rendering/ShaderHotReload.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <system_error>

#include "core/Log.h"

namespace engine {
namespace {

std::filesystem::file_time_type modified(const std::filesystem::path& p) {
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(p, ec);
    return ec ? std::filesystem::file_time_type{} : t;
}

// Newest modification time of the shared include files.
std::filesystem::file_time_type newest_include(const std::filesystem::path& source_dir) {
    std::filesystem::file_time_type newest{};
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(source_dir / "include", ec)) {
        if (e.path().extension() == ".slang") newest = std::max(newest, modified(e.path()));
    }
    return newest;
}

std::string quoted(const std::filesystem::path& p) {
    std::string s = "'";
    for (char c : p.string()) {
        if (c == '\'') {
            s += "'\\''";
        } else {
            s += c;
        }
    }
    return s + "'";
}

// Runs a shell command, capturing stdout and stderr. Returns the exit status.
int run_command(const std::string& command, std::string& output) {
    output.clear();
    FILE* pipe = popen((command + " 2>&1").c_str(), "r");
    if (pipe == nullptr) return -1;
    std::array<char, 512> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) output += buffer.data();
    return pclose(pipe);
}

}  // namespace

// ---- PipelineRegistry --------------------------------------------------------------------

rhi::ShaderLibraryHandle PipelineRegistry::load(rhi::Device& device, std::string_view name, bool reloadable) {
    const rhi::ShaderLibraryHandle h = device.load_shader_library(name);
    if (h.valid()) libraries.push_back({std::string(name), h, reloadable});
    return h;
}

bool PipelineRegistry::add(rhi::Device& device, const rhi::GraphicsPipelineDesc& desc,
                           rhi::GraphicsPipelineHandle& target) {
    target = device.create_graphics_pipeline(desc);
    if (!target.valid()) return false;
    graphics.push_back({desc, &target});
    return true;
}

bool PipelineRegistry::add(rhi::Device& device, const rhi::ComputePipelineDesc& desc,
                           rhi::ComputePipelineHandle& target) {
    target = device.create_compute_pipeline(desc);
    if (!target.valid()) return false;
    compute.push_back({desc, &target});
    return true;
}

void PipelineRegistry::destroy_all(rhi::Device& device) {
    for (Graphics& g : graphics) {
        if (g.target != nullptr && g.target->valid()) device.destroy(*g.target);
        if (g.target != nullptr) *g.target = {};
    }
    for (Compute& c : compute) {
        if (c.target != nullptr && c.target->valid()) device.destroy(*c.target);
        if (c.target != nullptr) *c.target = {};
    }
    for (Library& l : libraries) {
        if (l.handle.valid()) device.destroy(l.handle);
    }
    graphics.clear();
    compute.clear();
    libraries.clear();
}

// ---- ShaderHotReload ---------------------------------------------------------------------

ShaderHotReload::~ShaderHotReload() { stop(); }

bool ShaderHotReload::start(rhi::Device& device, PipelineRegistry& registry, const Config& config) {
    if (running()) return true;
    std::error_code ec;
    if (!std::filesystem::is_directory(config.source_dir, ec) || !std::filesystem::is_regular_file(config.slangc, ec)) {
        ENGINE_LOG_WARN("Shader hot reload off: {} or {} not found", config.source_dir.string(),
                        config.slangc.string());
        return false;
    }
    std::filesystem::create_directories(config.output_dir, ec);
    device_ = &device;
    registry_ = &registry;
    config_ = config;
    const bool metal = device.info().backend == "Metal";
    // SPIR-V: keep entry point names (Slang renames a lone entry point to "main" otherwise), as
    // cmake/EngineSlang.cmake does.
    target_flag_ = metal ? "metal" : "spirv -fvk-use-entrypoint-name";
    extension_ = metal ? ".metal" : ".spv";
    stop_ = false;
    scan(true);
    thread_ = std::thread([this] { run(); });
    ENGINE_LOG_INFO("Shader hot reload: watching {} ({} libraries), compiling with {}", config.source_dir.string(),
                    registry.libraries.size(), config.slangc.filename().string());
    return true;
}

void ShaderHotReload::stop() {
    if (!thread_.joinable()) return;
    {
        std::lock_guard lock(wake_mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    thread_.join();
    std::lock_guard lock(registry_->mutex);
    for (Result& r : ready_) {
        for (auto& [i, h] : r.graphics) device_->destroy(h);
        for (auto& [i, h] : r.compute) device_->destroy(h);
        device_->destroy(r.new_library);
    }
    ready_.clear();
}

void ShaderHotReload::run() {
    while (true) {
        {
            std::unique_lock lock(wake_mutex_);
            wake_.wait_for(lock, std::chrono::milliseconds(config_.poll_ms), [this] { return stop_.load(); });
            if (stop_) return;
        }
        scan(false);
    }
}

void ShaderHotReload::scan(bool initial) {
    const std::size_t n = registry_->libraries.size();  // fixed after start(): only handles change
    if (initial) {
        library_times_.assign(n, {});
        pending_.assign(n, false);
        for (std::size_t i = 0; i < n; ++i) {
            library_times_[i] = modified(config_.source_dir / (registry_->libraries[i].name + ".slang"));
        }
        include_time_ = newest_include(config_.source_dir);
        return;
    }
    // A change is compiled on the poll after the file's time stopped moving, so an editor
    // that writes in several steps does not trigger a compile of a half-written file.
    const auto include_time = newest_include(config_.source_dir);
    const bool include_changed = include_time != include_time_;
    include_time_ = include_time;
    for (std::size_t i = 0; i < n; ++i) {
        if (!registry_->libraries[i].reloadable) continue;
        const auto t = modified(config_.source_dir / (registry_->libraries[i].name + ".slang"));
        const bool changed = t != library_times_[i] || include_changed;
        library_times_[i] = t;
        if (changed) {
            pending_[i] = true;
        } else if (pending_[i]) {
            pending_[i] = false;
            reload(i);
        }
    }
}

void ShaderHotReload::reload(std::size_t index) {
    const auto start = std::chrono::steady_clock::now();
    std::string name;
    rhi::ShaderLibraryHandle old_library;
    std::vector<std::pair<std::size_t, rhi::GraphicsPipelineDesc>> graphics;
    std::vector<std::pair<std::size_t, rhi::ComputePipelineDesc>> compute;
    {
        std::lock_guard lock(registry_->mutex);
        name = registry_->libraries[index].name;
        old_library = registry_->libraries[index].handle;
        for (std::size_t i = 0; i < registry_->graphics.size(); ++i) {
            const auto& g = registry_->graphics[i].desc;
            if (g.vertex.library == old_library || g.fragment.library == old_library) graphics.emplace_back(i, g);
        }
        for (std::size_t i = 0; i < registry_->compute.size(); ++i) {
            if (registry_->compute[i].desc.compute.library == old_library) {
                compute.emplace_back(i, registry_->compute[i].desc);
            }
        }
    }

    const std::filesystem::path source = config_.source_dir / (name + ".slang");
    const std::filesystem::path output = config_.output_dir / (name + extension_);
    std::string log;
    const std::string command = quoted(config_.slangc) + " " + quoted(source) + " -target " + target_flag_ + " -o " +
                                quoted(output);
    if (run_command(command, log) != 0) {
        ENGINE_LOG_ERROR("Shader hot reload: {}.slang failed to compile; keeping the previous version:\n{}", name, log);
        return;
    }
    const rhi::ShaderLibraryHandle library = device_->load_shader_library_file(output);
    if (!library.valid()) {
        ENGINE_LOG_ERROR("Shader hot reload: {}{} failed to load; keeping the previous version", name, extension_);
        return;
    }

    Result result;
    result.library = index;
    result.new_library = library;
    bool ok = true;
    for (auto& [i, desc] : graphics) {
        if (desc.vertex.library == old_library) desc.vertex.library = library;
        if (desc.fragment.library == old_library) desc.fragment.library = library;
        const rhi::GraphicsPipelineHandle h = device_->create_graphics_pipeline(desc);
        if (!h.valid()) {
            ok = false;
            break;
        }
        result.graphics.emplace_back(i, h);
    }
    for (auto& [i, desc] : compute) {
        if (!ok) break;
        desc.compute.library = library;
        const rhi::ComputePipelineHandle h = device_->create_compute_pipeline(desc);
        if (!h.valid()) {
            ok = false;
            break;
        }
        result.compute.emplace_back(i, h);
    }
    if (!ok) {
        for (auto& [i, h] : result.graphics) device_->destroy(h);
        for (auto& [i, h] : result.compute) device_->destroy(h);
        device_->destroy(library);
        ENGINE_LOG_ERROR("Shader hot reload: pipelines from {}.slang failed; keeping the previous version", name);
        return;
    }
    result.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::lock_guard lock(registry_->mutex);
    ready_.push_back(std::move(result));
}

void ShaderHotReload::apply() {
    if (!running()) return;
    std::unique_lock lock(registry_->mutex, std::try_to_lock);
    if (!lock.owns_lock() || ready_.empty()) return;
    for (Result& r : ready_) {
        PipelineRegistry::Library& lib = registry_->libraries[r.library];
        const rhi::ShaderLibraryHandle old_library = lib.handle;
        for (auto& [i, h] : r.graphics) {
            PipelineRegistry::Graphics& g = registry_->graphics[i];
            device_->destroy(*g.target);  // frames in flight keep the old pipeline alive
            *g.target = h;
            if (g.desc.vertex.library == old_library) g.desc.vertex.library = r.new_library;
            if (g.desc.fragment.library == old_library) g.desc.fragment.library = r.new_library;
        }
        for (auto& [i, h] : r.compute) {
            PipelineRegistry::Compute& c = registry_->compute[i];
            device_->destroy(*c.target);
            *c.target = h;
            c.desc.compute.library = r.new_library;
        }
        device_->destroy(old_library);
        lib.handle = r.new_library;
        ENGINE_LOG_INFO("Shader hot reload: {}.slang swapped in ({} pipelines, compiled in {:.0f} ms off the render "
                        "thread)",
                        lib.name, r.graphics.size() + r.compute.size(), r.compile_ms);
    }
    ready_.clear();
}

}  // namespace engine
