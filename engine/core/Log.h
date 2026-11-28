#pragma once

#include <format>
#include <functional>
#include <string_view>
#include <utility>

// Engine logging API. Backed by spdlog, but no spdlog type appears here.
//
//   ENGINE_LOG_INFO("loaded {} meshes in {:.2f} ms", count, ms);
//
// Formatting uses std::format syntax. Call engine::log::init() once at startup
// and engine::log::shutdown() before exit. Logging before init() is a no-op.
namespace engine::log {

enum class Level { Trace, Debug, Info, Warn, Error, Critical, Off };

// Receives every message that passes the level filter (in addition to the console).
using Callback = std::function<void(Level, std::string_view)>;

void init(Level level = Level::Info);
void shutdown();
bool is_initialized();

void set_level(Level level);
Level get_level();

// Installs (or clears, with an empty function) a callback sink. Used by tests and,
// later, an in-editor console. The callback may run on any thread that logs.
void set_callback(Callback callback);

// Raw entry point used by the macros. Thread-safe.
void write(Level level, std::string_view message);

template <typename... Args>
void write(Level level, std::format_string<Args...> fmt, Args&&... args) {
    if (level < get_level()) return;
    write(level, std::string_view{std::format(fmt, std::forward<Args>(args)...)});
}

}  // namespace engine::log

#define ENGINE_LOG_TRACE(...) ::engine::log::write(::engine::log::Level::Trace, __VA_ARGS__)
#define ENGINE_LOG_DEBUG(...) ::engine::log::write(::engine::log::Level::Debug, __VA_ARGS__)
#define ENGINE_LOG_INFO(...) ::engine::log::write(::engine::log::Level::Info, __VA_ARGS__)
#define ENGINE_LOG_WARN(...) ::engine::log::write(::engine::log::Level::Warn, __VA_ARGS__)
#define ENGINE_LOG_ERROR(...) ::engine::log::write(::engine::log::Level::Error, __VA_ARGS__)
#define ENGINE_LOG_CRITICAL(...) ::engine::log::write(::engine::log::Level::Critical, __VA_ARGS__)
