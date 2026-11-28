#include "core/Log.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <memory>
#include <mutex>

namespace engine::log {
namespace {

struct State {
    std::mutex mutex;  // guards logger and callback lifetime
    std::shared_ptr<spdlog::logger> logger;
    Callback callback;
};

State& state() {
    static State s;
    return s;
}

spdlog::level::level_enum to_spdlog(Level l) {
    switch (l) {
        case Level::Trace: return spdlog::level::trace;
        case Level::Debug: return spdlog::level::debug;
        case Level::Info: return spdlog::level::info;
        case Level::Warn: return spdlog::level::warn;
        case Level::Error: return spdlog::level::err;
        case Level::Critical: return spdlog::level::critical;
        case Level::Off: return spdlog::level::off;
    }
    return spdlog::level::off;
}

Level from_spdlog(spdlog::level::level_enum l) {
    switch (l) {
        case spdlog::level::trace: return Level::Trace;
        case spdlog::level::debug: return Level::Debug;
        case spdlog::level::info: return Level::Info;
        case spdlog::level::warn: return Level::Warn;
        case spdlog::level::err: return Level::Error;
        case spdlog::level::critical: return Level::Critical;
        default: return Level::Off;
    }
}

}  // namespace

void init(Level level) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.logger) {
        s.logger->set_level(to_spdlog(level));
        return;
    }
    s.logger = spdlog::stdout_color_mt("engine");
    s.logger->set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    s.logger->set_level(to_spdlog(level));
}

void shutdown() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.logger) {
        s.logger->flush();
        spdlog::drop("engine");
        s.logger.reset();
    }
    s.callback = nullptr;
}

bool is_initialized() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    return s.logger != nullptr;
}

void set_level(Level level) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.logger) s.logger->set_level(to_spdlog(level));
}

Level get_level() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    return s.logger ? from_spdlog(s.logger->level()) : Level::Off;
}

void set_callback(Callback callback) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    s.callback = std::move(callback);
}

void write(Level level, std::string_view message) {
    State& s = state();
    Callback cb;
    {
        std::lock_guard lock(s.mutex);
        if (!s.logger || to_spdlog(level) < s.logger->level()) return;
        s.logger->log(to_spdlog(level), "{}", message);
        cb = s.callback;
    }
    if (cb) cb(level, message);
}

}  // namespace engine::log
