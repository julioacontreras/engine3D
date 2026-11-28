#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

#include "core/Log.h"

namespace log = engine::log;

namespace {
struct Captured {
    log::Level level;
    std::string text;
};

struct LogFixture {
    std::vector<Captured> messages;
    LogFixture() {
        log::init(log::Level::Trace);
        log::set_callback([this](log::Level l, std::string_view m) { messages.push_back({l, std::string(m)}); });
    }
    ~LogFixture() { log::shutdown(); }
};
}  // namespace

TEST_CASE("logging is a no-op before init", "[log]") {
    REQUIRE_FALSE(log::is_initialized());
    ENGINE_LOG_INFO("nobody hears this {}", 1);
    REQUIRE(log::get_level() == log::Level::Off);
}

TEST_CASE("init and shutdown toggle state", "[log]") {
    log::init();
    REQUIRE(log::is_initialized());
    REQUIRE(log::get_level() == log::Level::Info);
    log::shutdown();
    REQUIRE_FALSE(log::is_initialized());
}

TEST_CASE_METHOD(LogFixture, "messages are formatted and delivered", "[log]") {
    ENGINE_LOG_INFO("loaded {} meshes in {:.1f} ms", 3, 1.25);
    ENGINE_LOG_ERROR("plain message");
    REQUIRE(messages.size() == 2);
    REQUIRE(messages[0].level == log::Level::Info);
    REQUIRE(messages[0].text == "loaded 3 meshes in 1.2 ms");
    REQUIRE(messages[1].level == log::Level::Error);
    REQUIRE(messages[1].text == "plain message");
}

TEST_CASE_METHOD(LogFixture, "level filter drops lower levels", "[log]") {
    log::set_level(log::Level::Warn);
    ENGINE_LOG_DEBUG("dropped");
    ENGINE_LOG_INFO("dropped");
    ENGINE_LOG_WARN("kept");
    ENGINE_LOG_CRITICAL("kept too");
    REQUIRE(messages.size() == 2);
    REQUIRE(messages[0].level == log::Level::Warn);
    REQUIRE(messages[1].level == log::Level::Critical);
}

TEST_CASE_METHOD(LogFixture, "clearing the callback stops delivery", "[log]") {
    log::set_callback({});
    ENGINE_LOG_INFO("x");
    REQUIRE(messages.empty());
}
