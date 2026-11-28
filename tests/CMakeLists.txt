include(Catch)

add_executable(engine_tests
    core/CommandLineTests.cpp
    core/EventDispatcherTests.cpp
    core/GameConfigTests.cpp
    core/LogTests.cpp
    core/TimeTests.cpp
    platform/InputTests.cpp
    rendering/CameraTests.cpp
    rendering/ImageTests.cpp
)
target_link_libraries(engine_tests PRIVATE engine::engine Catch2::Catch2WithMain)
engine_set_warnings(engine_tests)

catch_discover_tests(engine_tests)
