# Static library with all engine code. Each module lives in its own folder and
# adds its sources to this list. engine-systems: add new .cpp files here.
add_library(engine STATIC
    core/Application.cpp
    core/CommandLine.cpp
    core/GameConfig.cpp
    core/Log.cpp
    core/Time.cpp
    platform/FileSystem.cpp
    platform/Input.cpp
    platform/InputTypes.cpp
    platform/Platform.cpp
    platform/Window.cpp
)
add_library(engine::engine ALIAS engine)

# Public headers are included as <core/Log.h>, <platform/...> etc.
target_include_directories(engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(engine PUBLIC cxx_std_20)

# spdlog and SDL3 are implementation details: PRIVATE keeps them out of the
# public interface. (Switch SDL3 to PUBLIC only if a public header exposes SDL types.)
# The Conan sdl package exposes the aggregate target sdl::sdl; upstream CMake config exposes SDL3::SDL3.
if(TARGET SDL3::SDL3)
    set(ENGINE_SDL_TARGET SDL3::SDL3)
else()
    set(ENGINE_SDL_TARGET sdl::sdl)
endif()
target_link_libraries(engine PRIVATE spdlog::spdlog ${ENGINE_SDL_TARGET})
engine_set_warnings(engine)

# The runtime executable: `engine <game-folder>`.
add_executable(engine_runtime main.cpp)
set_target_properties(engine_runtime PROPERTIES OUTPUT_NAME engine)
target_link_libraries(engine_runtime PRIVATE engine::engine)
engine_set_warnings(engine_runtime)
