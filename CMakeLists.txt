cmake_minimum_required(VERSION 3.25)
project(Engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENGINE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(ENGINE_BUILD_TESTS "Build the unit tests" ON)
option(ENGINE_ENABLE_TRACY "Link the Tracy profiler client (ENGINE_PROFILE_* macros)" OFF)

# Objective-C++ is needed for the Metal backend and the Dear ImGui Metal backend.
if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()

include(cmake/EngineWarnings.cmake)
include(cmake/EngineSlang.cmake)

find_package(SDL3 REQUIRED CONFIG)
find_package(spdlog REQUIRED CONFIG)
find_package(glm REQUIRED CONFIG)
find_package(fastgltf REQUIRED CONFIG)
find_package(stb REQUIRED CONFIG)
find_package(imgui REQUIRED CONFIG)
find_package(EnTT REQUIRED CONFIG)
find_package(nlohmann_json REQUIRED CONFIG)
find_package(lua REQUIRED CONFIG)
find_package(sol2 REQUIRED CONFIG)
find_package(Jolt REQUIRED CONFIG)
if(ENGINE_ENABLE_TRACY)
    find_package(Tracy REQUIRED CONFIG)
endif()

add_subdirectory(engine)

# The editor's built-in image generator (engine-imagegen, next to the engine executable).
include(cmake/EngineImageGen.cmake)
if(ENGINE_IMAGEGEN)
    add_dependencies(engine_runtime engine_imagegen)
endif()

if(ENGINE_BUILD_TESTS)
    enable_testing()
    find_package(Catch2 3 REQUIRED CONFIG)
    add_subdirectory(tests)
endif()
