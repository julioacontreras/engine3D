# engine-imagegen: the editor's built-in image generator (see main.cpp). A separate project,
# built by cmake/EngineImageGen.cmake as an ExternalProject (always Release), so that only this
# program compiles and links stable-diffusion.cpp.
cmake_minimum_required(VERSION 3.25)
project(engine_imagegen LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT ENGINE_SD_SOURCE)
    message(FATAL_ERROR "Pass -DENGINE_SD_SOURCE=<stable-diffusion.cpp source>")
endif()

# Only the library: no CLI, server, WebP/WebM or TLS.
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(SD_OPENSSL OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory("${ENGINE_SD_SOURCE}" sd EXCLUDE_FROM_ALL)

add_executable(engine-imagegen main.cpp)
# stable-diffusion.cpp exposes its thirdparty/ folder: nlohmann json.hpp and the stb headers.
target_link_libraries(engine-imagegen PRIVATE stable-diffusion)
if(ENGINE_IMAGEGEN_OUTPUT_DIR)
    set_target_properties(engine-imagegen PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${ENGINE_IMAGEGEN_OUTPUT_DIR}")
endif()
