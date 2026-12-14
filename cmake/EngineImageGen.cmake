# The editor's built-in image generator: tools/imagegen (engine-imagegen), a small program on
# top of stable-diffusion.cpp (MIT, https://github.com/leejet/stable-diffusion.cpp) and its ggml
# (MIT). It runs FLUX.2 Klein image edit for the Sketch window without ComfyUI or Python.
#
# stable-diffusion.cpp is not on ConanCenter. Its source and the ggml it pins (a git submodule,
# so not in the source archive) are downloaded as GitHub archives, pinned by commit and SHA256,
# into third_party/stable-diffusion.cpp/<commit>/ (gitignored). Override with
# -DENGINE_SD_SOURCE=<dir> to use your own checkout (with its ggml submodule).
#
# The program is built as a separate CMake project (ExternalProject), always Release: a Debug
# build of the engine must not make inference many times slower, and the engine's warnings and
# Conan toolchain do not apply to third-party code. It lands next to the engine executable.

option(ENGINE_IMAGEGEN "Build engine-imagegen, the editor's built-in image generator" ${APPLE})

if(NOT ENGINE_IMAGEGEN)
    return()
endif()

set(ENGINE_SD_COMMIT   999f489f3aca9cbe9f6ce93fa8cb9769a526c3be)
set(ENGINE_SD_SHA256   2f2fd229207a1b9234fa38ef720d09406ad33be19a79d7d3b76846e700edf84d)
set(ENGINE_GGML_COMMIT 5db9ef67837ac4595b7d1470ef8070bf6c69b0f3)  # the ggml submodule at that commit
set(ENGINE_GGML_SHA256 9b750f9b93c1ff1e56f5d0d02a96d6800f8508601e53404b30d16f99e1b0f9f2)

set(ENGINE_SD_SOURCE "" CACHE PATH "stable-diffusion.cpp source to use instead of the pinned download")

# Downloads <url> (checked against <sha256>) and unpacks its single top folder as <dest>.
function(_engine_fetch_archive name url sha256 dest)
    set(download "${CMAKE_BINARY_DIR}/_downloads/${name}.tar.gz")
    message(STATUS "Downloading ${name} ...")
    file(DOWNLOAD "${url}" "${download}" EXPECTED_HASH SHA256=${sha256} SHOW_PROGRESS STATUS status)
    list(GET status 0 code)
    if(NOT code EQUAL 0)
        file(REMOVE "${download}")
        message(FATAL_ERROR "${name} download failed or hash mismatch: ${status}\n  ${url}")
    endif()
    set(tmp "${dest}.tmp")
    file(REMOVE_RECURSE "${tmp}")
    file(MAKE_DIRECTORY "${tmp}")
    file(ARCHIVE_EXTRACT INPUT "${download}" DESTINATION "${tmp}")
    file(GLOB top LIST_DIRECTORIES true "${tmp}/*")
    file(REMOVE_RECURSE "${dest}")
    file(RENAME "${top}" "${dest}")
    file(REMOVE_RECURSE "${tmp}")
    file(REMOVE "${download}")
endfunction()

if(NOT ENGINE_SD_SOURCE)
    set(_sd_dir "${CMAKE_SOURCE_DIR}/third_party/stable-diffusion.cpp/${ENGINE_SD_COMMIT}")
    if(NOT EXISTS "${_sd_dir}/ggml/CMakeLists.txt")
        _engine_fetch_archive(stable-diffusion.cpp
            "https://github.com/leejet/stable-diffusion.cpp/archive/${ENGINE_SD_COMMIT}.tar.gz"
            ${ENGINE_SD_SHA256} "${_sd_dir}.src")
        _engine_fetch_archive(ggml
            "https://github.com/leejet/ggml/archive/${ENGINE_GGML_COMMIT}.tar.gz"
            ${ENGINE_GGML_SHA256} "${_sd_dir}.src/ggml")
        file(REMOVE_RECURSE "${_sd_dir}")
        file(RENAME "${_sd_dir}.src" "${_sd_dir}")
    endif()
    set(ENGINE_SD_SOURCE "${_sd_dir}" CACHE PATH "stable-diffusion.cpp source to use instead of the pinned download" FORCE)
endif()
message(STATUS "stable-diffusion.cpp: ${ENGINE_SD_SOURCE}")

set(_imagegen_backend)
if(APPLE)
    list(APPEND _imagegen_backend -DSD_METAL=ON)
endif()

include(ExternalProject)
# The program goes into the engine executable's folder (engine/ in the build tree), where the
# editor looks for it first.
set(ENGINE_IMAGEGEN_DIR "${CMAKE_BINARY_DIR}/engine")
ExternalProject_Add(engine_imagegen
    SOURCE_DIR "${CMAKE_SOURCE_DIR}/tools/imagegen"
    BINARY_DIR "${CMAKE_BINARY_DIR}/imagegen"
    CMAKE_ARGS
        -DCMAKE_BUILD_TYPE=Release
        -DENGINE_SD_SOURCE=${ENGINE_SD_SOURCE}
        -DENGINE_IMAGEGEN_OUTPUT_DIR=${ENGINE_IMAGEGEN_DIR}
        ${_imagegen_backend}
    BUILD_ALWAYS ON  # let the sub-build decide what changed (tools/imagegen/main.cpp)
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${ENGINE_IMAGEGEN_DIR}/engine-imagegen"
    USES_TERMINAL_BUILD ON
)
