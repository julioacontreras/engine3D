# Slang shader compiler: download, pinning, and the engine_add_shaders() function.
#
# Slang is not on ConanCenter. We use the official release archives from
# https://github.com/shader-slang/slang/releases, pinned by version and SHA256, and
# unpack them into third_party/slang/<version>/ (gitignored). Override with
# -DENGINE_SLANG_ROOT=<dir> to use your own install (a dir containing bin/slangc).
#
# After include(): ENGINE_SLANG_ROOT, ENGINE_SLANGC (compiler executable) are set, and
# the shipped CMake package is findable for later runtime hot reloading:
#   list(APPEND CMAKE_PREFIX_PATH "${ENGINE_SLANG_ROOT}")  # already done here
#   find_package(slang CONFIG REQUIRED)                    # target slang::slang
#
# License: Apache-2.0 with LLVM exception.

set(ENGINE_SLANG_VERSION "2026.23")

set(_slang_sha256_macos-aarch64  74cf600026e89e714540d07e200d59c9496be773b95fc39fe2495e8684216d88)
set(_slang_sha256_macos-x86_64   117c88cdaf397fe1971a9d34c7358fa5defb054de1e42017ad6f179d8a134291)
set(_slang_sha256_linux-x86_64   04b9bb43ec35431dac1d2edf3579885cdc2275be10b5d4e5f9581274f9243331)
set(_slang_sha256_linux-aarch64  a1c0e8acaf3fe41eb3d4decec4148b7ed9192ee321e75b4bf505ac3af0233aea)
set(_slang_sha256_windows-x86_64 9fce5e31cc458a6e5752843c7b32f2f3c523efffdc65fad2031208fc0495c8b2)

string(TOLOWER "${CMAKE_HOST_SYSTEM_PROCESSOR}" _slang_cpu)
if(_slang_cpu MATCHES "arm64|aarch64")
    set(_slang_arch aarch64)
else()
    set(_slang_arch x86_64)
endif()
if(CMAKE_HOST_APPLE)
    set(_slang_platform macos-${_slang_arch})
    set(_slang_ext tar.gz)
elseif(CMAKE_HOST_WIN32)
    set(_slang_platform windows-x86_64)
    set(_slang_ext zip)
else()
    set(_slang_platform linux-${_slang_arch})
    set(_slang_ext tar.gz)
endif()

set(ENGINE_SLANG_ROOT "" CACHE PATH "Slang install to use instead of the pinned download")

if(NOT ENGINE_SLANG_ROOT)
    set(_slang_dir "${CMAKE_SOURCE_DIR}/third_party/slang/${ENGINE_SLANG_VERSION}-${_slang_platform}")
    if(NOT EXISTS "${_slang_dir}/bin")
        set(_slang_archive "slang-${ENGINE_SLANG_VERSION}-${_slang_platform}.${_slang_ext}")
        set(_slang_url
            "https://github.com/shader-slang/slang/releases/download/v${ENGINE_SLANG_VERSION}/${_slang_archive}")
        set(_slang_download "${CMAKE_BINARY_DIR}/_downloads/${_slang_archive}")
        message(STATUS "Downloading Slang ${ENGINE_SLANG_VERSION} (${_slang_platform}) ...")
        file(DOWNLOAD "${_slang_url}" "${_slang_download}"
            EXPECTED_HASH SHA256=${_slang_sha256_${_slang_platform}}
            SHOW_PROGRESS STATUS _slang_status)
        list(GET _slang_status 0 _slang_code)
        if(NOT _slang_code EQUAL 0)
            file(REMOVE "${_slang_download}")
            message(FATAL_ERROR "Slang download failed or hash mismatch: ${_slang_status}\n  ${_slang_url}")
        endif()
        file(MAKE_DIRECTORY "${_slang_dir}.tmp")
        file(ARCHIVE_EXTRACT INPUT "${_slang_download}" DESTINATION "${_slang_dir}.tmp")
        file(RENAME "${_slang_dir}.tmp" "${_slang_dir}")
        file(REMOVE "${_slang_download}")
    endif()
    set(ENGINE_SLANG_ROOT "${_slang_dir}" CACHE PATH "Slang install to use instead of the pinned download" FORCE)
endif()

find_program(ENGINE_SLANGC slangc PATHS "${ENGINE_SLANG_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
list(APPEND CMAKE_PREFIX_PATH "${ENGINE_SLANG_ROOT}")
message(STATUS "Slang: ${ENGINE_SLANGC}")

# Can we turn .metal into .metallib? Needs the Metal Toolchain (full Xcode plus the
# separate component: `xcodebuild -downloadComponent MetalToolchain`).
set(ENGINE_METAL_COMPILER_AVAILABLE OFF)
if(APPLE)
    execute_process(COMMAND xcrun -sdk macosx metal --version
        RESULT_VARIABLE _metal_rc OUTPUT_QUIET ERROR_QUIET)
    if(_metal_rc EQUAL 0)
        set(ENGINE_METAL_COMPILER_AVAILABLE ON)
        message(STATUS "Metal shader compiler: available (.metallib will be produced)")
    else()
        message(WARNING "Metal shader compiler (xcrun -sdk macosx metal) is not installed. "
            "Shaders are emitted as .metal source only; the Metal backend must compile them at "
            "runtime (MTLDevice newLibraryWithSource). Install it with: "
            "xcodebuild -downloadComponent MetalToolchain")
    endif()
endif()

# engine_add_shaders(TARGET <target> SOURCES <a.slang> ... [INCLUDE_DIRS <dir> ...]
#                    [OUTPUT_DIR <dir>])
#
# Compiles every entry point of each .slang source ahead of time and adds a custom
# target <target>_shaders that <target> depends on. Per source `foo.slang` it writes
#   <OUTPUT_DIR>/foo.spv        SPIR-V (Vulkan backend, all platforms). Entry points keep
#                               their names (-fvk-use-entrypoint-name; Slang would rename a
#                               lone entry point to "main"), as the RHI looks them up by name.
#   <OUTPUT_DIR>/foo.metal      Metal Shading Language source (Apple only)
#   <OUTPUT_DIR>/foo.metallib   compiled Metal library (Apple, only if the Metal
#                               toolchain is installed; see ENGINE_METAL_COMPILER_AVAILABLE)
# OUTPUT_DIR defaults to ${CMAKE_CURRENT_BINARY_DIR}/shaders, which is "next to the
# binary" when <target> is declared in the same directory. Entry points are discovered
# from [shader("vertex")] / [shader("fragment")] / [shader("compute")] attributes.
function(engine_add_shaders)
    cmake_parse_arguments(ARG "" "TARGET;OUTPUT_DIR" "SOURCES;INCLUDE_DIRS" ${ARGN})
    if(NOT ARG_TARGET OR NOT ARG_SOURCES)
        message(FATAL_ERROR "engine_add_shaders: TARGET and SOURCES are required")
    endif()
    if(NOT ARG_OUTPUT_DIR)
        set(ARG_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    endif()

    set(include_flags "")
    foreach(dir IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND include_flags -I "${dir}")
    endforeach()

    set(all_outputs "")
    foreach(src IN LISTS ARG_SOURCES)
        cmake_path(ABSOLUTE_PATH src BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE src_abs)
        cmake_path(GET src_abs STEM name)
        set(base "${ARG_OUTPUT_DIR}/${name}")

        add_custom_command(
            OUTPUT "${base}.spv"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ARG_OUTPUT_DIR}"
            COMMAND "${ENGINE_SLANGC}" "${src_abs}" ${include_flags} -target spirv -fvk-use-entrypoint-name -o "${base}.spv"
            DEPENDS "${src_abs}"
            COMMENT "Slang -> SPIR-V: ${name}.slang"
            VERBATIM)
        list(APPEND all_outputs "${base}.spv")

        if(APPLE)
            add_custom_command(
                OUTPUT "${base}.metal"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${ARG_OUTPUT_DIR}"
                COMMAND "${ENGINE_SLANGC}" "${src_abs}" ${include_flags} -target metal -o "${base}.metal"
                DEPENDS "${src_abs}"
                COMMENT "Slang -> MSL: ${name}.slang"
                VERBATIM)
            list(APPEND all_outputs "${base}.metal")

            if(ENGINE_METAL_COMPILER_AVAILABLE)
                add_custom_command(
                    OUTPUT "${base}.metallib"
                    COMMAND xcrun -sdk macosx metal -c "${base}.metal" -o "${base}.air"
                    COMMAND xcrun -sdk macosx metallib "${base}.air" -o "${base}.metallib"
                    DEPENDS "${base}.metal"
                    COMMENT "metal/metallib: ${name}.metallib"
                    VERBATIM)
                list(APPEND all_outputs "${base}.metallib")
            endif()
        endif()
    endforeach()

    add_custom_target(${ARG_TARGET}_shaders ALL DEPENDS ${all_outputs})
    add_dependencies(${ARG_TARGET} ${ARG_TARGET}_shaders)
endfunction()
