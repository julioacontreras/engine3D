# Static library with all engine code. Each module lives in its own folder and
# adds its sources to this list. engine-systems: add new .cpp files here.
add_library(engine STATIC
    animation/AnimationGraphJson.cpp
    animation/AnimationInstance.cpp
    animation/Ik.cpp
    animation/IkRig.cpp
    animation/Pose.cpp
    animation/RootMotion.cpp
    animation/SceneAnimation.cpp
    assets/AssetManager.cpp
    assets/EffectFile.cpp
    assets/EnvironmentImage.cpp
    assets/GeneratedModel.cpp
    assets/GltfLoader.cpp
    assets/Bc6h.cpp
    assets/ClusterLod.cpp
    assets/LightmapFile.cpp
    assets/LightmapUv.cpp
    assets/Image.cpp
    assets/MeshLod.cpp
    assets/TextureLoader.cpp
    audio/AudioEngine.cpp
    audio/AudioJson.cpp
    audio/AudioTypes.cpp
    audio/SceneAudio.cpp
    core/Application.cpp
    core/CommandLine.cpp
    core/GameConfig.cpp
    core/JobSystem.cpp
    core/JsonUtil.cpp
    core/Log.cpp
    core/Time.cpp
    ecs/PropertyValue.cpp
    ecs/TransformSystem.cpp
    platform/FileSystem.cpp
    platform/FileWatcher.cpp
    platform/Input.cpp
    platform/Process.cpp
    platform/InputTypes.cpp
    platform/Platform.cpp
    physics/CollisionMeshCache.cpp
    physics/JoltCommon.cpp
    physics/PhysicsWorld.cpp
    physics/ScenePhysics.cpp
    platform/Window.cpp
    rendering/Atmosphere.cpp
    rendering/AutoExposure.cpp
    rendering/SpatialUpscaler.cpp
    rendering/Camera.cpp
    rendering/DebugLineRenderer.cpp
    rendering/DebugOverlay.cpp
    rendering/RenderQuality.cpp
    rendering/GameUiDraw.cpp
    rendering/Environment.cpp
    rendering/Impostor.cpp
    rendering/LightmapBake.cpp
    rendering/LightmapDenoiser.cpp
    rendering/LocalShadows.cpp
    rendering/RendererLocalShadows.cpp
    rendering/ParticleLibrary.cpp
    rendering/ParticleMesh.cpp
    rendering/ParticleSystem.cpp
    rendering/ParticleSystemFrame.cpp
    rendering/ProbeGrid.cpp
    rendering/ProbeLighting.cpp
    rendering/RayTracedOutdoor.cpp
    rendering/RayTracedScene.cpp
    rendering/RenderGraph.cpp
    rendering/FluidRenderer.cpp
    rendering/OceanRenderer.cpp
    rendering/OceanRendererLocal.cpp
    rendering/Renderer.cpp
    rendering/RendererAtmosphere.cpp
    rendering/RendererDraws.cpp
    rendering/RendererParticles.cpp
    rendering/RendererLightmaps.cpp
    rendering/RendererProbes.cpp
    rendering/RendererPasses.cpp
    rendering/ScreenSpaceReflections.cpp
    rendering/ShaderHotReload.cpp
    rendering/ShadowCascades.cpp
    rendering/TemporalJitter.cpp
    rendering/TerrainRenderer.cpp
    rendering/UniformRing.cpp
    rendering/VegetationRenderer.cpp
    rendering/WaterRenderer.cpp
    rendering/VirtualGeometry.cpp
    rendering/CloudRenderer.cpp
    rendering/GrassTrail.cpp
    rendering/VolumetricFog.cpp
    rendering/rhi/Device.cpp
    rendering/rhi/Types.cpp
    runtime/GameSession.cpp
    runtime/LightBake.cpp
    runtime/SceneDestruction.cpp
    runtime/SceneLightmaps.cpp
    runtime/SceneFluid.cpp
    runtime/EffectColliders.cpp
    runtime/SceneTerrain.cpp
    runtime/TerrainErosionRunner.cpp
    runtime/SceneVegetation.cpp
    runtime/RainOcclusion.cpp
    runtime/VegetationColliderPool.cpp
    scene/Scene.cpp
    scene/SceneJson.cpp
    scene/SceneSerializer.cpp
    simulation/FluidAnisotropy.cpp
    simulation/FluidBuoyancy.cpp
    simulation/FluidController.cpp
    simulation/FluidDesc.cpp
    simulation/FluidSolver.cpp
    simulation/Fracture.cpp
    simulation/OceanSpectrum.cpp
    simulation/OceanWaves.cpp
    simulation/ShallowWater.cpp
    simulation/TerrainErosion.cpp
    simulation/TerrainHeightfield.cpp
    simulation/TerrainNoise.cpp
    simulation/VegetationScatter.cpp
    simulation/Wind.cpp
    simulation/Weather.cpp
    simulation/WeatherThunder.cpp
    scripting/ScriptHost.cpp
    ui/UiContext.cpp
    scripting/bindings/Animation.cpp
    scripting/bindings/Audio.cpp
    scripting/bindings/Components.cpp
    scripting/bindings/Effects.cpp
    scripting/bindings/Entity.cpp
    scripting/bindings/Fluid.cpp
    scripting/bindings/Hud.cpp
    scripting/bindings/Input.cpp
    scripting/bindings/Log.cpp
    scripting/bindings/Math.cpp
    scripting/bindings/Messages.cpp
    scripting/bindings/Ocean.cpp
    scripting/bindings/Water.cpp
    scripting/bindings/Physics.cpp
    scripting/bindings/Probes.cpp
    scripting/bindings/Exposure.cpp
    scripting/bindings/Destruction.cpp
    scripting/bindings/Lightmaps.cpp
    scripting/bindings/Random.cpp
    scripting/bindings/Scene.cpp
    scripting/bindings/Terrain.cpp
    scripting/bindings/Time.cpp
    scripting/bindings/Timer.cpp
    scripting/bindings/Ui.cpp
    scripting/bindings/Wind.cpp
    scripting/bindings/Weather.cpp
)
add_library(engine::engine ALIAS engine)

# Rendering (Phase 2). render-engineer: add platform-independent .cpp files to the list
# above, and Apple-only .mm/.cpp files here (they are compiled as Objective-C++ with ARC).
if(APPLE)
    target_sources(engine PRIVATE
        platform/ClipboardApple.mm
        rendering/metal/MetalDevice.mm
    )
endif()

# Vulkan backend (rendering/vulkan/). Headers and loader through CMake's FindVulkan: the LunarG
# SDK on Windows, distribution packages on Linux (libvulkan-dev), Homebrew on macOS
# (vulkan-headers, vulkan-loader, molten-vk). ON wherever Vulkan is found; on Apple, Metal stays
# the default backend and Vulkan (MoltenVK) is selected with --backend vulkan / ENGINE_BACKEND.
# Memory: the Vulkan Memory Allocator, vendored in third_party/vma (MIT).
find_package(Vulkan QUIET)
option(ENGINE_ENABLE_VULKAN "Build the Vulkan rendering backend" ${Vulkan_FOUND})
if(ENGINE_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_sources(engine PRIVATE
        rendering/vulkan/SpirvReflection.cpp
        rendering/vulkan/VulkanCommandList.cpp
        rendering/vulkan/VulkanDevice.cpp
        rendering/vulkan/VulkanFormats.cpp
        rendering/vulkan/VulkanMemory.cpp
        rendering/vulkan/VulkanPipelines.cpp
        rendering/vulkan/VulkanRayTracing.cpp
        rendering/vulkan/VulkanSwapchain.cpp)
    # The headers' own directory, not Vulkan::Vulkan's include path: with Homebrew that is the
    # shared /opt/homebrew/include, whose other libraries (fmt, ...) would shadow Conan's.
    file(REAL_PATH "${Vulkan_INCLUDE_DIR}/vulkan/vulkan.h" _vk_header)
    cmake_path(GET _vk_header PARENT_PATH _vk_include)
    cmake_path(GET _vk_include PARENT_PATH _vk_include)
    target_include_directories(engine SYSTEM PRIVATE ${_vk_include} ${PROJECT_SOURCE_DIR}/third_party/vma)
    target_link_libraries(engine PRIVATE ${Vulkan_LIBRARY})
    target_compile_definitions(engine PUBLIC ENGINE_HAS_VULKAN)
    if(APPLE)
        # Homebrew's layer manifests name the validation layer library without a path, which
        # dlopen only looks up in the executable's rpaths: add the loader's directory there.
        cmake_path(GET Vulkan_LIBRARY PARENT_PATH _vk_lib_dir)
        target_link_options(engine INTERFACE "LINKER:-rpath,${_vk_lib_dir}")
    endif()
    # Vulkan structs are initialized as {VK_STRUCTURE_TYPE_...} with the rest zeroed (the API's
    # idiom), which -Wextra reports as missing field initializers.
    set_source_files_properties(
        rendering/vulkan/VulkanCommandList.cpp rendering/vulkan/VulkanDevice.cpp
        rendering/vulkan/VulkanPipelines.cpp rendering/vulkan/VulkanRayTracing.cpp
        rendering/vulkan/VulkanSwapchain.cpp
        PROPERTIES COMPILE_OPTIONS "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-missing-field-initializers>")
    # Third-party implementation file: no engine warning flags.
    set_source_files_properties(rendering/vulkan/VulkanMemory.cpp PROPERTIES COMPILE_OPTIONS
        "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>")
    message(STATUS "Vulkan backend: ON (${Vulkan_LIBRARY})")
else()
    message(STATUS "Vulkan backend: OFF")
endif()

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

# The runtime executable: `engine <simulation-folder>`.
add_executable(engine_runtime main.cpp)
set_target_properties(engine_runtime PROPERTIES OUTPUT_NAME engine)
target_link_libraries(engine_runtime PRIVATE engine::engine)
engine_set_warnings(engine_runtime)

# ---- Rendering dependencies -------------------------------------------------------------
# glm is PUBLIC (math types appear in public headers). fastgltf, stb and Dear ImGui are
# implementation details: PRIVATE. stb: `#include <stb_image.h>` (define
# STB_IMAGE_IMPLEMENTATION in exactly one .cpp). fastgltf: `#include <fastgltf/core.hpp>`.
target_link_libraries(engine PUBLIC glm::glm)
target_link_libraries(engine PRIVATE fastgltf::fastgltf stb::stb)
# Phase 3: KTX2 loading and Basis Universal transcoding (`#include <ktx.h>`), and
# MikkTSpace tangent generation (`#include <mikktspace.h>`). Both PRIVATE.
# Found here rather than in the top-level CMakeLists.txt: only the engine library uses them.
find_package(Ktx REQUIRED CONFIG)
find_package(mikktspace REQUIRED CONFIG)
target_link_libraries(engine PRIVATE KTX::ktx mikktspace::mikktspace)
# Phase 6b: meshoptimizer (`#include <meshoptimizer.h>`) for LOD generation and vertex
# cache/fetch optimization at asset load (assets/MeshLod.cpp only). PRIVATE.
find_package(meshoptimizer REQUIRED CONFIG)
target_link_libraries(engine PRIVATE meshoptimizer::meshoptimizer)
# Virtual geometry: meshoptimizer's cluster LOD builder (`#include <clusterlod.h>`, MIT, vendored in
# third_party/meshoptimizer_clusterlod: not part of the Conan package; header-only, implemented in
# engine/assets/ClusterLod.cpp only).
target_include_directories(engine PRIVATE ${PROJECT_SOURCE_DIR}/third_party/meshoptimizer_clusterlod)
set_source_files_properties(assets/ClusterLod.cpp PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>")
# Phase 10b: xatlas (MIT, vendored in third_party/xatlas: not on ConanCenter) for lightmap UV
# generation (`#include <xatlas.h>`, engine/assets/LightmapUv.cpp only). Third-party code: built
# without the engine's warning flags; single-threaded, so the charts and their packing are the
# same on every run (bakes are deterministic).
add_library(xatlas STATIC ${PROJECT_SOURCE_DIR}/third_party/xatlas/xatlas.cpp)
target_include_directories(xatlas PUBLIC ${PROJECT_SOURCE_DIR}/third_party/xatlas)
target_compile_definitions(xatlas PRIVATE XA_MULTITHREADED=0)
target_compile_options(xatlas PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)
target_link_libraries(engine PRIVATE xatlas)
target_compile_definitions(engine PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS)

# Dear ImGui (docking branch) core comes from Conan; the platform/renderer backends ship
# as sources under res/bindings and are compiled here.
# imgui_INCLUDE_DIRS is set by the Conan-generated find_package(imgui) config.
list(GET imgui_INCLUDE_DIRS 0 _imgui_inc0)
cmake_path(APPEND _imgui_inc0 ".." "res" "bindings" OUTPUT_VARIABLE IMGUI_BINDINGS_DIR)
cmake_path(NORMAL_PATH IMGUI_BINDINGS_DIR)
if(NOT EXISTS "${IMGUI_BINDINGS_DIR}/imgui_impl_sdl3.cpp")
    message(FATAL_ERROR "Dear ImGui backends not found at ${IMGUI_BINDINGS_DIR}")
endif()
add_library(imgui_backends STATIC "${IMGUI_BINDINGS_DIR}/imgui_impl_sdl3.cpp")
if(APPLE)
    target_sources(imgui_backends PRIVATE "${IMGUI_BINDINGS_DIR}/imgui_impl_metal.mm")
    target_compile_options(imgui_backends PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(imgui_backends PUBLIC "-framework Metal" "-framework QuartzCore"
        "-framework Foundation")
endif()
target_include_directories(imgui_backends PUBLIC "${IMGUI_BINDINGS_DIR}")
target_link_libraries(imgui_backends PUBLIC imgui::imgui ${ENGINE_SDL_TARGET})
# Third-party code: no engine warning flags. Usage: #include <imgui_impl_sdl3.h>, <imgui_impl_metal.h>
target_link_libraries(engine PRIVATE imgui_backends)

# ---- Phase 4: ECS, scene format and scripting -------------------------------------------
# EnTT is PUBLIC: the registry appears in ecs/ and scene/ headers (Scene, components).
# nlohmann/json is PRIVATE: only core/JsonUtil.h (an internal header) and .cpp files use it.
# Lua and sol2 are PRIVATE and used only inside scripting/ (.cpp files and the internal
# scripting/bindings/Bindings.h).
target_link_libraries(engine PUBLIC EnTT::EnTT)
target_link_libraries(engine PRIVATE nlohmann_json::nlohmann_json sol2::sol2 lua::lua)
# sol2: check argument types and stack use on every call into and out of Lua, so script
# mistakes become Lua errors (caught and logged) instead of undefined behaviour.
target_compile_definitions(engine PRIVATE SOL_ALL_SAFETIES_ON=1 SOL_PRINT_ERRORS=0)

# ---- Phase 7: physics ------------------------------------------------------------------
# Jolt is PRIVATE and used only inside physics/ (its headers are included by the .cpp files
# there and the internal physics/JoltCommon.h). The Conan package builds Jolt without RTTI
# and exceptions; the files that derive from Jolt classes are compiled without RTTI too, so
# they do not need Jolt typeinfo that the library does not contain.
target_link_libraries(engine PRIVATE Jolt::Jolt)
set(ENGINE_JOLT_SOURCES physics/JoltCommon.cpp physics/PhysicsWorld.cpp)
set_source_files_properties(${ENGINE_JOLT_SOURCES} PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/GR-,-fno-rtti>")
# Jolt's class layouts depend on JPH_DEBUG / JPH_ENABLE_ASSERTS, which Jolt derives from
# NDEBUG. The files that include Jolt must see the same NDEBUG as the library was built
# with. Recommended: an optimized Jolt in Debug engine builds too (an unoptimized Jolt is
# 10-50x slower: the character against Sponza takes hundreds of ms per frame), with
#   conan install . -s build_type=Debug -s "joltphysics/*:build_type=Release" ...
# The build type of the Jolt package is read from its Conan package info.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _engine_cfg)
set(_jolt_info "${joltphysics_PACKAGE_FOLDER_${_engine_cfg}}/conaninfo.txt")
set(_jolt_build_type "${CMAKE_BUILD_TYPE}")
if(EXISTS "${_jolt_info}")
    file(STRINGS "${_jolt_info}" _jolt_bt REGEX "^build_type=")
    string(REPLACE "build_type=" "" _jolt_build_type "${_jolt_bt}")
endif()
if(NOT _jolt_build_type STREQUAL "Debug" AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    set_property(SOURCE ${ENGINE_JOLT_SOURCES} APPEND PROPERTY COMPILE_DEFINITIONS NDEBUG)
    message(STATUS "Jolt: ${_jolt_build_type} library in a Debug build; its headers are compiled with NDEBUG")
elseif(_jolt_build_type STREQUAL "Debug" AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(FATAL_ERROR "Jolt is a Debug build but the engine is ${CMAKE_BUILD_TYPE}: run conan install with "
                        "-s \"joltphysics/*:build_type=Release\"")
elseif(_jolt_build_type STREQUAL "Debug")
    message(WARNING "Jolt is an unoptimized Debug build: physics will be very slow. Install it optimized with "
                    "conan install . -s build_type=Debug -s \"joltphysics/*:build_type=Release\" ...")
endif()

# ---- Audio (plan 3.9) -------------------------------------------------------------------
# miniaudio (MIT-0 / public domain, header-only on ConanCenter) is PRIVATE and used only inside
# audio/ (AudioEngine.cpp includes it). Its implementation is compiled once, in its own library
# without the engine's warning flags (third-party code). The MA_NO_* options change miniaudio's
# struct layouts, so they are PUBLIC on that library: every file that includes miniaudio.h sees
# the same ones. No resource manager (the engine decodes on its own job system), no encoders.
find_package(miniaudio REQUIRED CONFIG)
add_library(miniaudio_impl STATIC audio/MiniaudioImpl.cpp)
target_link_libraries(miniaudio_impl PUBLIC miniaudio::miniaudio)
target_compile_definitions(miniaudio_impl PUBLIC MA_NO_RESOURCE_MANAGER MA_NO_ENCODING)
target_compile_options(miniaudio_impl PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)
target_link_libraries(engine PRIVATE miniaudio_impl)

# ---- Phase 9a: terrain ------------------------------------------------------------------
# The CPU terrain height function evaluates ~370M noise lattice cells for a 4097^2 terrain at
# scene load (simulation/TerrainNoise.h): optimized in every build type, or a Debug build
# would load a terrain for tens of seconds. (Not with MSVC: /O2 conflicts with Debug's /RTC1.)
set_source_files_properties(simulation/TerrainNoise.cpp simulation/TerrainErosion.cpp PROPERTIES COMPILE_OPTIONS
    "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O2>")

# ---- Tracy ------------------------------------------------------------------------------
# Only core/Profiler.h includes Tracy headers. PUBLIC so that code using the macros compiles.
if(ENGINE_ENABLE_TRACY)
    target_link_libraries(engine PUBLIC Tracy::TracyClient)
    # TRACY_ON_DEMAND must match the Conan option tracy/*:on_demand=True in conanfile.py.
    target_compile_definitions(engine PUBLIC ENGINE_TRACY_ENABLED TRACY_ON_DEMAND)
endif()

# ---- Apple: Objective-C++ with ARC, Metal frameworks ------------------------------------
if(APPLE)
    target_compile_options(engine PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    # CAMetalLayer lives in QuartzCore; MetalFX is for Phase 3 upscaling.
    target_link_libraries(engine PUBLIC "-framework Metal" "-framework QuartzCore"
        "-framework MetalFX" "-framework Foundation" "-framework AppKit")
endif()

# ---- Shaders (Slang, compiled ahead of time) ---------------------------------------------
# Outputs land in <build>/engine/shaders/, next to the `engine` binary.
set(ENGINE_SHADER_SOURCES
    rendering/shaders/atmosphere_multiscatter.slang
    rendering/shaders/atmosphere_skyview.slang
    rendering/shaders/atmosphere_transmittance.slang
    rendering/shaders/auto_exposure.slang
    rendering/shaders/bloom.slang
    rendering/shaders/clouds_composite.slang
    rendering/shaders/clouds_march.slang
    rendering/shaders/clouds_noise.slang
    rendering/shaders/clouds_shadow.slang
    rendering/shaders/clouds_temporal.slang
    rendering/shaders/contact_shadows.slang
    rendering/shaders/cull_hiz.slang
    rendering/shaders/debug_lines.slang
    rendering/shaders/ibl_brdf_lut.slang
    rendering/shaders/ibl_convolve.slang
    rendering/shaders/fluid_composite.slang
    rendering/shaders/fluid_copy.slang
    rendering/shaders/fluid_simulate.slang
    rendering/shaders/fluid_smooth.slang
    rendering/shaders/fluid_splat.slang
    rendering/shaders/fog_inject.slang
    rendering/shaders/fsr_upscale.slang
    rendering/shaders/gpu_cull.slang
    rendering/shaders/grass.slang
    rendering/shaders/grass_trail.slang
    rendering/shaders/grass_cull.slang
    rendering/shaders/fog_integrate.slang
    rendering/shaders/ibl_equirect.slang
    rendering/shaders/ibl_sky_capture.slang
    rendering/shaders/imgui.slang
    rendering/shaders/impostor.slang
    rendering/shaders/impostor_bake.slang
    rendering/shaders/lightmap_denoise.slang
    rendering/shaders/ocean.slang
    rendering/shaders/ocean_copy.slang
    rendering/shaders/ocean_local.slang
    rendering/shaders/ocean_simulate.slang
    rendering/shaders/ocean_textures.slang
    rendering/shaders/particle_emit_mesh.slang
    rendering/shaders/particle_render.slang
    rendering/shaders/particle_sim.slang
    rendering/shaders/particle_textures.slang
    rendering/shaders/pbr.slang
    rendering/shaders/probe_blend.slang
    rendering/shaders/probe_debug.slang
    rendering/shaders/probe_gather.slang
    rendering/shaders/probe_materials.slang
    rendering/shaders/probe_trace.slang
    rendering/shaders/shadow.slang
    rendering/shaders/skinning.slang
    rendering/shaders/sky.slang
    rendering/shaders/sky_atmosphere.slang
    rendering/shaders/ssao_blur.slang
    rendering/shaders/ssr_composite.slang
    rendering/shaders/ssr_hiz.slang
    rendering/shaders/ssr_temporal.slang
    rendering/shaders/ssr_trace.slang
    rendering/shaders/ssao_depth.slang
    rendering/shaders/ssao_gtao.slang
    rendering/shaders/taa.slang
    rendering/shaders/terrain.slang
    rendering/shaders/terrain_cull.slang
    rendering/shaders/terrain_generate.slang
    rendering/shaders/terrain_normals.slang
    rendering/shaders/terrain_patch.slang
    rendering/shaders/terrain_shadow.slang
    rendering/shaders/terrain_textures.slang
    rendering/shaders/tonemap.slang
    rendering/shaders/triangle.slang
    rendering/shaders/vegetation.slang
    rendering/shaders/vgeo_cull.slang
    rendering/shaders/vgeo_raster.slang
    rendering/shaders/vgeo_merge.slang
    rendering/shaders/vgeo_tiles.slang
    rendering/shaders/vegetation_cull.slang
    rendering/shaders/vegetation_shadow.slang
    rendering/shaders/water.slang
    rendering/shaders/water_simulate.slang)
engine_add_shaders(TARGET engine_runtime SOURCES ${ENGINE_SHADER_SOURCES})

# Shared shader code (#include'd, not compiled on its own). engine_add_shaders() only
# tracks each .slang file itself, so make every shader output depend on the includes too.
set(ENGINE_SHADER_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/atmosphere.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/cloud_shadow.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/clouds_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/fog_apply.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/impostor_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/impostor_draw.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/instance_data.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/instancing.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/fluid_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/fluid_draw.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/ocean_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/ocean_spectrum.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/particle_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/particle_sim.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/pbr_lighting.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/probe_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/probe_reflections.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/ssao_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/ssr_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/terrain_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/terrain_noise.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/terrain_weights.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/vegetation_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/water_lighting.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/vgeo_common.slang
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders/include/wind.slang)
foreach(_shader IN LISTS ENGINE_SHADER_SOURCES)
    cmake_path(GET _shader STEM _stem)
    set(_outputs "${CMAKE_CURRENT_BINARY_DIR}/shaders/${_stem}.spv")
    if(APPLE)
        list(APPEND _outputs "${CMAKE_CURRENT_BINARY_DIR}/shaders/${_stem}.metal")
    endif()
    foreach(_out IN LISTS _outputs)
        add_custom_command(OUTPUT "${_out}" APPEND DEPENDS ${ENGINE_SHADER_INCLUDES})
    endforeach()
endforeach()

# Shader hot reloading (rendering/ShaderHotReload.h), Debug builds only: the renderer
# watches the Slang sources and recompiles them with slangc on a worker thread. Release
# builds load the prebuilt libraries only. Uses the slangc that builds the shaders above,
# run as a process (no Slang library linked into the engine).
target_compile_definitions(engine PRIVATE
    $<$<CONFIG:Debug>:ENGINE_SHADER_HOT_RELOAD>
    $<$<CONFIG:Debug>:ENGINE_SHADER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/rendering/shaders">
    $<$<CONFIG:Debug>:ENGINE_SLANGC_PATH="${ENGINE_SLANGC}">)

# ---- Editor (Phase 12) ----------------------------------------------------------------
# Its own library, linked into the executable only (engine/editor/CMakeLists.txt).
add_subdirectory(editor)
# Inter (SIL OFL 1.1, see THIRD_PARTY_NOTICES.md) next to the executable.
add_custom_command(TARGET engine_runtime POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/editor/fonts $<TARGET_FILE_DIR:engine_runtime>/fonts
    COMMENT "Copying the editor fonts")
