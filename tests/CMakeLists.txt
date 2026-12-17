include(Catch)

add_executable(engine_tests
    animation/AllocationTests.cpp
    animation/AnimationFeatureTests.cpp
    animation/AnimationTests.cpp
    animation/SampleModelTests.cpp
    assets/AssetManagerTests.cpp
    assets/AssetPipelineTests.cpp
    assets/EffectFileTests.cpp
    assets/EnvironmentTests.cpp
    assets/FormatTests.cpp
    assets/GeneratedModelTests.cpp
    assets/GltfSkinTests.cpp
    assets/ImageTests.cpp
    assets/Bc6hTests.cpp
    assets/LightmapUvTests.cpp
    assets/MeshLodTests.cpp
    assets/ClusterLodTests.cpp
    assets/Ktx2TranscodeTests.cpp
    assets/TangentTests.cpp
    audio/AudioEngineTests.cpp
    core/CommandLineTests.cpp
    editor/ChatModelTests.cpp
    editor/ClaudeProcessTests.cpp
    editor/ClaudeProtocolTests.cpp
    editor/ImageAnnotationTests.cpp
    editor/ImageBackendTests.cpp
    editor/LocalBackendTests.cpp
    editor/MarkdownTests.cpp
    editor/ParticleEditingTests.cpp
    editor/SceneEditingTests.cpp
    editor/GizmoMathTests.cpp
    editor/ProjectListTests.cpp
    editor/ReferenceStoreTests.cpp
    editor/SessionStoreTests.cpp
    editor/SketchTests.cpp
    core/EventDispatcherTests.cpp
    core/GameConfigTests.cpp
    core/JobSystemTests.cpp
    core/LogTests.cpp
    core/TimeTests.cpp
    ecs/TransformTests.cpp
    physics/BuoyancyTests.cpp
    physics/PhysicsWorldTests.cpp
    platform/InputTests.cpp
    rendering/AtmosphereTests.cpp
    rendering/AutoExposureGpuTests.cpp
    rendering/CameraTests.cpp
    rendering/ChunkRenderGpuTests.cpp
    rendering/VirtualGeometryGpuTests.cpp
    rendering/WaterGpuTests.cpp
    rendering/DrawBatchingTests.cpp
    rendering/LodCrossFadeTests.cpp
    rendering/ImpostorTests.cpp
    rendering/LightmapBakeTests.cpp
    rendering/LightmapGpuTests.cpp
    rendering/LocalShadowsTests.cpp
    rendering/ParticleMeshTests.cpp
    rendering/ParticleTests.cpp
    rendering/PresentPacerTests.cpp
    rendering/RenderQualityTests.cpp
    rendering/ProbeGpuTests.cpp
    rendering/ProbeGridTests.cpp
    rendering/RenderGraphTests.cpp
    rendering/ShadowCascadesTests.cpp
    rendering/SpatialUpscalerTests.cpp
    rendering/SpirvReflectionTests.cpp
    rendering/StagingRingTests.cpp
    rendering/TemporalJitterTests.cpp
    runtime/AnimationFeatureSessionTests.cpp
    runtime/AnimationSessionTests.cpp
    runtime/AudioSessionTests.cpp
    runtime/DestructionSessionTests.cpp
    runtime/EffectsSessionTests.cpp
    runtime/FluidSessionTests.cpp
    runtime/GameSessionTests.cpp
    runtime/RainOcclusionTests.cpp
    runtime/ImpostorSessionTests.cpp
    runtime/OceanSessionTests.cpp
    runtime/ProbeSessionTests.cpp
    runtime/TerrainSessionTests.cpp
    runtime/VegetationSessionTests.cpp
    runtime/WaterSessionTests.cpp
    runtime/WeatherSessionTests.cpp
    scene/AudioComponentTests.cpp
    scene/ExposureComponentTests.cpp
    scene/FluidComponentTests.cpp
    scene/DestructibleComponentTests.cpp
    scene/LightmapComponentTests.cpp
    scene/OceanComponentTests.cpp
    scene/WaterComponentTests.cpp
    scene/ParticlesComponentTests.cpp
    scene/PhysicsComponentTests.cpp
    scene/ProbeComponentTests.cpp
    scene/SceneSerializerTests.cpp
    scene/TerrainComponentTests.cpp
    scene/VegetationComponentTests.cpp
    scene/WeatherComponentTests.cpp
    scripting/EffectsScriptTests.cpp
    scripting/ExposureScriptTests.cpp
    scripting/FluidScriptTests.cpp
    scripting/DestructionBindingsTests.cpp
    scripting/LightmapScriptTests.cpp
    scripting/PhysicsScriptTests.cpp
    scripting/ProbeScriptTests.cpp
    scripting/ScriptApiTests.cpp
    scripting/ScriptHostTests.cpp
    scripting/WeatherScriptTests.cpp
    scripting/WindScriptTests.cpp
    simulation/FluidGpuTests.cpp
    simulation/FluidAnisotropyTests.cpp
    simulation/FluidTests.cpp
    simulation/FractureTests.cpp
    simulation/OceanGpuTests.cpp
    simulation/OceanTests.cpp
    simulation/ShallowWaterTests.cpp
    simulation/TerrainErosionTests.cpp
    simulation/TerrainGpuTests.cpp
    simulation/TerrainTests.cpp
    simulation/VegetationTests.cpp
    simulation/WeatherTests.cpp
    simulation/WeatherThunderTests.cpp
    simulation/WindTests.cpp
)
target_include_directories(engine_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(engine_tests PRIVATE engine::engine engine_editor nlohmann_json::nlohmann_json Catch2::Catch2WithMain)
engine_set_warnings(engine_tests)
# The KTX2 transcode test encodes a small KTX2 file with libktx (Apache-2.0).
find_package(Ktx REQUIRED CONFIG)
target_link_libraries(engine_tests PRIVATE KTX::ktx)
# Lets tests load sample assets that live in the repository (examples/hello).
target_compile_definitions(engine_tests PRIVATE ENGINE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# GPU tests (tests/simulation/TerrainGpuTests.cpp) load the compiled shaders, which the
# engine runtime target builds.
target_compile_definitions(engine_tests PRIVATE ENGINE_SHADER_DIR="${PROJECT_BINARY_DIR}/engine/shaders")
add_dependencies(engine_tests engine_runtime)
# The live built-in generator test ("[imagegen-live]") runs the engine-imagegen built next to the engine.
target_compile_definitions(engine_tests PRIVATE ENGINE_IMAGEGEN_TEST_PROGRAM="${PROJECT_BINARY_DIR}/engine/engine-imagegen")

catch_discover_tests(engine_tests)
