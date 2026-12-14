# The editor (`engine <game> --editor`): a chat connected to Claude Code next to the running game.
# A separate static library, linked only into the executable: the engine library does not depend
# on it (the runtime reaches it through core/EditorHooks.h).
add_library(engine_editor STATIC
    AnnotateWindow.cpp
    ChatController.cpp
    ChatModel.cpp
    ChatPanel.cpp
    ClaudeProcess.cpp
    ClaudeProtocol.cpp
    CurveWidgets.cpp
    Editor.cpp
    EditorUi.cpp
    GamePanel.cpp
    ImageBackend.cpp
    ImageAnnotation.cpp
    Markdown.cpp
    MarkdownView.cpp
    ParticleEditing.cpp
    Gizmo.cpp
    SceneEditing.cpp
    SceneEditorWindow.cpp
    ParticleEditorWindow.cpp
    ProjectContext.cpp
    ProjectList.cpp
    ReferenceStore.cpp
    SessionStore.cpp
    Sketch.cpp
    SketchWindow.cpp
    StartPage.cpp
    ToolPanels.cpp
)
add_library(engine::editor ALIAS engine_editor)
target_include_directories(engine_editor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
# Dear ImGui and nlohmann/json are implementation details of the editor. SDL stays inside
# engine/platform (processes, clipboard and text input go through it).
target_link_libraries(engine_editor PUBLIC engine::engine)
target_link_libraries(engine_editor PRIVATE imgui::imgui nlohmann_json::nlohmann_json)
# Where the sources are, to find the engine's documents and (without a copy next to the
# executable) the fonts.
target_compile_definitions(engine_editor PRIVATE ENGINE_EDITOR_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
engine_set_warnings(engine_editor)

target_link_libraries(engine_runtime PRIVATE engine_editor)
