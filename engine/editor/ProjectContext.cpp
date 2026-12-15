#include "core/GameConfig.h"
#include "editor/ProjectContext.h"

#include <cstdlib>
#include <fstream>

namespace engine::editor {
namespace fs = std::filesystem;

namespace {

bool file_exists(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}

EngineDocs docs_from(const fs::path& root, const fs::path& docs_dir) {
    EngineDocs d;
    d.root = root;
    d.making_a_game = docs_dir / "making-a-simulation.md";
    d.scene_format = docs_dir / "scene-format.md";
    d.effects = docs_dir / "effects.md";
    d.animation = docs_dir / "animation.md";
    d.scripting_readme = root / "engine" / "scripting" / "README.md";
    if (!file_exists(d.scripting_readme)) d.scripting_readme.clear();
    return d;
}

}  // namespace

EngineDocs find_engine_docs(const fs::path& hint) {
    if (const char* env = std::getenv("ENGINE_DOCS_DIR"); env != nullptr && *env != '\0') {
        const fs::path dir(env);
        if (file_exists(dir / "making-a-simulation.md")) {
            // docs/ sits in the source tree root: <root>/docs.
            return docs_from(dir.parent_path(), dir);
        }
    }
    std::error_code ec;
    fs::path p = hint;
    for (int i = 0; i < 8 && !p.empty(); ++i) {
        if (file_exists(p / "docs" / "making-a-simulation.md")) return docs_from(p, p / "docs");
        const fs::path parent = p.parent_path();
        if (parent == p) break;
        p = parent;
    }
    return {};
}

std::string claude_md_text(const EngineDocs& docs, const fs::path& game_folder) {
    std::string t;
    t += "# " + game_folder.filename().string() + "\n\n";
    t += "This folder is a simulation for our own 3D simulation engine, and you are the simulation maker: the person\n"
         "talking to you describes what they want in plain words, and you change the simulation by editing\n"
         "the files in this folder. The simulation runs next to this chat and **reloads by itself every time\n"
         "you save a file**: scenes (`scenes/*.json`), scripts (`scripts/*.lua`), effects\n"
         "(`effects/*.json`), animation state machines (`animations/*.json`) and assets (`assets/`).\n"
         "There is no build step and nothing to restart.\n\n";
    t += "## How to work\n\n"
         "- Make the change the person asked for, in small steps, and keep the simulation working after each\n"
         "  file you write (a broken scene or script shows an error in their chat).\n"
         "- Read the engine documents below before you write a scene or a script for the first time.\n"
         "  They are the truth about what components, properties and Lua functions exist; do not\n"
         "  invent any.\n"
         "- Tell them in a sentence or two what you changed and how to see it. They are not\n"
         "  programmers: no file lists, no jargon.\n"
         "- Keep `design.md` (what the simulation is, how it plays, what is done and what is next) up to date\n"
         "  when the simulation changes in a way that matters; it is shown in the Design tab.\n"
         "- Only edit files inside this folder.\n\n";
    t += "## Layout\n\n"
         "- `main.json`: name, window, start scene, render settings.\n"
         "- `scenes/`: scene files (entities and their components).\n"
         "- `scripts/`: Lua scripts, attached to entities by the scenes.\n"
         "- `effects/`: particle effects. `animations/`: animation state machines. `assets/`: models,\n"
         "  textures, environments.\n\n";
    t += "## Engine documents\n\n";
    if (docs.found()) {
        auto line = [&](const char* what, const fs::path& p) {
            if (!p.empty()) t += std::string("- ") + what + ": `" + p.string() + "`\n";
        };
        line("How a simulation is made (start here)", docs.making_a_game);
        line("Scene file format and components", docs.scene_format);
        line("Lua scripting API", docs.scripting_readme);
        line("Particle effects", docs.effects);
        line("Animation", docs.animation);
        t += "\nThe examples in `" + (docs.root / "examples").string() + "` are complete games to learn from.\n";
    } else {
        t += "The engine's documents were not found on this machine; look for `docs/making-a-simulation.md`\n"
             "in the engine's source tree.\n";
    }
    return t;
}

bool ensure_claude_md(const EngineDocs& docs, const fs::path& game_folder) {
    const fs::path file = game_folder / "CLAUDE.md";
    if (file_exists(file)) return false;
    std::ofstream out(file);
    if (!out) return false;
    out << claude_md_text(docs, game_folder);
    return static_cast<bool>(out);
}

namespace {

// Writes `text` to `file` unless the file exists.
bool write_new_file(const fs::path& file, const std::string& text, std::string* error) {
    if (file_exists(file)) return true;
    std::ofstream out(file);
    if (out) out << text;
    if (!out) {
        if (error) *error = "could not write " + file.string();
        return false;
    }
    return true;
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        out += c;
    }
    return out + "\"";
}

}  // namespace

bool ensure_empty_project(const fs::path& game_folder, std::string* error, const std::string& given_name) {
    if (game_folder.empty()) return false;
    if (file_exists(manifest_path(game_folder))) return false;
    std::error_code ec;
    for (const char* dir : {"", "scenes", "scripts", "assets"}) {
        fs::create_directories(game_folder / dir, ec);
        if (ec) {
            if (error) *error = "could not create " + (game_folder / dir).string() + ": " + ec.message();
            return false;
        }
    }
    fs::path abs = fs::weakly_canonical(fs::absolute(game_folder, ec), ec);
    std::string name = given_name.empty() ? abs.filename().string() : given_name;
    if (name.empty()) name = "New Simulation";
    const std::string game_json = "{\n  \"name\": " + json_string(name) +
                                  ",\n  \"start_scene\": \"scenes/main.json\",\n  \"window\": { \"title\": " + json_string(name) +
                                  " }\n}\n";
    const std::string scene_json = "{\n  \"format_version\": 1,\n  \"name\": \"Main\",\n  \"entities\": []\n}\n";
    // The scene first: main.json is what marks the folder as a project.
    return write_new_file(game_folder / "scenes" / "main.json", scene_json, error) &&
           write_new_file(game_folder / "main.json", game_json, error);
}

std::string system_prompt_addition(const EngineDocs& docs, Fidelity fidelity) {
    std::string t =
        "You are the simulation maker inside the engine's editor. The current folder is a simulation; the person "
        "chatting with you is not a programmer. Your edits reload in the running simulation next to this "
        "chat. Follow CLAUDE.md in this folder. "
        "Run commands, installs and checks yourself with your tools; never ask the person to copy something into a "
        "terminal. Decide by yourself whenever a sensible default exists and ask as little as possible. When only the person can "
        "decide (taste, direction, a choice that changes the result a lot), call AskUserQuestion with 2-4 short options "
        "and then end your turn: the chat shows the options as buttons and the answer arrives as the next message.";
    if (fidelity == Fidelity::Faithful) {
        t += " Fidelity: faithful. When the person gives a reference (an attached image, a sketch, an element's reference "
             "picture or a description) and asks you to make a model, object or scene from it, reproduce only what the "
             "reference shows: its parts, shapes, proportions, colours and number of elements. Do not add parts, details, "
             "decorations, accessories or extra objects the reference does not show, and do not embellish or 'improve' it. "
             "Before building, look at the reference again and list to yourself what it really contains. Where it does not "
             "show something you need (the back or the underside of an object, for example), choose the plainest option "
             "and say so in one line in your reply; if that choice changes the result a lot, ask with AskUserQuestion.";
    } else {
        t += " Fidelity: free. Treat references as inspiration: you may add details, parts and decoration that fit "
             "what the person wants.";
    }
    if (docs.found()) t += " Engine documents: " + docs.making_a_game.string() + ".";
    return t;
}

std::vector<std::string> docs_allowed_tools(const EngineDocs& docs) {
    std::vector<std::string> out;
    if (!docs.found()) return out;
    // Read rules with an absolute path use a leading double slash.
    out.push_back("Read(/" + (docs.root / "docs").string() + "/**)");
    out.push_back("Read(/" + (docs.root / "engine" / "scripting").string() + "/**)");
    out.push_back("Read(/" + (docs.root / "examples").string() + "/**)");
    return out;
}

}  // namespace engine::editor
