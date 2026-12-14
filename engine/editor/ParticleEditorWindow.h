#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "rendering/ParticleEffect.h"

// The particle editor (docs/particles-editor.md): edits one effect file (effects/*.json) as an
// fx::EffectDesc, drawn inside the editor's Particles tab (GamePanel), next to the list of the game's
// effects and above the viewer that plays the effect. Every change is saved shortly after the last
// edit, so the effect's hot reload shows it in the viewer. Built-in effects are read-only ("Save
// as" makes a copy); a file with "extends" is written whole only after the user agrees to it.
namespace engine::editor {

class ParticleEditorWindow {
public:
    struct Result {
        bool saved = false;      // the file was written this frame
        bool restart = false;    // "Restart": play the effect's instances again from the start
        std::string saved_as;    // a new file now holds the effect (first save, "Save as"), game-relative
    };

    // `reference`: the effect to open ("effects/x.json" or "builtin:fire"); empty or a missing file
    // = a new effect, saved at `new_path` (game-relative, under effects/).
    void open(const std::filesystem::path& game_folder, const std::string& reference, const std::string& new_path);
    void close() { open_ = false; }
    bool is_open() const { return open_; }
    // Whether the effect's file exists (a new effect exists after its first save).
    bool exists_on_disk() const { return builtin_ || !is_new_; }
    // The game-relative file being edited (empty for a built-in that has not been saved as a copy).
    const std::string& file() const { return file_; }
    // The reference the running scene uses for this effect (the file, or "builtin:<name>").
    const std::string& reference() const { return reference_; }

    // Every frame, shown or not: textures picked in the system dialog, reloads from disk, the
    // delayed save.
    Result update(double now);
    // The editor's controls in the rectangle pos/size of the current window (the Particles tab).
    Result draw(double now, float x, float y, float width, float height);

private:
    enum Selection : int { kLight = -1, kSummary = -2 };

    void draw_toolbar(double now, Result& result);
    void draw_emitter_list();
    void draw_emitter(fx::EmitterDesc& e, std::size_t index);
    void draw_light();
    void draw_summary();
    void draw_save_as(Result& result);
    void apply_template(std::size_t index);
    bool writable() const;
    // Writes the effect when it parses back cleanly; false (with error_) otherwise.
    bool save(double now);
    void reload_if_changed_on_disk(double now);
    void undo();
    void redo();
    void take_picked_textures();

    bool open_ = false;
    std::filesystem::path game_folder_;
    std::string reference_;  // as the scene names it
    std::string file_;       // where saves go (game-relative); empty = read-only built-in
    bool builtin_ = false;
    bool is_new_ = false;    // the file does not exist yet
    std::string extends_;    // the file's "extends" base, when it has one
    bool extends_accepted_ = false;

    fx::EffectDesc desc_;
    std::string saved_text_;  // what the file holds (write_effect of the last save or load)
    bool dirty_ = false;
    double edited_at_ = 0.0;
    std::filesystem::file_time_type file_time_{};
    double disk_checked_ = 0.0;

    // Undo: snapshots before each edit gesture (a drag is one gesture).
    std::vector<fx::EffectDesc> undo_, redo_;
    bool gesture_open_ = false;

    int selected_ = 0;  // emitter index, or kLight / kSummary
    std::string status_;
    std::string error_;
    std::vector<std::string> warnings_;
    std::string save_as_path_;

    // Texture files chosen in the system dialog (on its thread): emitter index, path.
    struct PickedTextures {
        std::mutex mutex;
        std::vector<std::pair<std::size_t, std::string>> items;
    };
    std::shared_ptr<PickedTextures> picked_ = std::make_shared<PickedTextures>();
};

}  // namespace engine::editor
