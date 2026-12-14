#include "editor/ParticleEditorWindow.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

#include <imgui.h>

#include "assets/EffectFile.h"
#include "editor/CurveWidgets.h"
#include "editor/EditorUi.h"
#include "editor/ParticleEditing.h"
#include "platform/Platform.h"

namespace engine::editor {
namespace fs = std::filesystem;

namespace {

constexpr std::size_t kUndoDepth = 100;
constexpr double kSaveDelay = 0.3;  // seconds after the last edit
constexpr auto kClamp = ImGuiSliderFlags_AlwaysClamp;

// Set by the field helpers below when a value changed this frame.
bool g_changed = false;

bool edit(bool changed) {
    g_changed = g_changed || changed;
    return changed;
}

void tip(const char* text) {
    if (text != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", text);
}

int resize_callback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* s = static_cast<std::string*>(data->UserData);
        s->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = s->data();
    }
    return 0;
}

bool input_text(const char* label, std::string& s, const char* hint = nullptr) {
    const ImGuiInputTextFlags flags = ImGuiInputTextFlags_CallbackResize;
    if (hint != nullptr) return ImGui::InputTextWithHint(label, hint, s.data(), s.capacity() + 1, flags, resize_callback, &s);
    return ImGui::InputText(label, s.data(), s.capacity() + 1, flags, resize_callback, &s);
}

bool drag(const char* label, float& v, float speed, float lo, float hi, const char* help = nullptr, const char* fmt = "%.3g") {
    const bool c = ImGui::DragFloat(label, &v, speed, lo, hi, fmt, kClamp);
    tip(help);
    return edit(c);
}

bool drag_range(const char* label, float& a, float& b, float speed, float lo, float hi, const char* help = nullptr,
                const char* fmt = "%.3g") {
    const bool c = ImGui::DragFloatRange2(label, &a, &b, speed, lo, hi, fmt, nullptr, kClamp);
    if (c) {
        a = std::clamp(a, lo, hi);
        b = std::clamp(std::max(a, b), lo, hi);
    }
    tip(help);
    return edit(c);
}

bool drag_vec3(const char* label, glm::vec3& v, float speed, float lo, float hi, const char* help = nullptr) {
    const bool c = ImGui::DragFloat3(label, &v.x, speed, lo, hi, "%.3g", kClamp);
    tip(help);
    return edit(c);
}

bool drag_uint(const char* label, std::uint32_t& v, std::uint32_t lo, std::uint32_t hi, float speed = 1.0f, const char* help = nullptr) {
    int i = static_cast<int>(std::min<std::uint32_t>(v, static_cast<std::uint32_t>(std::numeric_limits<int>::max())));
    const bool c = ImGui::DragInt(label, &i, speed, static_cast<int>(lo), static_cast<int>(hi), "%d", kClamp);
    if (c) v = static_cast<std::uint32_t>(std::clamp(i, static_cast<int>(lo), static_cast<int>(hi)));
    tip(help);
    return edit(c);
}

bool check(const char* label, bool& v, const char* help = nullptr) {
    const bool c = ImGui::Checkbox(label, &v);
    tip(help);
    return edit(c);
}

template <typename E, std::size_t N>
bool combo(const char* label, E& value, const char* const (&names)[N], const char* help = nullptr) {
    int i = static_cast<int>(value);
    const bool c = ImGui::Combo(label, &i, names, static_cast<int>(N));
    if (c) value = static_cast<E>(i);
    tip(help);
    return edit(c);
}

bool color(const char* label, glm::vec3& c, const char* help = nullptr) {
    const bool ch = ImGui::ColorEdit3(label, &c.x, ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
    if (ch) c = glm::max(c, glm::vec3(0.0f));
    tip(help);
    return edit(ch);
}

constexpr const char* kShapeNames[] = {"Point", "Sphere", "Hemisphere", "Cone", "Box", "Disc", "Mesh surface"};
constexpr const char* kModeNames[] = {"Billboard", "Stretched", "Ribbon (trail)"};
constexpr const char* kBlendNames[] = {"Additive (fire, glow)", "Alpha (smoke, dust)", "Premultiplied"};
constexpr const char* kLightingNames[] = {"Unlit", "Lit (sun, sky, lights)"};
constexpr const char* kCollisionNames[] = {"None", "Depth buffer (on screen)", "Height map (rain, snow)"};
constexpr const char* kTextureNames[] = {"Soft circle", "Smoke (flipbook)", "Fire (flipbook)", "Spark", "Rain streak",
                                         "Snowflake",   "Magic glow",       "Magic star",      "Trail"};
static_assert(std::size(kTextureNames) == static_cast<std::size_t>(fx::BuiltinTexture::Count));

std::string read_file(const fs::path& p, bool& ok) {
    std::ifstream in(p, std::ios::binary);
    ok = static_cast<bool>(in);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

std::string lower_ext(const fs::path& p) {
    std::string e = p.extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return e;
}

}  // namespace

void ParticleEditorWindow::open(const fs::path& game_folder, const std::string& reference, const std::string& new_path,
                                const std::string& title) {
    *this = ParticleEditorWindow{};
    open_ = true;
    game_folder_ = game_folder;
    title_ = title.empty() ? reference : title;
    std::error_code ec;
    if (fx::is_builtin_reference(reference)) {
        builtin_ = true;
        reference_ = reference;
        const std::string name = reference.substr(fx::kBuiltinPrefix.size());
        save_as_path_ = new_path.empty() ? "effects/" + name + ".json" : new_path;
        const fx::EffectParseResult r = fx::load_effect(game_folder_, reference);
        desc_ = r.ok() ? *r.effect : effect_from_template(std::size(effect_templates()) - 1, name);
        if (!r.ok() && !r.errors.empty()) error_ = r.errors.front();
        status_ = "Built-in effect: read-only. \"Save as\" makes an editable copy.";
    } else if (!reference.empty() && fs::is_regular_file(game_folder_ / reference, ec)) {
        reference_ = file_ = reference;
        bool ok = false;
        const std::string text = read_file(game_folder_ / reference, ok);
        file_time_ = fs::last_write_time(game_folder_ / reference, ec);
        effect_text_extends(text, &extends_);
        const fx::EffectParseResult r = fx::parse_effect(text, reference, game_folder_);
        if (r.ok()) {
            desc_ = *r.effect;
            warnings_ = r.warnings;
            if (!r.errors.empty()) error_ = r.errors.front() + (r.errors.size() > 1 ? " (and more)" : "");
        } else {
            // A broken file: the editor starts empty, and replaces the file only once agreed to.
            desc_ = effect_from_template(std::size(effect_templates()) - 1, fs::path(reference).stem().string());
            error_ = r.errors.empty() ? "The file could not be read." : r.errors.front();
            extends_ = "(unreadable file)";
        }
        status_ = "Editing " + file_;
    } else {
        // A new effect, saved right away so the preview can show it.
        is_new_ = true;
        reference_ = file_ = reference.empty() ? new_path : reference;
        desc_ = effect_from_template(0, fs::path(file_).stem().string());
        dirty_ = true;
        status_ = "New effect: " + file_;
    }
    fix_emitter_names(desc_);
    saved_text_ = is_new_ ? std::string() : fx::write_effect(desc_);
    if (save_as_path_.empty()) save_as_path_ = file_;
}

bool ParticleEditorWindow::writable() const {
    return !builtin_ && is_writable_effect_path(file_) && (extends_.empty() || extends_accepted_);
}

bool ParticleEditorWindow::save(double now) {
    (void)now;
    fix_emitter_names(desc_);
    const std::string text = fx::write_effect(desc_);
    // Never write what the loader would not take back as it is.
    const fx::EffectParseResult r = fx::parse_effect(text, file_, game_folder_);
    if (!r.ok() || !r.errors.empty()) {
        error_ = "Not saved: " + (r.errors.empty() ? std::string("the effect does not read back") : r.errors.front());
        return false;
    }
    if (std::string e = write_file_atomic(game_folder_ / file_, text); !e.empty()) {
        error_ = "Not saved: " + e;
        return false;
    }
    std::error_code ec;
    file_time_ = fs::last_write_time(game_folder_ / file_, ec);
    warnings_ = r.warnings;
    saved_text_ = text;
    dirty_ = false;
    is_new_ = false;
    extends_.clear();
    error_.clear();
    status_ = "Saved " + file_;
    return true;
}

void ParticleEditorWindow::reload_if_changed_on_disk(double now) {
    if (now - disk_checked_ < 1.0 || file_.empty() || builtin_ || is_new_ || dirty_) return;
    disk_checked_ = now;
    std::error_code ec;
    const fs::path path = game_folder_ / file_;
    const auto time = fs::last_write_time(path, ec);
    if (ec || time == file_time_) return;
    file_time_ = time;
    bool ok = false;
    const std::string text = read_file(path, ok);
    if (!ok) return;
    const fx::EffectParseResult r = fx::parse_effect(text, file_, game_folder_);
    if (!r.ok()) {
        error_ = "The file changed on disk and does not load: " + (r.errors.empty() ? std::string() : r.errors.front());
        return;
    }
    fx::EffectDesc loaded = *r.effect;
    fix_emitter_names(loaded);
    const std::string loaded_text = fx::write_effect(loaded);
    if (loaded_text == saved_text_) return;  // our own save, or an equivalent file
    undo_.push_back(desc_);
    redo_.clear();
    desc_ = std::move(loaded);
    saved_text_ = loaded_text;
    extends_.clear();
    effect_text_extends(text, &extends_);
    extends_accepted_ = false;
    warnings_ = r.warnings;
    error_.clear();
    status_ = "Reloaded: " + file_ + " changed on disk";
    selected_ = std::min(selected_, static_cast<int>(desc_.emitters.size()) - 1);
}

void ParticleEditorWindow::undo() {
    if (undo_.empty()) return;
    redo_.push_back(desc_);
    desc_ = std::move(undo_.back());
    undo_.pop_back();
    dirty_ = true;
    status_ = "Undone";
}

void ParticleEditorWindow::redo() {
    if (redo_.empty()) return;
    undo_.push_back(desc_);
    desc_ = std::move(redo_.back());
    redo_.pop_back();
    dirty_ = true;
    status_ = "Redone";
}

void ParticleEditorWindow::apply_template(std::size_t index) {
    const std::string name = desc_.name;
    desc_ = effect_from_template(index, name);
    selected_ = 0;
}

void ParticleEditorWindow::take_picked_textures() {
    std::vector<std::pair<std::size_t, std::string>> items;
    {
        std::lock_guard<std::mutex> lock(picked_->mutex);
        items.swap(picked_->items);
    }
    for (auto& [index, picked] : items) {
        if (index >= desc_.emitters.size()) continue;
        const fs::path source(picked);
        const std::string ext = lower_ext(source);
        if (ext != ".png" && ext != ".ktx2") {
            error_ = "A particle texture must be a PNG or KTX2 file: " + source.filename().string();
            continue;
        }
        std::error_code ec;
        // Inside the game folder: used where it is. Elsewhere: copied into effects/textures/.
        const fs::path canonical_game = fs::weakly_canonical(game_folder_, ec);
        const fs::path rel = fs::weakly_canonical(source, ec).lexically_relative(canonical_game);
        std::string game_rel;
        if (!rel.empty() && *rel.begin() != "..") {
            game_rel = rel.generic_string();
        } else {
            fs::path target = fs::path("effects/textures") / source.filename();
            for (int n = 2; fs::exists(game_folder_ / target, ec); ++n) {
                target = fs::path("effects/textures") / (source.stem().string() + "-" + std::to_string(n) + ext);
            }
            fs::create_directories((game_folder_ / target).parent_path(), ec);
            fs::copy_file(source, game_folder_ / target, ec);
            if (ec) {
                error_ = "Could not copy " + source.filename().string() + ": " + ec.message();
                continue;
            }
            game_rel = target.generic_string();
        }
        undo_.push_back(desc_);
        redo_.clear();
        auto image = std::make_shared<fx::TextureImage>();
        image->path = game_rel;
        desc_.emitters[index].render.custom_texture = std::move(image);
        dirty_ = true;
        status_ = "Texture: " + game_rel;
    }
}

ParticleEditorWindow::Result ParticleEditorWindow::draw(double now) {
    Result result;
    if (!open_) return result;
    take_picked_textures();
    reload_if_changed_on_disk(now);

    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowSize(ImVec2(860.0f, 660.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(560.0f, 360.0f), ImVec2(FLT_MAX, FLT_MAX));
    const std::string window_title = "Particles: " + title_ + "###particle_editor";
    const bool visible = ImGui::Begin(window_title.c_str(), &open_, ImGuiWindowFlags_NoCollapse);
    if (visible) {
        const fx::EffectDesc before = desc_;
        g_changed = false;
        draw_toolbar(now, result);
        ImGui::Separator();
        ImGui::BeginChild("##emitters", ImVec2(200.0f, 0.0f), ImGuiChildFlags_Borders);
        draw_emitter_list();
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("##details", ImVec2(0.0f, 0.0f));
        ImGui::PushItemWidth(-170.0f);
        if (selected_ == kLight) {
            draw_light();
        } else if (selected_ == kSummary) {
            draw_summary();
        } else if (selected_ >= 0 && static_cast<std::size_t>(selected_) < desc_.emitters.size()) {
            draw_emitter(desc_.emitters[static_cast<std::size_t>(selected_)], static_cast<std::size_t>(selected_));
        }
        ImGui::PopItemWidth();
        ImGui::EndChild();
        draw_save_as(result);

        // One undo step per gesture (a drag, a run of typing).
        if (g_changed) {
            if (!gesture_open_) {
                undo_.push_back(before);
                if (undo_.size() > kUndoDepth) undo_.erase(undo_.begin());
                redo_.clear();
                gesture_open_ = true;
            }
            dirty_ = true;
            edited_at_ = now;
            status_ = writable() ? "Unsaved changes" : builtin_ ? "Changed (built-in: \"Save as\" to keep it)" : "Changed (not saved yet)";
        }
        if (!ImGui::IsAnyItemActive()) gesture_open_ = false;
        // Undo / redo keys while the window has focus and no field takes the keys.
        if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::IsAnyItemActive() && (io.KeySuper || io.KeyCtrl) &&
            ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
            if (io.KeyShift) redo();
            else undo();
        }
        selected_ = std::clamp(selected_, static_cast<int>(kSummary), static_cast<int>(desc_.emitters.size()) - 1);
    }
    ImGui::End();

    // Saved shortly after the last edit (not while a text field is being typed in: names stay as typed).
    if (dirty_ && writable() && now - edited_at_ >= kSaveDelay && !io.WantTextInput) {
        const bool was_new = is_new_;
        if (save(now)) {
            result.saved = true;
            if (was_new) result.saved_as = file_;
        } else {
            edited_at_ = now + 2.0;  // retried later
        }
    }
    return result;
}

void ParticleEditorWindow::draw_toolbar(double now, Result& result) {
    const ui::Theme& t = ui::theme();
    // Template ("material"): replaces the effect with a copy of a built-in one (undoable).
    ImGui::SetNextItemWidth(190.0f);
    const auto templates = effect_templates();
    if (ImGui::BeginCombo("##template", "Start from template...")) {
        for (std::size_t i = 0; i < templates.size(); ++i) {
            if (ImGui::Selectable(templates[i].label)) {
                apply_template(i);
                g_changed = true;
            }
        }
        ImGui::EndCombo();
    }
    tip("Replaces the effect with a copy of a built-in one (solid, liquid, gas, plasma...). Undo brings it back.");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(180.0f);
    edit(input_text("##effect_name", desc_.name, "Effect name"));
    tip("The effect's name (as scripts and the debug views show it)");
    ImGui::SameLine();
    ImGui::BeginDisabled(undo_.empty());
    if (ImGui::Button("Undo")) undo();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(redo_.empty());
    if (ImGui::Button("Redo")) redo();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Restart")) result.restart = true;
    tip("Play the effect again from the start (one-shot effects end; this replays them)");
    ImGui::SameLine();
    if (ImGui::Button("Save as...")) {
        if (save_as_path_.empty()) save_as_path_ = "effects/" + (desc_.name.empty() ? std::string("effect") : desc_.name) + ".json";
        ImGui::OpenPopup("##save_as");
    }
    if (writable() && dirty_) {
        ImGui::SameLine();
        if (ImGui::Button("Save")) {
            const bool was_new = is_new_;
            if (save(now)) {
                result.saved = true;
                if (was_new) result.saved_as = file_;
            }
        }
    }

    // Status: the file, what happened last, and the notices that need an answer.
    ImGui::PushStyleColor(ImGuiCol_Text, t.muted);
    ImGui::TextUnformatted(builtin_ ? reference_.c_str() : file_.c_str());
    ImGui::SameLine();
    ImGui::TextUnformatted(("  " + status_).c_str());
    ImGui::PopStyleColor();
    if (!extends_.empty() && !extends_accepted_ && !builtin_) {
        ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(180, 110, 0, 255));
        if (extends_ == "(unreadable file)") {
            ImGui::TextWrapped("The file does not load (see the error). Saving from the editor replaces it with the effect shown here.");
        } else {
            ImGui::TextWrapped("This file extends \"%s\". Saving from the editor writes the whole effect, without \"extends\": later "
                               "changes to the base will no longer reach it.",
                               extends_.c_str());
        }
        ImGui::PopStyleColor();
        if (ImGui::SmallButton("Write the whole effect")) {
            extends_accepted_ = true;
            edited_at_ = now;
        }
        tip("Until then, changes are only shown here, not saved");
    }
    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
        ImGui::TextWrapped("%s", error_.c_str());
        ImGui::PopStyleColor();
    }
}

void ParticleEditorWindow::draw_save_as(Result& result) {
    if (!ImGui::BeginPopup("##save_as")) return;
    ImGui::TextUnformatted("Save the effect as (game-relative):");
    ImGui::SetNextItemWidth(320.0f);
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    const bool enter = input_text("##path", save_as_path_, "effects/my_effect.json");
    (void)enter;
    std::error_code ec;
    const bool valid = is_writable_effect_path(save_as_path_) && save_as_path_.starts_with("effects/");
    const bool exists = valid && save_as_path_ != file_ && fs::exists(game_folder_ / save_as_path_, ec);
    if (!valid) ImGui::TextDisabled("A .json file under effects/");
    if (exists) ImGui::TextColored(ImVec4(0.7f, 0.43f, 0.0f, 1.0f), "That file exists: saving replaces it.");
    ImGui::BeginDisabled(!valid);
    if (ImGui::Button(exists ? "Replace" : "Save")) {
        const std::string previous_file = file_;
        const bool previous_builtin = builtin_;
        file_ = save_as_path_;
        builtin_ = false;
        extends_.clear();
        if (save(0.0)) {
            reference_ = file_;
            title_ = fs::path(file_).stem().string();
            result.saved = true;
            result.saved_as = file_;
            ImGui::CloseCurrentPopup();
        } else {
            file_ = previous_file;
            builtin_ = previous_builtin;
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void ParticleEditorWindow::draw_emitter_list() {
    const ui::Theme& t = ui::theme();
    ImGui::PushStyleColor(ImGuiCol_Text, t.muted);
    ImGui::TextUnformatted("Emitters");
    ImGui::PopStyleColor();
    for (std::size_t i = 0; i < desc_.emitters.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        const fx::EmitterDesc& e = desc_.emitters[i];
        if (ImGui::Selectable(e.name.empty() ? "(unnamed)" : e.name.c_str(), selected_ == static_cast<int>(i))) {
            selected_ = static_cast<int>(i);
        }
        ImGui::PopID();
    }
    const std::size_t n = desc_.emitters.size();
    const bool has = selected_ >= 0 && static_cast<std::size_t>(selected_) < n;
    const auto sel = static_cast<std::size_t>(std::max(selected_, 0));
    ImGui::BeginDisabled(n >= fx::kMaxEmittersPerEffect);
    if (ImGui::SmallButton("Add")) {
        const std::size_t k = add_emitter(desc_);
        if (k != SIZE_MAX) selected_ = static_cast<int>(k);
        g_changed = true;
    }
    tip("A new emitter (an effect has at most 8)");
    ImGui::SameLine();
    ImGui::BeginDisabled(!has);
    if (ImGui::SmallButton("Copy")) {
        const std::size_t k = duplicate_emitter(desc_, sel);
        if (k != SIZE_MAX) selected_ = static_cast<int>(k);
        g_changed = true;
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!has || n <= 1);
    if (ImGui::SmallButton("Remove")) {
        remove_emitter(desc_, sel);
        selected_ = std::min(selected_, static_cast<int>(desc_.emitters.size()) - 1);
        g_changed = true;
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!has || sel == 0);
    if (ImGui::SmallButton("Up")) {
        move_emitter(desc_, sel, sel - 1);
        --selected_;
        g_changed = true;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!has || sel + 1 >= n);
    if (ImGui::SmallButton("Down")) {
        move_emitter(desc_, sel, sel + 1);
        ++selected_;
        g_changed = true;
    }
    ImGui::EndDisabled();
    tip("The list order is the file's order; what draws on top is each emitter's \"Draw order\" (Render)");
    ImGui::Separator();
    if (ImGui::Selectable(desc_.light.enabled ? "Light (on)" : "Light", selected_ == kLight)) selected_ = kLight;
    if (ImGui::Selectable("Summary", selected_ == kSummary)) selected_ = kSummary;
}

void ParticleEditorWindow::draw_emitter(fx::EmitterDesc& e, std::size_t index) {
    ImGui::PushID(static_cast<int>(index));
    if (input_text("Name", e.name)) g_changed = true;
    if (ImGui::IsItemDeactivatedAfterEdit()) {
        const std::string fixed = unique_emitter_name(desc_, e.name, index);
        if (fixed != e.name) {
            e.name = fixed;
            g_changed = true;
        }
    }
    tip("Unique within the effect (splashes and \"extends\" files name emitters)");
    check("Local space", e.local_space, "Live particles follow the entity when it moves (orbs, auras); off: they stay where they spawned");

    if (ImGui::CollapsingHeader("Shape", ImGuiTreeNodeFlags_DefaultOpen)) {
        fx::ShapeDesc& s = e.shape;
        combo("Type", s.type, kShapeNames, "Where particles start, and their direction");
        using S = fx::EmitterShape;
        if (s.type == S::Sphere || s.type == S::Hemisphere || s.type == S::Cone || s.type == S::Disc) {
            drag("Radius (m)", s.radius, 0.01f, 0.0f, 1000.0f);
        }
        if (s.type == S::Sphere || s.type == S::Hemisphere || s.type == S::Disc) {
            drag("Thickness", s.thickness, 0.01f, 0.0f, 1.0f, "0 = only the surface (edge), 1 = the whole volume");
        }
        if (s.type == S::Cone) drag("Angle (deg)", s.angle_degrees, 0.2f, 0.0f, 89.0f, "Half angle of the cone around +Y");
        if (s.type == S::Box) drag_vec3("Half extents (m)", s.box_half_extents, 0.01f, 0.0f, 1000.0f);
        if (s.type == S::Mesh) {
            edit(input_text("Mesh name", s.mesh_name, "(the entity's mesh)"));
            tip("A glTF mesh of the model to emit from; empty = what the entity's mesh_renderer draws");
            drag("Normal offset (m)", s.normal_offset, 0.001f, -10.0f, 10.0f, "How far above the surface particles start");
        }
        drag_vec3("Offset (m)", s.offset, 0.01f, -1000.0f, 1000.0f, "Local offset of the shape");
    }

    if (ImGui::CollapsingHeader("Emission", ImGuiTreeNodeFlags_DefaultOpen)) {
        fx::SpawnDesc& s = e.spawn;
        drag("Rate (/s)", s.rate, 0.5f, 0.0f, 1.0e6f, "Particles per second while playing (0 = only bursts)");
        check("Loop", s.loop, "Repeat the cycle; off = one shot (the rate stops after the duration)");
        drag("Duration (s)", s.duration, 0.05f, 0.0f, 86400.0f, "Seconds of one cycle (rate and bursts)");
        drag("Start delay (s)", s.start_delay, 0.01f, 0.0f, 3600.0f);
        drag_uint("Max particles", s.max_particles, 1, 262144, 4.0f, "Most particles of this emitter alive at once; more spawns are dropped");
        ImGui::TextUnformatted("Bursts");
        std::size_t remove = s.bursts.size();
        for (std::size_t b = 0; b < s.bursts.size(); ++b) {
            ImGui::PushID(static_cast<int>(b));
            fx::BurstDesc& burst = s.bursts[b];
            const float w = (ImGui::GetContentRegionAvail().x - 70.0f) / 4.0f;
            ImGui::SetNextItemWidth(w);
            edit(ImGui::DragFloat("##time", &burst.time, 0.01f, 0.0f, 3600.0f, "at %.2f s", kClamp));
            ImGui::SameLine();
            ImGui::SetNextItemWidth(w);
            drag_uint("##count", burst.count, 0, 100000, 1.0f, "Particles per burst");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(w);
            drag_uint("##cycles", burst.cycles, 0, 100000, 0.1f, "Repetitions (0 = forever)");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(w);
            edit(ImGui::DragFloat("##interval", &burst.interval, 0.01f, 0.001f, 3600.0f, "every %.2f s", kClamp));
            ImGui::SameLine();
            if (ImGui::SmallButton("x")) remove = b;
            ImGui::PopID();
        }
        if (remove < s.bursts.size()) {
            s.bursts.erase(s.bursts.begin() + static_cast<std::ptrdiff_t>(remove));
            g_changed = true;
        }
        if (ImGui::SmallButton("Add burst")) {
            s.bursts.push_back({});
            g_changed = true;
        }
    }

    if (ImGui::CollapsingHeader("Motion and forces", ImGuiTreeNodeFlags_DefaultOpen)) {
        fx::MotionDesc& m = e.motion;
        drag_range("Lifetime (s)", m.lifetime_min, m.lifetime_max, 0.01f, 0.01f, 600.0f, "Each particle lives a random time in this range");
        drag_range("Speed (m/s)", m.speed_min, m.speed_max, 0.01f, -1000.0f, 1000.0f, "Start speed along the shape's direction");
        drag_vec3("Velocity (m/s)", m.velocity, 0.01f, -1000.0f, 1000.0f, "Extra constant start velocity (emitter space)");
        drag("Inherit velocity", m.inherit_velocity, 0.01f, 0.0f, 1.0f, "Fraction of the emitter's own velocity");
        drag("Gravity (g)", m.gravity, 0.01f, -100.0f, 100.0f, "Multiples of 9.81 m/s^2 downward; negative rises");
        drag_vec3("Acceleration", m.acceleration, 0.01f, -1000.0f, 1000.0f, "World space, m/s^2 (buoyancy, constant forces)");
        drag("Drag (/s)", m.drag, 0.01f, 0.0f, 1000.0f, "Slows particles toward the wind: velocity *= exp(-drag dt)");
        drag("Wind", m.wind, 0.01f, 0.0f, 1.0f, "How much the scene's wind carries the particles");
        drag("Turbulence (m/s^2)", m.turbulence, 0.01f, 0.0f, 1000.0f, "Swirling (curl noise) force");
        drag("Turbulence frequency", m.turbulence_frequency, 0.01f, 0.001f, 100.0f, "Swirls per metre");
        drag("Turbulence speed", m.turbulence_speed, 0.01f, 0.0f, 100.0f, "How fast the swirls change (per second)");
    }

    if (ImGui::CollapsingHeader("Appearance", ImGuiTreeNodeFlags_DefaultOpen)) {
        fx::AppearanceDesc& a = e.appearance;
        drag_range("Size (m)", a.size_min, a.size_max, 0.005f, 0.0f, 1000.0f, "Start diameter");
        drag_range("Rotation (deg)", a.rotation_min, a.rotation_max, 0.5f, -3600.0f, 3600.0f, "Start angle");
        drag_range("Spin (deg/s)", a.spin_min, a.spin_max, 0.5f, -100000.0f, 100000.0f);
        drag("Color variation", a.color_variation, 0.01f, 0.0f, 1.0f, "Random brightness spread per particle");
        drag("Emissive intensity", a.emissive_intensity, 0.05f, 0.0f, 1000.0f, "Unlit: color scale; above 1 glows (bloom)");
        if (e.render.lighting == fx::LightingMode::Lit) {
            drag("Emission", a.emission, 0.01f, 0.0f, 1000.0f, "Lit: self-emission added to the lighting");
        }
        ImGui::Spacing();
        ImGui::TextUnformatted("Color over lifetime");
        edit(gradient_editor("color", a.color));
        ImGui::TextUnformatted("Opacity over lifetime");
        edit(curve_editor("opacity", a.opacity, 0.0f, 1.0f, 0.0f, 1.0f));
        ImGui::TextUnformatted("Size over lifetime (x start size)");
        edit(curve_editor("size", a.size, 0.0f, 1000.0f, 0.0f, 1.5f, "x"));
        ImGui::TextUnformatted("Rotation over lifetime (extra degrees)");
        edit(curve_editor("rotation", a.rotation, -100000.0f, 100000.0f, -180.0f, 180.0f, " deg"));
        ImGui::TextUnformatted("Emissive over lifetime (x intensity)");
        edit(curve_editor("emissive", a.emissive, 0.0f, 1000.0f, 0.0f, 1.5f, "x"));
    }

    if (ImGui::CollapsingHeader("Render")) {
        fx::RenderDesc& r = e.render;
        combo("Mode", r.mode, kModeNames, "Billboard faces the camera; Stretched follows the velocity; Ribbon draws a trail");
        combo("Blend", r.blend, kBlendNames);
        // Texture: a built-in one, or a PNG / KTX2 file of the game (a flipbook atlas).
        const bool custom = r.custom_texture != nullptr;
        const char* current = custom ? "Game file..." : kTextureNames[static_cast<int>(r.texture)];
        if (ImGui::BeginCombo("Texture", current)) {
            for (int i = 0; i < static_cast<int>(std::size(kTextureNames)); ++i) {
                if (ImGui::Selectable(kTextureNames[i], !custom && static_cast<int>(r.texture) == i)) {
                    r.texture = static_cast<fx::BuiltinTexture>(i);
                    r.custom_texture.reset();
                    g_changed = true;
                }
            }
            if (ImGui::Selectable("Game file...", custom)) {
                std::weak_ptr<PickedTextures> weak = picked_;
                Platform::show_open_image_dialog(
                    [weak, index](std::vector<std::string> paths) {
                        if (paths.empty()) return;
                        if (auto p = weak.lock()) {
                            std::lock_guard<std::mutex> lock(p->mutex);
                            p->items.emplace_back(index, paths.front());
                        }
                    },
                    false);
            }
            ImGui::EndCombo();
        }
        if (custom) {
            std::string path = r.custom_texture->path;
            if (input_text("File", path)) {
                auto image = std::make_shared<fx::TextureImage>();
                image->path = path;
                r.custom_texture = std::move(image);
                g_changed = true;
            }
            tip("PNG or KTX2 in the game folder (a flipbook atlas: set its grid below)");
        }
        fx::FlipbookDesc& f = r.flipbook;
        if (ImGui::TreeNode("Flipbook")) {
            const bool grid_c = drag_uint("Columns", f.columns, 1, 64, 0.1f);
            const bool grid_r = drag_uint("Rows", f.rows, 1, 64, 0.1f);
            if (grid_c || grid_r) f.frame_count = std::clamp(f.frame_count, 1u, f.columns * f.rows);
            drag_uint("Frames", f.frame_count, 1, std::max(1u, f.columns * f.rows), 0.2f, "Frames used, row by row");
            drag("Frame rate", f.frame_rate, 0.1f, 0.0f, 1000.0f, "Frames per second; 0 = the flipbook plays once over the lifetime");
            check("Random start", f.random_start, "Each particle starts at a random frame");
            check("Blend frames", f.blend_frames, "Cross-fade between frames");
            ImGui::TreePop();
        }
        if (r.mode == fx::RenderMode::Stretched) drag("Stretch (s)", r.stretch, 0.001f, 0.0f, 10.0f, "Extra length per m/s of velocity");
        drag("Soft fade (m)", r.soft_fade, 0.01f, 0.0f, 100.0f, "Fade where particles meet the scene (0 = off)");
        drag("Camera fade (m)", r.camera_fade, 0.01f, 0.0f, 100.0f, "Fade near the camera");
        combo("Lighting", r.lighting, kLightingNames);
        if (r.lighting == fx::LightingMode::Lit) {
            drag("Wrap", r.lit_wrap, 0.01f, 0.0f, 1.0f, "0 = hard terminator, 1 = fully wrapped (soft volumes)");
            drag("Translucency", r.lit_translucency, 0.01f, 0.0f, 100.0f, "Light scattered forward toward the sun");
        }
        drag("Distortion (%)", r.distortion, 0.01f, 0.0f, 100.0f, "Heat haze strength (screen offset)");
        if (r.blend != fx::BlendMode::Additive) check("Sort", r.sort, "Back to front within the emitter");
        drag_uint("Draw order", r.draw_order, 0, 1000, 0.1f, "Among this effect's emitters: lower draws first (behind)");
    }

    if (e.render.mode == fx::RenderMode::Ribbon && ImGui::CollapsingHeader("Ribbon", ImGuiTreeNodeFlags_DefaultOpen)) {
        fx::RibbonDesc& r = e.ribbon;
        drag("Points per second", r.points_per_second, 0.5f, 1.0f, 1000.0f);
        drag("Width (m)", r.width, 0.005f, 0.0f, 100.0f, "Multiplied by the size curve over the point's age");
        drag("Point lifetime (s)", r.lifetime, 0.01f, 0.01f, 60.0f, "The trail's length in time");
        drag("Min distance (m)", r.min_distance, 0.001f, 0.0f, 10.0f, "No new point while the emitter moved less than this");
    }

    if (ImGui::CollapsingHeader("Collision")) {
        fx::CollisionDesc& c = e.collision;
        combo("Mode", c.mode, kCollisionNames);
        check("Physics shapes", c.shapes, "Also bounce off rigid bodies and characters near the camera");
        drag("Bounce", c.bounce, 0.01f, 0.0f, 1.0f);
        drag("Friction", c.friction, 0.01f, 0.0f, 1.0f);
        check("Die on hit", c.kill, "Rain drops, for example");
        // The splash: particles of another emitter spawned where one hits.
        const std::string none = "None";
        const std::string current =
            c.splash_emitter >= 0 && static_cast<std::size_t>(c.splash_emitter) < desc_.emitters.size()
                ? desc_.emitters[static_cast<std::size_t>(c.splash_emitter)].name
                : none;
        if (ImGui::BeginCombo("Splash emitter", current.c_str())) {
            if (ImGui::Selectable(none.c_str(), c.splash_emitter < 0)) {
                c.splash_emitter = -1;
                g_changed = true;
            }
            for (std::size_t i = 0; i < desc_.emitters.size(); ++i) {
                if (i == index) continue;
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(desc_.emitters[i].name.c_str(), c.splash_emitter == static_cast<int>(i))) {
                    c.splash_emitter = static_cast<std::int32_t>(i);
                    g_changed = true;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        tip("Spawn particles of that emitter where a particle hits (its own rate is usually 0)");
        if (c.splash_emitter >= 0) drag_uint("Splash count", c.splash_count, 0, 64, 0.1f, "Particles per hit");
    }

    if (ImGui::CollapsingHeader("Camera volume (weather)")) {
        fx::CameraVolumeDesc& v = e.camera_volume;
        check("Enabled", v.enabled, "Particles spawn in a box that follows the camera (rain, snow)");
        if (v.enabled) {
            drag_vec3("Half extents (m)", v.half_extents, 0.1f, 0.0f, 1000.0f);
            drag("Height offset (m)", v.height_offset, 0.05f, -1000.0f, 1000.0f, "The box's centre above the camera");
        }
    }
    ImGui::PopID();
}

void ParticleEditorWindow::draw_light() {
    fx::LightDesc& l = desc_.light;
    ImGui::TextWrapped("A light the effect carries (a fire lights its surroundings). Nearest effects get the renderer's light slots first.");
    check("Enabled", l.enabled);
    if (!l.enabled) return;
    color("Color", l.color, "Linear color");
    drag("Intensity (cd)", l.intensity, 0.5f, 0.0f, 1.0e6f);
    drag("Radius (m)", l.radius, 0.05f, 0.0f, 1000.0f, "Range");
    drag("Flicker", l.flicker, 0.01f, 0.0f, 1.0f, "Intensity variation");
    drag("Flicker speed", l.flicker_speed, 0.05f, 0.0f, 100.0f);
    drag_vec3("Offset (m)", l.offset, 0.01f, -1000.0f, 1000.0f, "Emitter local");
}

void ParticleEditorWindow::draw_summary() {
    const ui::Theme& t = ui::theme();
    ImGui::TextWrapped(
        "Particles here are visual and simulated on the GPU: forces are accelerations (gravity, drag, wind, turbulence); "
        "they have no mass or energy. What decides the cost and the look is how many are alive at once.");
    ImGui::Spacing();
    float total = 0.0f;
    if (ImGui::BeginTable("##summary", 4, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Emitter");
        ImGui::TableSetupColumn("Alive (estimate)");
        ImGui::TableSetupColumn("Max particles");
        ImGui::TableSetupColumn("Mean lifetime");
        ImGui::TableHeadersRow();
        for (const fx::EmitterDesc& e : desc_.emitters) {
            const EmitterEstimate est = estimate_emitter(e);
            total += std::min(est.alive, static_cast<float>(est.limit));
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(e.name.c_str());
            ImGui::TableSetColumnIndex(1);
            if (est.capped) ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
            ImGui::Text("~%.0f", est.alive);
            if (est.capped) ImGui::PopStyleColor();
            if (est.capped) tip("More than Max particles: the extra spawns are dropped (raise the limit or lower the rate)");
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%u", est.limit);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%.2f s", est.lifetime);
        }
        ImGui::EndTable();
    }
    ImGui::Text("Total alive at once: ~%.0f particles", total);
    const float duration = fx::effect_total_duration(desc_);
    if (std::isinf(duration)) {
        ImGui::TextUnformatted("Duration: loops (plays until stopped)");
    } else {
        ImGui::Text("Duration: %.2f s (one shot: ends when the last particle dies)", duration);
    }
    if (!warnings_.empty()) {
        ImGui::Spacing();
        ImGui::TextUnformatted("Warnings from the last load or save:");
        for (const std::string& w : warnings_) ImGui::BulletText("%s", w.c_str());
    }
}

}  // namespace engine::editor
