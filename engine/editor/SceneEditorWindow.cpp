#include "editor/SceneEditorWindow.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "core/Application.h"
#include "core/Log.h"
#include "ecs/Components.h"
#include "ecs/TransformSystem.h"
#include "editor/ChatController.h"
#include "editor/EditorUi.h"
#include "rendering/Camera.h"
#include "runtime/GameSession.h"
#include "scene/Scene.h"

namespace engine::editor {
namespace {

constexpr float kSideLeft = 230.0f;
constexpr float kSideRight = 300.0f;
constexpr float kGap = 8.0f;
constexpr float kClickSlop = 4.0f;  // points the mouse may move between press and release for a click

std::string label_of(const Scene& scene, entt::entity e) {
    const entt::registry& r = scene.registry();
    if (const Name* n = r.try_get<Name>(e); n != nullptr && !n->value.empty()) return n->value;
    return scene.id_of(e);
}

// World point -> window point inside the viewport; false behind the camera.
bool project(const glm::mat4& view_proj, ImVec2 pos, ImVec2 size, const glm::vec3& p, ImVec2& out) {
    const glm::vec4 c = view_proj * glm::vec4(p, 1.0f);
    if (c.w <= 1e-5f) return false;
    const glm::vec3 n = glm::vec3(c) / c.w;
    out = ImVec2(pos.x + (n.x * 0.5f + 0.5f) * size.x, pos.y + (0.5f - n.y * 0.5f) * size.y);
    return true;
}

constexpr float kToolbar = 40.0f;  // the gizmo's toolbar above the view

glm::quat rotation_of(const glm::mat4& m) {
    glm::mat3 r(m);
    for (int i = 0; i < 3; ++i) {
        const float len = glm::length(r[i]);
        if (len > 1e-8f) r[i] /= len;
    }
    return glm::normalize(glm::quat_cast(r));
}

ImU32 axis_color(int axis, bool hot) {
    if (hot) return IM_COL32(245, 180, 30, 255);
    static constexpr ImU32 kColors[3] = {IM_COL32(220, 64, 64, 255), IM_COL32(64, 170, 72, 255), IM_COL32(56, 108, 232, 255)};
    return kColors[axis];
}

ImVec2 iv(glm::vec2 p) { return ImVec2(p.x, p.y); }

bool shortcut_mod() {
    const ImGuiIO& io = ImGui::GetIO();
    return io.KeyCtrl || io.KeySuper;
}

}  // namespace

// ---- Enter / leave --------------------------------------------------------------------------------

void SceneEditorWindow::enter() {
    entered_ = true;
    // A game that captured the mouse (relative mode) would leave it hidden and locked here.
    app_.window().set_relative_mouse_mode(false);
    if (GameSession* s = app_.session()) s->set_paused(true);
    if (Renderer* r = app_.renderer()) {
        r->set_editor_camera(true);
        r->set_hud_hidden(true);  // the game's HUD is for playing, not for editing
    }
    chat_sends_seen_ = chat_.context_sends();
    reload_document();
    ENGINE_LOG_INFO("Scene editor: editing {} (the simulation is paused)", doc_scene_.empty() ? "nothing" : doc_scene_);
}

void SceneEditorWindow::leave() {
    entered_ = false;
    editing_ = false;
    pressing_ = false;
    dragging_ = false;
    if (GameSession* s = app_.session()) s->set_paused(false);
    if (Renderer* r = app_.renderer()) {
        r->set_editor_camera(false);
        r->set_hud_hidden(false);
    }
    chat_.set_selection_context({});
    // The note of the edits stays with the chat until the next request (set every frame while open).
    chat_.set_edit_notes(doc_.chat_note());
    toast_.clear();
}

void SceneEditorWindow::reload_document() {
    GameSession* session = app_.session();
    doc_scene_ = session != nullptr ? session->scene_path() : std::string();
    load_error_.clear();
    doc_ = SceneDocument();
    if (doc_scene_.empty()) {
        load_error_ = "The game has no scene file open.";
        return;
    }
    if (!doc_.load(app_.game_folder(), doc_scene_, load_error_)) {
        ENGINE_LOG_WARN("Scene editor: {}", load_error_);
        return;
    }
    if (!selected_.empty() && doc_.scene()->find(selected_) == entt::null) selected_.clear();
}

void SceneEditorWindow::set_error(std::string message) {
    if (message.empty()) return;
    ENGINE_LOG_WARN("Scene editor: {}", message);
    error_ = std::move(message);
    error_until_ = now_ + 6.0;
}

// ---- Edits ---------------------------------------------------------------------------------------

void SceneEditorWindow::select(const std::string& id) {
    if (id != selected_) {
        editing_ = false;
        dragging_ = false;
    }
    selected_ = id;
}

void SceneEditorWindow::apply_transform(const LocalTransform& t, bool commit) {
    if (selected_.empty() || !doc_.loaded()) return;
    // The running scene shows it at once (the file's hot reload follows the commit).
    if (GameSession* s = app_.session()) sync_live(s->scene(), selected_, t);
    if (!commit) {
        if (const entt::entity e = doc_.scene()->find(selected_); e != entt::null)
            doc_.scene()->registry().get<Transform>(e).set_local(t.position, t.rotation, t.scale);
        return;
    }
    std::string error;
    if (!doc_.set_transform(selected_, t, error)) set_error(error);
}

void SceneEditorWindow::delete_selected() {
    if (selected_.empty() || !doc_.loaded()) return;
    const std::string id = selected_;
    const entt::entity e = doc_.scene()->find(id);
    const std::string label = e != entt::null ? label_of(*doc_.scene(), e) : id;
    std::string error;
    if (!doc_.remove(id, error)) {
        set_error(error);
        return;
    }
    if (GameSession* s = app_.session()) {
        Scene& live = s->scene();
        if (const entt::entity le = live.find(id); live.alive(le)) live.destroy(le);
    }
    selected_.clear();
    editing_ = false;
    toast_ = std::format("Deleted \"{}\"", label);
    toast_until_ = now_ + 6.0;
}

void SceneEditorWindow::undo() {
    std::string error;
    if (doc_.can_undo() && !doc_.undo(error)) set_error(error);
    editing_ = false;
    toast_.clear();
    if (!selected_.empty() && doc_.scene()->find(selected_) == entt::null) selected_.clear();
}

void SceneEditorWindow::redo() {
    std::string error;
    if (doc_.can_redo() && !doc_.redo(error)) set_error(error);
    editing_ = false;
    if (!selected_.empty() && doc_.scene()->find(selected_) == entt::null) selected_.clear();
}

bool SceneEditorWindow::drawn_box(const std::string& id, glm::vec3& mn, glm::vec3& mx) const {
    GameSession* session = app_.session();
    if (session == nullptr) return false;
    const Scene& live = session->scene();
    const entt::entity e = live.find(id);
    if (e == entt::null) return false;
    const auto value = static_cast<std::uint32_t>(entt::to_integral(e));
    bool any = false;
    mn = glm::vec3(std::numeric_limits<float>::max());
    mx = glm::vec3(-std::numeric_limits<float>::max());
    for (const Renderer::InstanceBox& b : boxes_) {
        if (b.entity != value) continue;
        mn = glm::min(mn, b.min);
        mx = glm::max(mx, b.max);
        any = true;
    }
    return any;
}

// ---- Frame ---------------------------------------------------------------------------------------

SceneEditorWindow::Result SceneEditorWindow::draw(bool active, ImVec2 pos, ImVec2 size, double now) {
    now_ = now;
    Result result;
    if (!active) {
        if (entered_) leave();
        return result;
    }
    if (!entered_) enter();

    GameSession* session = app_.session();
    Renderer* renderer = app_.renderer();
    if (session != nullptr && session->scene_path() != doc_scene_ && !session->loading()) reload_document();
    if (doc_.loaded() && !editing_ && !dragging_) {
        std::string error;
        if (doc_.poll(error)) {
            if (!selected_.empty() && doc_.scene()->find(selected_) == entt::null) selected_.clear();
        }
        if (!error.empty()) set_error(error);
    }
    if (renderer != nullptr) renderer->instance_boxes(boxes_);

    // Chat context: the selection, and the note of what was changed by hand (until it is sent).
    if (chat_.context_sends() != chat_sends_seen_) {
        chat_sends_seen_ = chat_.context_sends();
        doc_.clear_chat_note();
    }
    chat_.set_edit_notes(doc_.chat_note());
    if (doc_.loaded() && !selected_.empty()) {
        const entt::entity e = doc_.scene()->find(selected_);
        std::string context = std::format("Selected in the scene editor: entity `{}`", selected_);
        if (e != entt::null) {
            const std::string label = label_of(*doc_.scene(), e);
            if (label != selected_) context += std::format(" (\"{}\")", label);
        }
        chat_.set_selection_context(context + " in " + doc_scene_ + ".");
    } else {
        chat_.set_selection_context({});
    }

    const ui::Theme& t = ui::theme();
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("##scene_editor", nullptr, flags);
    ImGui::PopStyleVar();
    ui::push_font(ui::regular(), 14.0f);  // the editor's font (Inter), not ImGui's default
    ImDrawList* dl = ImGui::GetWindowDrawList();

    const ImVec2 end(pos.x + size.x, pos.y + size.y);
    const ImVec2 vmin(pos.x + kSideLeft + kGap, pos.y + kToolbar);
    const ImVec2 vmax(end.x - kSideRight - kGap, end.y - kGap);
    const ImVec2 vsize(std::max(16.0f, vmax.x - vmin.x), std::max(16.0f, vmax.y - vmin.y));
    // The panel around the viewport; the game shows through the viewport itself.
    dl->AddRectFilled(pos, ImVec2(vmin.x, end.y), t.panel, 16.0f, ImDrawFlags_RoundCornersBottomLeft);
    dl->AddRectFilled(ImVec2(vmax.x, pos.y), end, t.panel, 16.0f, ImDrawFlags_RoundCornersBottomRight);
    dl->AddRectFilled(ImVec2(vmin.x, vmax.y), ImVec2(vmax.x, end.y), t.panel);
    dl->AddRectFilled(ImVec2(vmin.x, pos.y), ImVec2(vmax.x, vmin.y), t.panel);
    ui::corner_masks(dl, vmin, vmax, 12.0f, t.panel, true, true);

    if (!doc_.loaded()) {
        ImGui::SetCursorScreenPos(ImVec2(pos.x + 16.0f, pos.y + 8.0f));
        ImGui::PushTextWrapPos(pos.x + kSideLeft - 8.0f);
        ImGui::TextDisabled("%s", load_error_.empty() ? "Loading..." : load_error_.c_str());
        ImGui::PopTextWrapPos();
    } else {
        draw_tree(ImVec2(pos.x + 8.0f, pos.y), ImVec2(kSideLeft - 8.0f, size.y - 8.0f));
        draw_inspector(ImVec2(vmax.x + kGap, pos.y), ImVec2(kSideRight - 2.0f * kGap, size.y - 8.0f), result);
        draw_toolbar(ImVec2(vmin.x, pos.y + 4.0f), vmax.x - vmin.x, result);
        handle_viewport(vmin, vsize);
        draw_selection(vmin, vsize);
    }
    draw_toast(vmin, vsize, now);
    shortcuts(result);
    ui::pop_font();
    ImGui::End();

    result.viewport = true;
    result.viewport_pos = vmin;
    result.viewport_size = vsize;
    return result;
}

// ---- Left: the entities --------------------------------------------------------------------------

void SceneEditorWindow::draw_tree(ImVec2 pos, ImVec2 size) {
    const Scene& scene = *doc_.scene();
    const entt::registry& reg = scene.registry();
    ImGui::SetCursorScreenPos(pos);
    ImGui::BeginChild("##scene_tree", size, 0, ImGuiWindowFlags_NoBackground);
    ui::push_font(ui::semibold(), 13.0f);
    ImGui::TextDisabled("%s", doc_scene_.c_str());
    ui::pop_font();
    ImGui::Spacing();

    // Roots in file order, children under their parents.
    std::vector<std::pair<std::uint64_t, entt::entity>> roots;
    for (auto [e, h, id] : reg.view<const Hierarchy, const EntityId>().each())
        if (h.parent == entt::null) roots.emplace_back(id.order, e);
    std::sort(roots.begin(), roots.end());
    std::string clicked;
    struct Walk {
        const Scene& scene;
        const entt::registry& reg;
        const std::string& selected;
        std::string& clicked;
        void node(entt::entity e) {
            const Hierarchy& h = reg.get<Hierarchy>(e);
            const std::string& id = scene.id_of(e);
            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                                       ImGuiTreeNodeFlags_DefaultOpen;
            if (h.first_child == entt::null) flags |= ImGuiTreeNodeFlags_Leaf;
            if (id == selected) flags |= ImGuiTreeNodeFlags_Selected;
            ImGui::PushID(id.c_str());
            const bool open = ImGui::TreeNodeEx(label_of(scene, e).c_str(), flags);
            if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) clicked = id;
            if (ImGui::IsItemHovered() && label_of(scene, e) != id) ImGui::SetTooltip("id: %s", id.c_str());
            if (open) {
                for (entt::entity c = h.first_child; c != entt::null; c = reg.get<Hierarchy>(c).next_sibling) node(c);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    };
    Walk walk{scene, reg, selected_, clicked};
    for (const auto& [order, e] : roots) walk.node(e);
    ImGui::EndChild();
    if (!clicked.empty()) select(clicked);
}

// ---- Right: the selected entity ------------------------------------------------------------------

void SceneEditorWindow::draw_inspector(ImVec2 pos, ImVec2 size, Result& result) {
    const ui::Theme& t = ui::theme();
    ImGui::SetCursorScreenPos(pos);
    ImGui::BeginChild("##scene_inspector", size, 0, ImGuiWindowFlags_NoBackground);

    // Undo / redo and the save state.
    ImGui::BeginDisabled(!doc_.can_undo());
    if (ImGui::SmallButton("Undo")) undo();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!doc_.can_redo());
    if (ImGui::SmallButton("Redo")) redo();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled("%s", editing_ || dragging_ ? "Editing..." : "Saved");
    if (!error_.empty() && now_ < error_until_) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
        ImGui::TextWrapped("%s", error_.c_str());
        ImGui::PopStyleColor();
    }
    if (!doc_.problems().empty()) {
        ImGui::TextDisabled("%zu problem(s) in the file", doc_.problems().size());
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            for (const std::string& p : doc_.problems()) ImGui::TextUnformatted(p.c_str());
            ImGui::EndTooltip();
        }
    }
    ImGui::Separator();

    Scene& scene = *doc_.scene();
    const entt::entity e = selected_.empty() ? entt::entity(entt::null) : scene.find(selected_);
    if (e == entt::null) {
        ImGui::Spacing();
        ImGui::TextWrapped("Click an object in the view or in the list to edit it.");
        ImGui::Spacing();
        ImGui::TextDisabled("W move, E rotate, R scale");
        ImGui::TextDisabled("Cmd/Ctrl while dragging: whole steps");
        ImGui::TextDisabled("Right drag: orbit   Middle drag: pan");
        ImGui::TextDisabled("Wheel: zoom   F: frame the selection");
        ImGui::EndChild();
        return;
    }
    entt::registry& reg = scene.registry();

    ui::push_font(ui::semibold(), 16.0f);
    ImGui::TextUnformatted(label_of(scene, e).c_str());
    ui::pop_font();
    ImGui::TextDisabled("id: %s", selected_.c_str());
    if (const Tags* tags = reg.try_get<Tags>(e); tags != nullptr && !tags->values.empty()) {
        std::string line;
        for (const std::string& tag : tags->values) line += (line.empty() ? "" : ", ") + tag;
        ImGui::TextDisabled("tags: %s", line.c_str());
    }
    ImGui::Spacing();

    // Transform: dragging or typing shows at once; the file is written when the field is released.
    if (!editing_ || dragging_) {
        edit_ = local_transform_of(scene, e);
        edit_euler_ = euler_degrees_from_quat(edit_.rotation);
    }
    ImGui::TextUnformatted("Transform");
    bool changed = false, released = false, active = false;
    auto field = [&](const char* label, glm::vec3& v, float speed, const char* format) {
        ImGui::TextDisabled("%s", label);
        ImGui::SameLine(70.0f);
        ImGui::SetNextItemWidth(-1.0f);
        changed |= ImGui::DragFloat3((std::string("##") + label).c_str(), &v.x, speed, 0.0f, 0.0f, format);
        active |= ImGui::IsItemActive();
        released |= ImGui::IsItemDeactivatedAfterEdit();
    };
    field("Position", edit_.position, 0.05f, "%.2f");
    field("Rotation", edit_euler_, 0.5f, "%.1f");
    field("Scale", edit_.scale, 0.01f, "%.2f");
    ImGui::TextDisabled("Drag a value, or double-click it to type.");
    if (changed || released) {
        edit_.rotation = quat_from_euler_degrees(edit_euler_);
        apply_transform(edit_, released);
    }
    editing_ = active && !released;
    ImGui::Spacing();
    ImGui::Separator();

    // Components.
    ImGui::TextUnformatted("Components");
    auto has = [&](const char* name, bool present) {
        if (present) ImGui::BulletText("%s", name);
    };
    has("Mesh", reg.all_of<MeshRenderer>(e));
    has("Camera", reg.all_of<Camera>(e));
    has("Light", reg.all_of<Light>(e));
    has("Particles", reg.all_of<Particles>(e));
    has("Rigid body", reg.all_of<RigidBody>(e));
    has("Collider", reg.all_of<Collider>(e));
    has("Character", reg.all_of<CharacterController>(e));
    has("Animator", reg.all_of<Animator>(e));
    has("Terrain", reg.all_of<Terrain>(e));
    has("Ocean", reg.all_of<Ocean>(e));
    has("Vegetation", reg.all_of<Vegetation>(e));
    has("Destructible", reg.all_of<Destructible>(e));
    if (const MeshRenderer* m = reg.try_get<MeshRenderer>(e)) ImGui::TextDisabled("model: %s", m->model.c_str());
    if (const Script* s = reg.try_get<Script>(e)) {
        ImGui::Spacing();
        ImGui::TextUnformatted("Script");
        ImGui::TextDisabled("%s", s->path.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Open")) result.open_code = s->path;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show the script in the Code tab");
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, t.error_text);
    if (ImGui::Button("Delete")) delete_selected();
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Delete it (and its children) from the scene file. Undo brings it back.");
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("Claude sees this selection when you write in the chat.");
    ImGui::PopTextWrapPos();
    ImGui::EndChild();
}

// ---- Middle: the view ----------------------------------------------------------------------------

void SceneEditorWindow::handle_viewport(ImVec2 pos, ImVec2 size) {
    Renderer* renderer = app_.renderer();
    GameSession* session = app_.session();
    if (renderer == nullptr || session == nullptr) return;
    ImGui::SetCursorScreenPos(pos);
    ImGui::InvisibleButton("##scene_view", size,
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                               ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered = ImGui::IsItemHovered();
    const bool held = ImGui::IsItemActive();
    const ImGuiIO& io = ImGui::GetIO();
    OrbitCamera& cam = renderer->orbit_camera();

    if (held) {
        const ImVec2 d = io.MouseDelta;
        const bool pan = ImGui::IsMouseDown(ImGuiMouseButton_Middle) || (ImGui::IsMouseDown(ImGuiMouseButton_Right) && io.KeyShift);
        if (pan) {
            const glm::mat4 v = cam.view();
            const glm::vec3 right(v[0][0], v[1][0], v[2][0]);
            const glm::vec3 up(v[0][1], v[1][1], v[2][1]);
            cam.target += (-d.x * right + d.y * up) * (cam.controls.pan_speed * cam.distance);
        } else if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
            cam.yaw -= d.x * cam.controls.orbit_speed;
            cam.pitch = std::clamp(cam.pitch + d.y * cam.controls.orbit_speed, glm::radians(-89.0f), glm::radians(89.0f));
        }
    }
    if (hovered && io.MouseWheel != 0.0f) {
        cam.distance = std::clamp(cam.distance * std::pow(1.0f - cam.controls.zoom_speed, io.MouseWheel),
                                  cam.near_plane() * 2.0f, 1e5f);
    }

    // The gizmo first: a press on a handle drags it; anywhere else a click (press and release in
    // place) picks.
    const gizmo::View gview = current_view(pos, size);
    gizmo::Frame frame;
    const bool has_gizmo = gizmo_frame(gview, frame);
    const glm::vec2 mouse(io.MousePos.x, io.MousePos.y);
    if (!dragging_) hover_ = has_gizmo && hovered ? gizmo::hit(gview, frame, mode_, mouse) : gizmo::Handle::None;
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        if (hover_ != gizmo::Handle::None && gizmo::begin_drag(gview, frame, mode_, hover_, mouse, drag_)) {
            const Scene& live = session->scene();
            const entt::entity le = live.find(selected_);
            dragging_ = true;
            drag_start_ = local_transform_of(*doc_.scene(), doc_.scene()->find(selected_));
            drag_world_ = live.registry().get<Transform>(le).world();
            const entt::entity parent = live.parent(le);
            drag_parent_ = live.valid(parent) ? live.registry().get<Transform>(parent).world() : glm::mat4(1.0f);
        } else {
            pressing_ = true;
            press_pos_ = io.MousePos;
        }
    }
    if (dragging_) {
        const gizmo::Delta d = gizmo::drag_delta(gview, drag_, mouse, shortcut_mod());
        LocalTransform t = drag_start_;
        switch (mode_) {
            case gizmo::Mode::Translate: {
                const glm::vec3 world = glm::vec3(drag_world_[3]) + d.translation;
                t.position = glm::vec3(glm::inverse(drag_parent_) * glm::vec4(world, 1.0f));
                break;
            }
            case gizmo::Mode::Rotate: {
                const glm::quat world = d.rotation * rotation_of(drag_world_);
                t.rotation = glm::normalize(glm::inverse(rotation_of(drag_parent_)) * world);
                break;
            }
            case gizmo::Mode::Scale:
                t.scale = drag_start_.scale * d.scale;  // the scale gizmo uses the entity's own axes
                break;
        }
        const bool released = !ImGui::IsMouseDown(ImGuiMouseButton_Left);
        apply_transform(t, released);
        if (released) dragging_ = false;
    }
    if (pressing_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        pressing_ = false;
        const ImVec2 m = io.MousePos;
        if (std::abs(m.x - press_pos_.x) <= kClickSlop && std::abs(m.y - press_pos_.y) <= kClickSlop) {
            const gizmo::Ray ray = gizmo::screen_ray(gview, mouse);
            const Scene& live = session->scene();
            std::vector<PickBox> picks;
            picks.reserve(boxes_.size());
            for (const Renderer::InstanceBox& box : boxes_) {
                const auto e = static_cast<entt::entity>(box.entity);
                if (!live.valid(e)) continue;
                const std::string& id = live.id_of(e);
                if (id.empty() || doc_.scene()->find(id) == entt::null) continue;  // not in the file (spawned)
                picks.push_back({id, box.min, box.max});
            }
            const std::string picked = pick(ray.origin, ray.dir, picks);
            ENGINE_LOG_DEBUG("Scene editor: click at ({:.0f}, {:.0f}) in a {:.0f}x{:.0f} view: {} drawn boxes, {} pickable; "
                            "ray from ({:.2f}, {:.2f}, {:.2f}) towards ({:.2f}, {:.2f}, {:.2f}): {}",
                            m.x - pos.x, m.y - pos.y, size.x, size.y, boxes_.size(), picks.size(), ray.origin.x,
                            ray.origin.y, ray.origin.z, ray.dir.x, ray.dir.y, ray.dir.z,
                            picked.empty() ? std::string("nothing") : picked);
            select(picked);
        }
    }
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) pressing_ = false;

    if (hovered && !io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F, false) && !selected_.empty()) {
        glm::vec3 mn, mx;
        if (drawn_box(selected_, mn, mx)) {
            cam.frame_bounds(mn, mx);
        } else if (const entt::entity le = session->scene().find(selected_); le != entt::null) {
            const glm::vec3 p = glm::vec3(session->scene().registry().get<Transform>(le).world()[3]);
            cam.frame_bounds(p - glm::vec3(1.0f), p + glm::vec3(1.0f));
        }
    }
}

gizmo::View SceneEditorWindow::current_view(ImVec2 pos, ImVec2 size) const {
    gizmo::View v;
    if (const Renderer* r = app_.renderer()) {
        const Renderer::ViewInfo info = r->last_view();
        v.view = info.view;
        v.proj = info.proj;
    }
    v.pos = {pos.x, pos.y};
    v.size = {size.x, size.y};
    return v;
}

bool SceneEditorWindow::gizmo_frame(const gizmo::View& view, gizmo::Frame& frame) const {
    GameSession* session = app_.session();
    if (session == nullptr || selected_.empty()) return false;
    const Scene& live = session->scene();
    const entt::entity le = live.find(selected_);
    if (!live.alive(le)) return false;
    const glm::mat4& world = live.registry().get<Transform>(le).world();
    const bool local = local_axes_ || mode_ == gizmo::Mode::Scale;
    frame = gizmo::make_frame(view, glm::vec3(world[3]), local ? rotation_of(world) : glm::quat(1, 0, 0, 0));
    if (dragging_) {
        // Keep the handles where the drag began (the axes do not turn under the mouse).
        frame.axes[0] = drag_.frame.axes[0];
        frame.axes[1] = drag_.frame.axes[1];
        frame.axes[2] = drag_.frame.axes[2];
    }
    return true;
}

void SceneEditorWindow::draw_gizmo(const gizmo::View& view, const gizmo::Frame& f) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    glm::vec2 o;
    if (!gizmo::to_screen(view, f.origin, o)) return;
    const gizmo::Handle active = dragging_ ? drag_.handle : hover_;
    auto hot = [&](int axis) { return active == static_cast<gizmo::Handle>(static_cast<int>(gizmo::Handle::X) + axis); };
    if (mode_ == gizmo::Mode::Rotate) {
        for (int i = 0; i < 3; ++i) {
            if (dragging_ && !hot(i)) continue;
            ImVec2 pts[65];
            int n = 0;
            for (int k = 0; k <= 64; ++k) {
                glm::vec2 p;
                if (!gizmo::to_screen(view, gizmo::ring_point(f, i, 6.2831853f * static_cast<float>(k) / 64.0f), p)) {
                    n = 0;
                    break;
                }
                pts[n++] = iv(p);
            }
            if (n > 1) dl->AddPolyline(pts, n, axis_color(i, hot(i)), ImDrawFlags_None, hot(i) ? 3.5f : 2.5f);
        }
        dl->AddCircleFilled(iv(o), 3.0f, IM_COL32(255, 255, 255, 230));
        return;
    }
    for (int i = 0; i < 3; ++i) {
        if (dragging_ && !hot(i)) continue;
        glm::vec2 e;
        if (!gizmo::to_screen(view, f.origin + f.axes[i] * f.length, e)) continue;
        if (glm::length(e - o) < 6.0f) continue;
        const ImU32 col = axis_color(i, hot(i));
        dl->AddLine(iv(o), iv(e), col, hot(i) ? 3.5f : 2.5f);
        const glm::vec2 dir = glm::normalize(e - o);
        const glm::vec2 side(-dir.y, dir.x);
        if (mode_ == gizmo::Mode::Translate) {
            dl->AddTriangleFilled(iv(e + dir * 12.0f), iv(e + side * 5.5f), iv(e - side * 5.5f), col);
        } else {
            dl->AddRectFilled(ImVec2(e.x - 5.0f, e.y - 5.0f), ImVec2(e.x + 5.0f, e.y + 5.0f), col);
        }
    }
    const bool center_hot = active == gizmo::Handle::Center;
    const ImU32 cc = center_hot ? axis_color(0, true) : IM_COL32(255, 255, 255, 235);
    if (mode_ == gizmo::Mode::Translate) {
        dl->AddCircle(iv(o), 7.0f, cc, 0, 2.0f);
    } else {
        dl->AddRectFilled(ImVec2(o.x - 5.5f, o.y - 5.5f), ImVec2(o.x + 5.5f, o.y + 5.5f), cc);
    }
}

void SceneEditorWindow::draw_toolbar(ImVec2 pos, float width, Result& result) {
    ImGui::SetCursorScreenPos(ImVec2(pos.x + width - 150.0f, pos.y));
    if (ui::pill("Play  Esc", false)) result.back_to_game = true;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Back to the game (Cmd/Ctrl+Shift+E switches between the game and the Scene tab)");
    ImGui::SetCursorScreenPos(pos);
    if (ui::pill("Move  W", mode_ == gizmo::Mode::Translate)) mode_ = gizmo::Mode::Translate;
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Rotate  E", mode_ == gizmo::Mode::Rotate)) mode_ = gizmo::Mode::Rotate;
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::pill("Scale  R", mode_ == gizmo::Mode::Scale)) mode_ = gizmo::Mode::Scale;
    ImGui::SameLine(0.0f, 16.0f);
    if (ui::pill(local_axes_ ? "Local" : "World", false, mode_ != gizmo::Mode::Scale)) local_axes_ = !local_axes_;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gizmo axes: the object's own (Local) or the world's. Scale always uses Local.");
}

void SceneEditorWindow::draw_selection(ImVec2 pos, ImVec2 size) {
    Renderer* renderer = app_.renderer();
    GameSession* session = app_.session();
    if (renderer == nullptr || session == nullptr || selected_.empty()) return;
    const Renderer::ViewInfo view = renderer->last_view();
    const glm::mat4 vp = view.proj * view.view;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(pos, ImVec2(pos.x + size.x, pos.y + size.y), true);
    const ImU32 col = ui::theme().accent;
    glm::vec3 mn, mx;
    if (drawn_box(selected_, mn, mx)) {
        ImVec2 c[8];
        bool ok = true;
        for (int i = 0; i < 8 && ok; ++i) {
            const glm::vec3 p((i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : mn.z);
            ok = project(vp, pos, size, p, c[i]);
        }
        if (ok) {
            static constexpr int kEdges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                                  {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
            for (const auto& edge : kEdges) dl->AddLine(c[edge[0]], c[edge[1]], col, 2.0f);
        }
    } else if (const entt::entity le = session->scene().find(selected_); le != entt::null) {
        // Nothing drawn (a light, a camera, an empty): a marker at its position.
        const glm::vec3 p = glm::vec3(session->scene().registry().get<Transform>(le).world()[3]);
        ImVec2 s;
        if (project(vp, pos, size, p, s)) {
            dl->AddCircle(s, 9.0f, col, 0, 2.0f);
            dl->AddCircleFilled(s, 3.0f, col);
        }
    }
    const gizmo::View gview = current_view(pos, size);
    gizmo::Frame frame;
    if (gizmo_frame(gview, frame)) draw_gizmo(gview, frame);
    dl->PopClipRect();
}

void SceneEditorWindow::draw_toast(ImVec2 pos, ImVec2 size, double now) {
    if (toast_.empty() || now >= toast_until_) return;
    const float w = 300.0f, h = 40.0f;
    const ImVec2 p(pos.x + (size.x - w) * 0.5f, pos.y + size.y - h - 16.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(24, 24, 27, 225), 12.0f);
    ui::push_font(ui::regular(), 14.0f);
    std::string text = toast_;
    if (ImGui::CalcTextSize(text.c_str()).x > w - 100.0f) text = text.substr(0, 26) + "...\"";
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(p.x + 14.0f, p.y + 11.0f), IM_COL32(255, 255, 255, 235),
                text.c_str());
    ui::pop_font();
    ImGui::SetCursorScreenPos(ImVec2(p.x + w - 70.0f, p.y + 8.0f));
    if (ImGui::Button("Undo##toast", ImVec2(58.0f, 24.0f))) undo();
}

void SceneEditorWindow::shortcuts(Result& result) {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput || !doc_.loaded()) return;
    if (shortcut_mod() && ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
        if (io.KeyShift) {
            redo();
        } else {
            undo();
        }
        return;
    }
    if (shortcut_mod() && ImGui::IsKeyPressed(ImGuiKey_Y, false)) {
        redo();
        return;
    }
    if (!selected_.empty() && (ImGui::IsKeyPressed(ImGuiKey_Delete, false) || ImGui::IsKeyPressed(ImGuiKey_Backspace, false))) {
        delete_selected();
        return;
    }
    if (!shortcut_mod() && !dragging_ && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        if (ImGui::IsKeyPressed(ImGuiKey_W, false)) mode_ = gizmo::Mode::Translate;
        if (ImGui::IsKeyPressed(ImGuiKey_E, false)) mode_ = gizmo::Mode::Rotate;
        if (ImGui::IsKeyPressed(ImGuiKey_R, false)) mode_ = gizmo::Mode::Scale;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        if (dragging_) {
            // Cancel the drag: back to where it began.
            dragging_ = false;
            apply_transform(drag_start_, false);
            return;
        }
        if (!selected_.empty()) {
            select({});
        } else {
            result.back_to_game = true;
        }
    }
}

}  // namespace engine::editor
