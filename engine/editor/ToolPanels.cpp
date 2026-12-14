#include "editor/ToolPanels.h"

#include <algorithm>

#include <glm/glm.hpp>

#include "core/Application.h"
#include "ecs/Components.h"
#include "ecs/TransformSystem.h"
#include "editor/EditorUi.h"
#include "rendering/Renderer.h"
#include "runtime/GameSession.h"
#include "scene/Scene.h"

namespace engine::editor {
namespace {

constexpr ImGuiWindowFlags kWindowFlags = ImGuiWindowFlags_NoSavedSettings;

bool begin_tool(const char* title, bool& open, ImVec2 pos, ImVec2 size) {
    ImGui::SetNextWindowPos(pos, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(size, ImGuiCond_FirstUseEver);
    ImGui::PushStyleColor(ImGuiCol_TitleBgActive, ui::theme().panel);
    const bool visible = ImGui::Begin(title, &open, kWindowFlags);
    ImGui::PopStyleColor();
    return visible;
}

const char* entity_label(const Scene& scene, entt::entity e, std::string& buffer) {
    const entt::registry& r = scene.registry();
    buffer.clear();
    if (const Name* n = r.try_get<Name>(e); n != nullptr && !n->value.empty()) {
        buffer = n->value;
    } else {
        buffer = scene.id_of(e);
    }
    if (buffer.empty()) buffer = "(entity)";
    return buffer.c_str();
}

}  // namespace

void ToolPanels::draw(ToolPanelFlags& flags, ImVec2 area_pos, ImVec2 area_size) {
    const float right = area_pos.x + area_size.x;
    if (flags.hierarchy) hierarchy(flags.hierarchy, ImVec2(area_pos.x + 24.0f, area_pos.y + 80.0f), ImVec2(280.0f, 420.0f));
    if (flags.inspector) inspector(flags.inspector, ImVec2(right - 340.0f, area_pos.y + 80.0f), ImVec2(316.0f, 420.0f));
    if (flags.console) console(flags.console, ImVec2(area_pos.x + 24.0f, area_pos.y + area_size.y - 300.0f), ImVec2(area_size.x - 48.0f, 280.0f));
    if (flags.performance) performance(flags.performance, ImVec2(right - 380.0f, area_pos.y + 520.0f), ImVec2(356.0f, 260.0f));
    if (flags.debug) debug_views(flags.debug, ImVec2(area_pos.x + 330.0f, area_pos.y + 80.0f), ImVec2(300.0f, 380.0f));
}

void ToolPanels::hierarchy(bool& open, ImVec2 pos, ImVec2 size) {
    if (begin_tool("Scene hierarchy", open, pos, size)) {
        GameSession* session = app_.session();
        if (session == nullptr) {
            ImGui::TextDisabled("No scene.");
        } else {
            Scene& scene = session->scene();
            entt::registry& reg = scene.registry();
            ImGui::TextDisabled("%s  (%zu entities)", session->scene_path().c_str(), scene.entity_count());
            ImGui::Separator();
            std::string buffer;
            int budget = 3000;
            // Depth-first walk through the intrusive child lists, with an explicit recursion helper.
            struct Walk {
                Scene& scene;
                entt::registry& reg;
                entt::entity& selected;
                std::string& buffer;
                int& budget;
                void node(entt::entity e) {
                    if (budget-- <= 0) return;
                    const Hierarchy& h = reg.get<Hierarchy>(e);
                    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
                    if (h.first_child == entt::null) flags |= ImGuiTreeNodeFlags_Leaf;
                    if (e == selected) flags |= ImGuiTreeNodeFlags_Selected;
                    ImGui::PushID(static_cast<int>(entt::to_integral(e)));
                    const bool open_node = ImGui::TreeNodeEx(entity_label(scene, e, buffer), flags);
                    if (ImGui::IsItemClicked()) selected = e;
                    if (open_node) {
                        for (entt::entity c = h.first_child; c != entt::null; c = reg.get<Hierarchy>(c).next_sibling) node(c);
                        ImGui::TreePop();
                    }
                    ImGui::PopID();
                }
            };
            Walk walk{scene, reg, selected_, buffer, budget};
            for (auto [e, h] : reg.view<Hierarchy>().each()) {
                if (h.parent == entt::null) walk.node(e);
            }
        }
    }
    ImGui::End();
}

void ToolPanels::inspector(bool& open, ImVec2 pos, ImVec2 size) {
    if (begin_tool("Inspector", open, pos, size)) {
        GameSession* session = app_.session();
        if (session == nullptr || !session->scene().alive(selected_)) {
            ImGui::TextDisabled("Select an entity in the scene hierarchy.");
        } else {
            Scene& scene = session->scene();
            entt::registry& reg = scene.registry();
            std::string buffer;
            ui::push_font(ui::semibold(), 16.0f);
            ImGui::TextUnformatted(entity_label(scene, selected_, buffer));
            ui::pop_font();
            ImGui::TextDisabled("id: %s", scene.id_of(selected_).c_str());
            if (const Tags* tags = reg.try_get<Tags>(selected_); tags != nullptr && !tags->values.empty()) {
                std::string line;
                for (const std::string& t : tags->values) line += (line.empty() ? "" : ", ") + t;
                ImGui::TextDisabled("tags: %s", line.c_str());
            }
            ImGui::Separator();
            if (Transform* tr = reg.try_get<Transform>(selected_)) {
                ImGui::TextUnformatted("Transform (local)");
                glm::vec3 p = tr->position();
                glm::vec3 r = euler_degrees_from_quat(tr->rotation());
                glm::vec3 s = tr->scale();
                ImGui::SetNextItemWidth(-1.0f);
                const bool pc = ImGui::DragFloat3("##pos", &p.x, 0.05f, 0.0f, 0.0f, "%.2f");
                ImGui::SetNextItemWidth(-1.0f);
                const bool rc = ImGui::DragFloat3("##rot", &r.x, 0.5f, 0.0f, 0.0f, "%.1f deg");
                ImGui::SetNextItemWidth(-1.0f);
                const bool sc = ImGui::DragFloat3("##scl", &s.x, 0.01f, 0.0f, 0.0f, "%.2f");
                ImGui::TextDisabled("position, rotation, scale");
                if (pc) tr->set_position(p);
                if (rc) tr->set_rotation(quat_from_euler_degrees(r));
                if (sc) tr->set_scale(s);
            }
            ImGui::Separator();
            ImGui::TextUnformatted("Components");
            auto has = [&](const char* name, bool present) {
                if (present) ImGui::BulletText("%s", name);
            };
            has("MeshRenderer", reg.all_of<MeshRenderer>(selected_));
            has("Camera", reg.all_of<Camera>(selected_));
            has("Light", reg.all_of<Light>(selected_));
            has("Script", reg.all_of<Script>(selected_));
            has("Particles", reg.all_of<Particles>(selected_));
            has("RigidBody", reg.all_of<RigidBody>(selected_));
            has("Collider", reg.all_of<Collider>(selected_));
            has("CharacterController", reg.all_of<CharacterController>(selected_));
            has("Animator", reg.all_of<Animator>(selected_));
            has("Terrain", reg.all_of<Terrain>(selected_));
            has("Ocean", reg.all_of<Ocean>(selected_));
            has("Vegetation", reg.all_of<Vegetation>(selected_));
            has("Destructible", reg.all_of<Destructible>(selected_));
            if (const Light* l = reg.try_get<Light>(selected_)) {
                ImGui::Separator();
                Light edit = *l;
                if (ImGui::SliderFloat("Intensity", &edit.intensity, 0.0f, 50.0f)) reg.get<Light>(selected_).intensity = edit.intensity;
                if (ImGui::ColorEdit3("Color", &edit.color.x, ImGuiColorEditFlags_NoInputs)) reg.get<Light>(selected_).color = edit.color;
            }
            if (Particles* p = reg.try_get<Particles>(selected_)) {
                // The instance's settings (the scene's "particles" component); the effect itself is
                // edited in the particle editor.
                ImGui::Separator();
                ImGui::TextUnformatted("Particles");
                ImGui::TextDisabled("%s", p->effect.c_str());
                if (ImGui::SmallButton("Edit effect...")) effect_request_ = p->effect;
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Open the effect file in the Particles tab (changes reach every entity that uses it)");
                ImGui::SameLine();
                if (ImGui::SmallButton("Restart")) {
                    p->playing = true;
                    ++p->play_generation;
                    p->age = 0.0f;
                    p->idle_time = 0.0f;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton(p->playing ? "Stop" : "Play")) {
                    if (p->playing) {
                        p->idle_time = 0.0f;
                        p->playing = false;
                    } else {
                        p->playing = true;
                        ++p->play_generation;
                        p->age = 0.0f;
                    }
                }
                constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
                ImGui::DragFloat("Rate x", &p->rate_scale, 0.01f, 0.0f, 1000.0f, "%.2f", clamp);
                ImGui::ColorEdit4("Tint", &p->tint.x, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_Float);
                ImGui::DragFloat("Intensity", &p->intensity, 0.01f, 0.0f, 1000.0f, "%.2f", clamp);
                ImGui::DragFloat("Scale", &p->scale, 0.01f, 0.001f, 1000.0f, "%.2f", clamp);
                static const char* kLoop[] = {"Effect's own", "On", "Off"};
                int loop = static_cast<int>(p->loop);
                if (ImGui::Combo("Loop", &loop, kLoop, IM_ARRAYSIZE(kLoop))) p->loop = static_cast<Particles::LoopOverride>(loop);
                ImGui::DragFloat3("Offset", &p->offset.x, 0.01f, -1000.0f, 1000.0f, "%.2f", clamp);
            }
            ImGui::Separator();
            ImGui::TextWrapped("Changes here affect the running simulation only. Ask Claude to make them permanent.");
        }
    }
    ImGui::End();
}

void ToolPanels::console(bool& open, ImVec2 pos, ImVec2 size) {
    if (begin_tool("Console", open, pos, size)) {
        if (ImGui::Button("Clear")) controller_.clear_console();
        ImGui::Separator();
        ImGui::BeginChild("##console_lines", ImVec2(0, 0), 0, ImGuiWindowFlags_HorizontalScrollbar);
        for (const LogLine& l : controller_.console()) {
            ImU32 col = ui::theme().text;
            if (l.level == log::Level::Warn) col = IM_COL32(180, 110, 0, 255);
            if (l.level >= log::Level::Error) col = ui::theme().error_text;
            if (l.level < log::Level::Info) col = ui::theme().muted;
            ImGui::PushStyleColor(ImGuiCol_Text, col);
            ImGui::TextUnformatted(l.text.c_str());
            ImGui::PopStyleColor();
        }
        if (controller_.console_revision() != console_seen_) {
            ImGui::SetScrollHereY(1.0f);
            console_seen_ = controller_.console_revision();
        }
        ImGui::EndChild();
    }
    ImGui::End();
}

void ToolPanels::performance(bool& open, ImVec2 pos, ImVec2 size) {
    if (begin_tool("Performance", open, pos, size)) {
        Renderer* r = app_.renderer();
        if (r == nullptr) {
            ImGui::TextDisabled("No renderer.");
        } else {
            const FrameHistory& h = r->frame_history();
            const OverlayInfo& i = r->overlay_info();
            const float cpu = h.cpu_average();
            ImGui::Text("%s | %s", i.backend, i.device);
            ImGui::Text("%.1f fps   frame %.2f ms (worst %.2f)", cpu > 0.0f ? 1000.0f / cpu : 0.0f, cpu, h.cpu_worst());
            if (h.gpu_average() >= 0.0f) ImGui::Text("GPU %.2f ms (worst %.2f)", h.gpu_average(), h.gpu_worst());
            ImGui::Text("simulation view %u x %u px (render %u x %u)", i.width, i.height, i.render_width, i.render_height);
            ImGui::Text("%u triangles, %u draws, GPU memory %.0f MB", i.triangles, i.draws, i.gpu_memory_mb);
            ImGui::PlotLines("##cpu", h.cpu_samples(), static_cast<int>(FrameHistory::kSize), static_cast<int>(h.offset()), "frame ms", 0.0f,
                             33.3f, ImVec2(-1.0f, 70.0f));
        }
    }
    ImGui::End();
}

void ToolPanels::debug_views(bool& open, ImVec2 pos, ImVec2 size) {
    if (begin_tool("Debug views", open, pos, size)) {
        Renderer* r = app_.renderer();
        GameSession* s = app_.session();
        if (s != nullptr) {
            bool physics = s->physics_debug_view();
            if (ImGui::Checkbox("Physics shapes (U)", &physics)) s->set_physics_debug_view(physics);
        }
        if (r != nullptr) {
            RenderSettings& rs = r->settings();
            static const char* kViews[] = {"Lit",           "Base color",   "Normals",        "Roughness / metal", "Material AO",
                                           "Shadow",        "SSAO",         "Combined AO",    "Motion vectors",    "Reflections (SSR)",
                                           "Level of detail", "Contact shadows", "Probe irradiance", "Probe visibility", "Specular environment",
                                           "Probe coverage", "Lightmap only", "Lightmap UV", "Lightmap density"};
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::Combo("##view", &rs.debug_view, kViews, IM_ARRAYSIZE(kViews));
            ImGui::Checkbox("Shadow cascades", &rs.show_cascades);
            ImGui::Checkbox("Bloom", &rs.bloom);
            ImGui::Checkbox("Ambient occlusion", &rs.ssao);
            ImGui::Checkbox("Shadows", &rs.shadows);
            ImGui::Checkbox("Frustum culling", &rs.frustum_culling);
            ImGui::SliderFloat("Exposure (EV)", &rs.exposure_ev, -4.0f, 4.0f);
            ImGui::Separator();
            static bool overlay = false;
            if (ImGui::Checkbox("Engine stats overlay (F1)", &overlay)) r->set_debug_overlay_visible(overlay);
        }
    }
    ImGui::End();
}

}  // namespace engine::editor
