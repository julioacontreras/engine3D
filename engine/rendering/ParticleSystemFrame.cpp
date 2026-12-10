// GPU particle system, per frame: instance tracking, spawn accounting, budgets, draw order,
// lights and gizmos (update), the GPU records and parameters (prepare), and the simulation
// and draw passes (record_*). README "Particles". No allocation: fixed tables and vectors
// reserved in init().

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/ParticleSystem.h"

namespace engine {
namespace {

constexpr std::uint32_t kCounterSlotAlive = 16;
constexpr std::uint32_t kCounterSlotDraw = kCounterSlotAlive + ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kCounterArgs = kCounterSlotDraw + ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kListSort = ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kListRibbon = 2 * ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kListCount = kListRibbon + 4 * ParticleSystem::kMaxRibbons;
constexpr std::uint32_t kEmitterActive = 1, kEmitterRibbon = 2;
constexpr std::uint32_t kMaxRibbonPointsPerFrame = 16;
constexpr float kSortRange = 200.0f;  // m: depth range of the sort keys
constexpr std::uint32_t kListColliders = kListCount + 64;  // uint offset of the collider shapes in the list ring
constexpr std::uint32_t kProfileWindow = 12;  // frames one instance is measured (the first ones are discarded)

// b2 of particleEmitMesh (particle_sim.slang MeshEmitParams).
struct MeshEmitParams {
    glm::mat4 world;
    glm::uvec4 info;  // x slot, y first triangle, z triangle count, w flags (1 skinned)
    glm::uvec4 skin;  // x posed vertex offset
};

std::uint32_t groups_for(std::uint32_t n, std::uint32_t group) { return (n + group - 1) / group; }

float max_axis_scale(const glm::mat4& m) { return fx::largest_axis_scale(m); }

// Smooth pseudo-random flicker in [-1, 1].
float flicker_noise(float t, float seed) {
    return 0.5f * std::sin(t + seed * 1.7f) + 0.3f * std::sin(t * 2.31f + seed * 3.1f) +
           0.2f * std::sin(t * 5.13f + seed * 0.7f);
}

}  // namespace

// ---- Instances ---------------------------------------------------------------------------------

bool ParticleSystem::bind_instance(InstanceState& st, std::uint32_t entry) {
    const EffectEntry& e = effects_[entry];
    st.entry = entry;
    st.effect = e.id;
    st.effects_generation = effects_generation_;
    st.emitter_count = 0;
    std::uint32_t next = 0;
    for (std::uint32_t k = 0; k < e.emitter_count; ++k) {
        while (next < kMaxEmitterSlots && slots_[next].used) ++next;
        if (next == kMaxEmitterSlots) {
            release_instance(st);
            return false;
        }
        SlotState& s = slots_[next];
        s = SlotState{};
        s.used = true;
        s.instance = static_cast<std::uint16_t>(&st - instances_.data());
        s.emitter = static_cast<std::uint8_t>(k);
        s.ribbon_reset = true;
        st.slots[k] = static_cast<std::uint16_t>(next);
        st.ribbons[k] = -1;
        st.spawn[k] = fx::SpawnState{};
        st.ribbon_head[k] = 0;
        st.ribbon_fraction[k] = 0.0f;
        if (desc_mode_[e.desc_slots[k]] == static_cast<std::uint8_t>(fx::RenderMode::Ribbon)) {
            for (std::uint32_t r = 0; r < kMaxRibbons; ++r) {
                if (!ribbon_used_[r]) {
                    ribbon_used_[r] = true;
                    st.ribbons[k] = static_cast<std::int16_t>(r);
                    break;
                }
            }
        }
        st.emitter_count = k + 1;
        slot_high_ = std::max(slot_high_, next + 1);
    }
    return true;
}

void ParticleSystem::release_instance(InstanceState& st) {
    for (std::uint32_t k = 0; k < st.emitter_count; ++k) {
        slots_[st.slots[k]].used = false;
        if (st.ribbons[k] >= 0) ribbon_used_[static_cast<std::size_t>(st.ribbons[k])] = false;
    }
    st = InstanceState{};
}

std::uint32_t ParticleSystem::acquire_instance(const RenderEffectInstance& in) {
    std::uint32_t free = kNone;
    for (std::uint32_t i = 0; i < kMaxInstances; ++i) {
        InstanceState& st = instances_[i];
        if (st.id == in.id) {
            if (st.effect == in.effect && st.effects_generation == effects_generation_) return i;
            // Effect changed (or re-registered): rebind (a description with another emitter
            // count, or another effect, starts over).
            const std::uint32_t entry = find_entry(in.effect);
            if (entry == kNone) return kNone;
            if (st.effect == in.effect && effects_[entry].emitter_count == st.emitter_count) {
                st.entry = entry;
                st.effects_generation = effects_generation_;
                return i;
            }
            const std::uint64_t id = st.id;
            release_instance(st);
            st.id = id;
            if (!bind_instance(st, entry)) return kNone;
            return i;
        }
        if (st.id == 0 && free == kNone) free = i;
    }
    if (free == kNone) {
        if (!warned_full_) {
            warned_full_ = true;
            ENGINE_LOG_WARN("Particles: more than {} effect instances; new ones are not drawn", kMaxInstances);
        }
        return kNone;
    }
    const std::uint32_t entry = find_entry(in.effect);
    if (entry == kNone) {
        if (!warned_missing_) {
            warned_missing_ = true;
            ENGINE_LOG_WARN("Particles: an instance references effect {} which the scene did not register; it is "
                            "not drawn (list it in SceneRenderAssets::effects)",
                            in.effect);
        }
        return kNone;
    }
    InstanceState& st = instances_[free];
    st = InstanceState{};
    st.id = in.id;
    if (!bind_instance(st, entry)) {
        if (!warned_full_) {
            warned_full_ = true;
            ENGINE_LOG_WARN("Particles: out of emitter slots ({}); new effects are not drawn", kMaxEmitterSlots);
        }
        return kNone;
    }
    st.fresh = true;
    return free;
}

void ParticleSystem::step_instance(std::uint32_t index, const RenderEffectInstance* in, float dt) {
    InstanceState& st = instances_[index];
    const EffectEntry& entry = effects_[st.entry];
    const fx::EffectDesc& desc = *entry.desc;
    const glm::vec3 old_origin = glm::vec3(st.world[3]);
    if (in != nullptr) {
        const glm::vec3 origin = glm::vec3(in->world[3]);
        st.previous_origin = st.fresh ? origin : old_origin;
        st.velocity = st.fresh || dt <= 0.0f ? glm::vec3(0.0f) : (origin - old_origin) / dt;
        const bool restart = in->play_generation != st.play_generation || (in->playing && !st.playing);
        if (restart && !st.fresh) {
            for (std::uint32_t k = 0; k < st.emitter_count; ++k) {
                st.spawn[k].time = 0.0f;
                st.spawn[k].fraction = 0.0f;
            }
        }
        st.play_generation = in->play_generation;
        st.playing = in->playing;
        st.follow = st.fresh ? fx::LocalFollow{} : fx::local_space_follow(st.world, in->world);
        st.world = in->world;
        st.tint = in->tint;
        st.intensity = in->intensity;
        st.rate_scale = in->rate_scale;
        st.drain_left = entry.drain_seconds + 0.25f;
        if (st.fresh) {
            for (std::uint32_t k = 0; k < st.emitter_count; ++k) st.ribbon_last[k] = origin + glm::vec3(1e6f);
        }
    } else {
        st.previous_origin = old_origin;
        st.follow = fx::LocalFollow{};
        st.velocity = glm::vec3(0.0f);
        st.playing = false;
    }
    const bool spawning = st.playing && enabled;
    const glm::vec3 origin = glm::vec3(st.world[3]);
    for (std::uint32_t k = 0; k < st.emitter_count; ++k) {
        SlotState& s = slots_[st.slots[k]];
        const fx::EmitterDesc& em = desc.emitters[k];
        s.spawn = 0;
        s.added = 0;
        if (em.render.mode == fx::RenderMode::Ribbon) {
            if (st.ribbons[k] < 0) continue;
            // Trail points at a rate while the emitter moves; at most one ring's worth alive.
            const float max_rate = static_cast<float>(kRibbonPoints - 2) / std::max(em.ribbon.lifetime, 0.01f);
            st.ribbon_fraction[k] += std::min(em.ribbon.points_per_second, max_rate) * dt;
            auto n = static_cast<std::uint32_t>(std::floor(st.ribbon_fraction[k]));
            st.ribbon_fraction[k] -= static_cast<float>(n);
            if (!spawning || glm::length(origin - st.ribbon_last[k]) < em.ribbon.min_distance) n = 0;
            n = std::min(n, kMaxRibbonPointsPerFrame);
            if (n > 0) st.ribbon_last[k] = origin;
            st.ribbon_head[k] += n;
            s.added = n;
            continue;
        }
        s.spawn_base = static_cast<std::uint32_t>(st.spawn[k].spawned);
        const std::uint32_t extra = in != nullptr && enabled ? in->emit : 0u;
        s.spawn = fx::advance_spawn(em.spawn, st.spawn[k], dt, st.rate_scale, spawning, extra);
    }
    st.fresh = false;
}

// ---- Frame (CPU) --------------------------------------------------------------------------------

void ParticleSystem::update(std::span<const RenderEffectInstance> instances,
                            std::span<const RenderEffectInstance> extra, const glm::vec3& wind, float dt,
                            const ViewInfo& view, std::uint64_t frame, std::span<const RenderMeshInstance> meshes) {
    ENGINE_PROFILE_SCOPE("Particles update");
    mesh_request_count_ = 0;
    frame_ = frame;
    dt_ = std::clamp(dt, 0.0f, 0.1f);  // a long hitch must not teleport particles
    time_ = std::fmod(time_ + dt_, 3600.0f);
    wind_ = wind;
    view_ = view;
    for (InstanceState& st : instances_) st.seen = false;
    auto visit = [&](std::span<const RenderEffectInstance> list) {
        for (const RenderEffectInstance& in : list) {
            if (in.id == 0 || effects_.empty()) continue;
            const std::uint32_t i = acquire_instance(in);
            if (i == kNone || instances_[i].seen) continue;  // duplicate ids: first wins
            instances_[i].seen = true;
            instances_[i].emit_entity = in.emit_mesh < meshes.size() ? meshes[in.emit_mesh].entity : 0u;
            step_instance(i, &in, dt_);
        }
    };
    visit(instances);
    visit(extra);
    std::uint32_t live = 0;
    for (std::uint32_t i = 0; i < kMaxInstances; ++i) {
        InstanceState& st = instances_[i];
        if (st.id == 0) continue;
        if (!st.seen) {
            // Gone from the world: no new particles; freed once the last ones have died.
            st.drain_left -= dt_;
            if (st.drain_left <= 0.0f) {
                release_instance(st);
                continue;
            }
            step_instance(i, nullptr, dt_);
        }
        ++live;
    }

    for (InstanceState& st : instances_) st.mesh_request = ~0u;
    // Budgets: draw ranges of the pool for every emitter instance this frame.
    budget_request_.clear();
    budget_slots_.clear();
    for (std::uint32_t s = 0; s < slot_high_; ++s) {
        SlotState& slot = slots_[s];
        slot.offset = slot.budget = 0;
        if (!slot.used) continue;
        const InstanceState& st = instances_[slot.instance];
        const std::uint16_t d = effects_[st.entry].desc_slots[slot.emitter];
        budget_slots_.push_back(s);
        budget_request_.push_back(desc_budget_[d]);
    }
    budget_offset_.resize(budget_request_.size());
    budget_granted_.resize(budget_request_.size());
    fx::allocate_budgets(budget_request_.data(), budget_request_.size(), pool_, budget_offset_.data(),
                         budget_granted_.data());
    spawn_list_.clear();
    sort_list_.clear();
    ribbon_list_.clear();
    max_spawn_ = 0;
    splash_active_ = false;
    for (std::size_t i = 0; i < budget_slots_.size(); ++i) {
        SlotState& slot = slots_[budget_slots_[i]];
        slot.offset = budget_offset_[i];
        slot.budget = budget_granted_[i];
        slot.spawn = std::min(slot.spawn, slot.budget);
        const InstanceState& st = instances_[slot.instance];
        const EffectEntry& e = effects_[st.entry];
        const std::uint16_t d = e.desc_slots[slot.emitter];
        const fx::EmitterDesc& em = e.desc->emitters[slot.emitter];
        if (slot.spawn > 0 && em.shape.type == fx::EmitterShape::Mesh) {
            // Mesh emitters spawn in their own dispatch once the Renderer gave the mesh.
            InstanceState& ist = instances_[slot.instance];
            if (ist.emit_entity == 0) {
                slot.spawn = 0;
            } else if (ist.mesh_request == ~0u || ist.mesh_request >= mesh_request_count_ ||
                       mesh_requests_[ist.mesh_request].entity != ist.emit_entity) {
                if (mesh_request_count_ < mesh_requests_.size()) {
                    ist.mesh_request = mesh_request_count_;
                    mesh_requests_[mesh_request_count_] = {ist.emit_entity, em.shape.mesh_name};
                    mesh_resolved_[mesh_request_count_] = false;
                    ++mesh_request_count_;
                } else {
                    slot.spawn = 0;
                }
            }
        } else if (slot.spawn > 0) {
            spawn_list_.push_back(budget_slots_[i]);
            max_spawn_ = std::max(max_spawn_, slot.spawn);
        }
        if (desc_sorted_[d] && slot.budget > 1) sort_list_.push_back(budget_slots_[i]);
        if (em.collision.splash_emitter >= 0 && em.collision.splash_count > 0) splash_active_ = true;
        if (desc_mode_[d] == static_cast<std::uint8_t>(fx::RenderMode::Ribbon) && st.ribbons[slot.emitter] >= 0) {
            const auto r = static_cast<std::uint32_t>(st.ribbons[slot.emitter]);
            ribbon_list_.push_back(glm::uvec4(budget_slots_[i], r, st.ribbon_head[slot.emitter],
                                              slot.added | (slot.ribbon_reset ? 0x80000000u : 0u)));
            slot.ribbon_reset = false;
        }
    }
    build_draw_order(view);

    // Lights of the effects (nearest first; the renderer takes what fits).
    lights_.clear();
    for (const InstanceState& st : instances_) {
        if (st.id == 0 || !st.seen || !enabled) continue;
        const fx::LightDesc& l = effects_[st.entry].desc->light;
        if (!l.enabled || st.intensity <= 0.0f) continue;
        EffectLight out;
        out.position = glm::vec3(st.world * glm::vec4(l.offset, 1.0f));
        const float f = 1.0f - std::clamp(l.flicker, 0.0f, 1.0f) *
                                   (0.5f + 0.5f * flicker_noise(time_ * l.flicker_speed, static_cast<float>(st.id % 97)));
        out.color = l.color * (l.intensity * st.intensity * f);
        out.range = l.radius * max_axis_scale(st.world);
        out.distance = glm::length(out.position - view.position);
        lights_.push_back(out);
    }
    std::sort(lights_.begin(), lights_.end(), [](const EffectLight& a, const EffectLight& b) { return a.distance < b.distance; });

    debug_lines_.clear();
    if (debug_view) {
        for (const InstanceState& st : instances_) {
            if (st.id != 0) add_debug_gizmos(st);
        }
    }
    stats_.instances = live;
    std::uint32_t used = 0;
    for (std::uint32_t s = 0; s < slot_high_; ++s) used += slots_[s].used ? 1u : 0u;
    stats_.emitters = used;
    stats_.ribbons = static_cast<std::uint32_t>(ribbon_list_.size());
}

void ParticleSystem::build_draw_order(const ViewInfo& view) {
    draws_.clear();
    if (!enabled) return;
    for (std::uint32_t s = 0; s < slot_high_; ++s) {
        const SlotState& slot = slots_[s];
        if (!slot.used) continue;
        const InstanceState& st = instances_[slot.instance];
        const EffectEntry& e = effects_[st.entry];
        const std::uint16_t d = e.desc_slots[slot.emitter];
        DrawItem item;
        item.slot = static_cast<std::uint16_t>(s);
        item.ribbon = desc_mode_[d] == static_cast<std::uint8_t>(fx::RenderMode::Ribbon);
        item.distortion = desc_distortion_[d];
        if (item.ribbon) {
            if (st.ribbons[slot.emitter] < 0) continue;
            for (std::size_t r = 0; r < ribbon_list_.size(); ++r) {
                if (ribbon_list_[r].x == s) item.ribbon_list = static_cast<std::uint16_t>(r);
            }
        } else if (slot.budget == 0) {
            continue;
        }
        const fx::EmitterDesc& em = e.desc->emitters[slot.emitter];
        // Far to near by the instance origin (weather volumes surround the camera: last);
        // within an effect by draw_order.
        const float dist = em.camera_volume.enabled ? 0.0f : glm::length(glm::vec3(st.world[3]) - view.position);
        item.key = dist * 64.0f - static_cast<float>(std::min(desc_order_[d], 63u));
        draws_.push_back(item);
    }
    std::sort(draws_.begin(), draws_.end(), [](const DrawItem& a, const DrawItem& b) {
        if (a.distortion != b.distortion) return a.distortion;  // the heat haze refracts the scene first
        if (a.key != b.key) return a.key > b.key;
        return a.slot < b.slot;
    });
}

void ParticleSystem::add_debug_gizmos(const InstanceState& st) {
    const fx::EffectDesc& desc = *effects_[st.entry].desc;
    auto line = [&](const glm::vec3& a, const glm::vec3& b, std::uint32_t color) {
        if (debug_lines_.size() < kMaxDebugLines) debug_lines_.push_back({a, b, color});
    };
    auto to_world = [&](const glm::vec3& p) { return glm::vec3(st.world * glm::vec4(p, 1.0f)); };
    auto circle = [&](const glm::vec3& c, const glm::vec3& u, const glm::vec3& v, std::uint32_t color, bool world) {
        constexpr int kSegments = 24;
        for (int i = 0; i < kSegments; ++i) {
            const float a0 = 6.2831853f * static_cast<float>(i) / kSegments;
            const float a1 = 6.2831853f * static_cast<float>(i + 1) / kSegments;
            const glm::vec3 p0 = c + u * std::cos(a0) + v * std::sin(a0);
            const glm::vec3 p1 = c + u * std::cos(a1) + v * std::sin(a1);
            line(world ? p0 : to_world(p0), world ? p1 : to_world(p1), color);
        }
    };
    auto box = [&](const glm::vec3& c, const glm::vec3& h, std::uint32_t color, bool world) {
        for (int i = 0; i < 12; ++i) {
            const int axis = i / 4;
            const int a = (axis + 1) % 3, b = (axis + 2) % 3;
            glm::vec3 p0 = c, p1 = c;
            const float sa = (i & 1) ? 1.0f : -1.0f, sb = (i & 2) ? 1.0f : -1.0f;
            p0[a] += sa * h[a];
            p0[b] += sb * h[b];
            p1[a] = p0[a];
            p1[b] = p0[b];
            p0[axis] -= h[axis];
            p1[axis] += h[axis];
            line(world ? p0 : to_world(p0), world ? p1 : to_world(p1), color);
        }
    };
    static constexpr std::array<std::uint32_t, 4> kColors = {debug_color(255, 200, 40), debug_color(80, 220, 255),
                                                             debug_color(255, 90, 200), debug_color(140, 255, 120)};
    for (std::uint32_t k = 0; k < st.emitter_count; ++k) {
        const fx::EmitterDesc& em = desc.emitters[k];
        const std::uint32_t color = kColors[k % kColors.size()];
        if (em.camera_volume.enabled) {
            box(view_.position + glm::vec3(0.0f, em.camera_volume.height_offset, 0.0f), em.camera_volume.half_extents,
                color, true);
            continue;
        }
        const glm::vec3 o = em.shape.offset;
        const float r = em.shape.radius;
        switch (em.shape.type) {
            case fx::EmitterShape::Point:
            case fx::EmitterShape::Mesh:  // emits over a model's surface; the bounds are not known here
                line(to_world(o - glm::vec3(0.1f, 0, 0)), to_world(o + glm::vec3(0.1f, 0, 0)), color);
                line(to_world(o - glm::vec3(0, 0.1f, 0)), to_world(o + glm::vec3(0, 0.1f, 0)), color);
                line(to_world(o - glm::vec3(0, 0, 0.1f)), to_world(o + glm::vec3(0, 0, 0.1f)), color);
                break;
            case fx::EmitterShape::Sphere:
            case fx::EmitterShape::Hemisphere:
                circle(o, {r, 0, 0}, {0, 0, r}, color, false);
                circle(o, {r, 0, 0}, {0, r, 0}, color, false);
                circle(o, {0, 0, r}, {0, r, 0}, color, false);
                break;
            case fx::EmitterShape::Cone: {
                circle(o, {r, 0, 0}, {0, 0, r}, color, false);
                const float h = 0.5f;
                const float rt = r + h * std::tan(em.shape.angle_degrees * 0.0174533f);
                circle(o + glm::vec3(0, h, 0), {rt, 0, 0}, {0, 0, rt}, color, false);
                line(to_world(o + glm::vec3(r, 0, 0)), to_world(o + glm::vec3(rt, h, 0)), color);
                line(to_world(o - glm::vec3(r, 0, 0)), to_world(o + glm::vec3(-rt, h, 0)), color);
                break;
            }
            case fx::EmitterShape::Box: box(o, em.shape.box_half_extents, color, false); break;
            case fx::EmitterShape::Disc: circle(o, {r, 0, 0}, {0, 0, r}, color, false); break;
        }
    }
}

void ParticleSystem::set_mesh_source(std::uint32_t request, const MeshSource& source) {
    if (request >= mesh_request_count_) return;
    mesh_sources_[request] = source;
    mesh_resolved_[request] = source.vertices.valid() && source.table.valid() && source.count > 0;
}

void ParticleSystem::set_colliders(std::span<const fx::ColliderShape> shapes) {
    collider_count_ = static_cast<std::uint32_t>(std::min(shapes.size(), colliders_.size()));
    std::copy_n(shapes.begin(), collider_count_, colliders_.begin());
}

// ---- Per-effect GPU time ------------------------------------------------------------------------

void ParticleSystem::add_profile_sample(double probe_ms, double sim_ms) {
    if (!profile) return;
    // The timings are of the frame frames_in_flight_ ago; the measured instance stays the same
    // for kProfileWindow frames and the first frames of a window are skipped, so the sample
    // belongs to `profile_instance_` without bookkeeping per frame.
    const std::uint32_t age = profile_frames_ % kProfileWindow;
    const bool settled = age > frames_in_flight_ + 1;
    auto entry_of = [&](const InstanceState& st) -> ProfileEntry* {
        const std::string& name = effects_[st.entry].desc->name.empty() ? effects_[st.entry].name : effects_[st.entry].desc->name;
        for (ProfileEntry& e : profile_entries_) {
            if (e.name == name) return &e;
        }
        if (profile_entries_.size() == profile_entries_.capacity()) return nullptr;
        profile_entries_.push_back({name});
        return &profile_entries_.back();
    };
    if (profile_instance_ == kProfileCalibrate && settled && probe_ms >= 0.0) {
        profile_overhead_ms_ = profile_overhead_ms_ > 0.0 ? profile_overhead_ms_ * 0.7 + probe_ms * 0.3 : probe_ms;
    }
    for (ProfileEntry& e : profile_entries_) e.instances = 0;
    for (std::uint32_t i = 0; i < kMaxInstances; ++i) {
        const InstanceState& st = instances_[i];
        if (st.id == 0) continue;
        ProfileEntry* e = entry_of(st);
        if (e == nullptr) continue;
        ++e->instances;
        // Simulation: the instance's share of the alive particles.
        if (sim_ms >= 0.0 && profile_alive_total_ > 0) {
            const double share = sim_ms * static_cast<double>(profile_alive_[i]) / static_cast<double>(profile_alive_total_);
            e->sim_ms = e->measured || e->sim_ms > 0.0 ? e->sim_ms * 0.9 + share * 0.1 : share;
        }
        if (i == profile_instance_ && settled && probe_ms >= 0.0) {
            const double cost = std::max(probe_ms - profile_overhead_ms_, 0.0);
            e->draw_ms = e->measured ? e->draw_ms * 0.8 + cost * 0.2 : cost;
            e->measured = true;
        }
    }
    build_profile_text();
    if (profile_forced_ && profile_frames_ % 600 == 0 && profile_text_length_ > 0) {
        ENGINE_LOG_INFO("Particles: GPU time per effect (draw measured, sim by alive share):\n{}", profile_text());
    }
}

void ParticleSystem::build_profile_text() {
    // Most expensive first (draw + simulation per instance x instances).
    std::array<const ProfileEntry*, kProfileLines> top{};
    std::size_t n = 0;
    auto cost = [](const ProfileEntry* e) { return (e->draw_ms + e->sim_ms) * e->instances; };
    for (const ProfileEntry& e : profile_entries_) {
        if (e.instances == 0) continue;
        std::size_t at = n < top.size() ? n : top.size();
        while (at > 0 && cost(top[at - 1]) < cost(&e)) {
            if (at < top.size()) top[at] = top[at - 1];
            --at;
        }
        if (at < top.size()) {
            top[at] = &e;
            if (n < top.size()) ++n;
        }
    }
    std::size_t len = 0;
    auto append = [&](std::string_view text) {
        const std::size_t k = std::min(text.size(), profile_text_.size() - len);
        std::copy_n(text.data(), k, profile_text_.data() + len);
        len += k;
    };
    std::array<char, 160> line{};
    {
        const auto r = std::format_to_n(line.data(), line.size(), "(pass overhead {:.3f} ms subtracted)", profile_overhead_ms_);
        append(std::string_view(line.data(), static_cast<std::size_t>(r.size)));
    }
    for (std::size_t i = 0; i < n; ++i) {
        const ProfileEntry& e = *top[i];
        const auto r = std::format_to_n(line.data(), line.size(), "\n{} x{}: draw {} ms, sim {:.3f} ms{}",
                                        e.name, e.instances,
                                        e.measured ? std::format("{:.3f}", e.draw_ms * e.instances) : std::string("-"),
                                        e.sim_ms * e.instances, "");
        append(std::string_view(line.data(), static_cast<std::size_t>(r.size)));
    }
    profile_text_length_ = len;
}

// ---- Frame (GPU data) ------------------------------------------------------------------------------

void ParticleSystem::prepare(rhi::Device& device, UniformRing& uniforms, const PrepareInfo& info) {
    ENGINE_PROFILE_SCOPE("Particles prepare");
    emitters_alloc_ = lists_alloc_ = sim_alloc_ = render_alloc_ = {};
    emitter_ring_.begin_frame(info.frame_index);
    list_ring_.begin_frame(info.frame_index);
    // Statistics of the frame that last used this slot (begin_frame waited for it).
    if (const auto* base = static_cast<const std::uint8_t*>(device.mapped_data(stats_buffer_)); base != nullptr) {
        const auto* s = reinterpret_cast<const std::uint32_t*>(base + stats_region_ * info.frame_index);
        stats_.alive = std::min(s[0], pool_);
        stats_.spawned = s[2];
        stats_.dropped = s[3];
        stats_.splashes = s[4];
        if (profile) {
            profile_alive_.fill(0u);
            profile_alive_total_ = 0;
            for (std::uint32_t k = 0; k < slot_high_; ++k) {
                if (!slots_[k].used) continue;
                profile_alive_[slots_[k].instance] += s[16 + k];
                profile_alive_total_ += s[16 + k];
            }
        }
        if (info.frame % 120 == 0 && slot_high_ > 0 && log_slots_) {
            for (std::uint32_t k = 0; k < slot_high_; ++k) {
                if (!slots_[k].used) continue;
                const InstanceState& st = instances_[slots_[k].instance];
                ENGINE_LOG_INFO("Particles: slot {} ({} / {}): {} alive, budget {}, spawn {}", k,
                                effects_[st.entry].name, effects_[st.entry].desc->emitters[slots_[k].emitter].name,
                                s[16 + k], slots_[k].budget, slots_[k].spawn);
            }
            ENGINE_LOG_INFO("Particles: total {} alive, dead {}, spawned {}, dropped {}", s[0], s[1], s[2], s[3]);
        }
    }
    if (!initialized_gpu_ || slot_high_ == 0) return;

    emitters_alloc_ = emitter_ring_.allocate(std::size_t{slot_high_} * sizeof(gpu::ParticleEmitter));
    lists_alloc_ = list_ring_.allocate(std::size_t{kListColliders} * sizeof(std::uint32_t) +
                                       fx::kMaxColliderShapes * sizeof(fx::ColliderShape));
    if (!emitters_alloc_ || !lists_alloc_) {
        emitters_alloc_ = lists_alloc_ = {};
        return;
    }
    auto* records = static_cast<gpu::ParticleEmitter*>(emitters_alloc_.cpu);
    for (std::uint32_t s = 0; s < slot_high_; ++s) {
        const SlotState& slot = slots_[s];
        gpu::ParticleEmitter r{};
        if (slot.used) {
            const InstanceState& st = instances_[slot.instance];
            const EffectEntry& e = effects_[st.entry];
            const fx::EmitterDesc& em = e.desc->emitters[slot.emitter];
            const std::uint16_t d = e.desc_slots[slot.emitter];
            r.world = st.world;
            if (em.local_space) {
                const glm::mat4 t = glm::transpose(st.follow.transform);
                r.follow = {t[0], t[1], t[2]};
                r.follow_size = glm::vec4(st.follow.size_ratio, 0.0f, 0.0f, 0.0f);
            } else {
                r.follow = {glm::vec4(1, 0, 0, 0), glm::vec4(0, 1, 0, 0), glm::vec4(0, 0, 1, 0)};
                r.follow_size = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
            }
            r.previous = glm::vec4(st.previous_origin, max_axis_scale(st.world));
            r.velocity = glm::vec4(st.velocity, st.intensity);
            r.tint = st.tint;
            r.info = glm::uvec4(d, slot.spawn, slot.spawn_base, slot.offset);
            std::uint32_t splash = ~0u, splash_count = 0;
            if (em.collision.splash_emitter >= 0 &&
                static_cast<std::uint32_t>(em.collision.splash_emitter) < st.emitter_count) {
                splash = st.slots[static_cast<std::size_t>(em.collision.splash_emitter)];
                splash_count = std::min(em.collision.splash_count, 63u);
            }
            const bool ribbon = desc_mode_[d] == static_cast<std::uint8_t>(fx::RenderMode::Ribbon);
            r.info2 = glm::uvec4(slot.budget, splash, splash_count, kEmitterActive | (ribbon ? kEmitterRibbon : 0u));
        }
        std::memcpy(&records[s], &r, sizeof(r));
    }
    auto* lists = static_cast<std::uint32_t*>(lists_alloc_.cpu);
    // Physics shapes (after the lists in the same allocation).
    std::memcpy(lists + kListColliders, colliders_.data(), std::size_t{collider_count_} * sizeof(fx::ColliderShape));
    // Mesh emitters with a resolved mesh: one dispatch each.
    mesh_job_count_ = 0;
    for (std::uint32_t s = 0; s < slot_high_; ++s) {
        const SlotState& slot = slots_[s];
        if (!slot.used || slot.spawn == 0) continue;
        const InstanceState& st = instances_[slot.instance];
        if (effects_[st.entry].desc->emitters[slot.emitter].shape.type != fx::EmitterShape::Mesh) continue;
        if (st.mesh_request >= mesh_request_count_ || !mesh_resolved_[st.mesh_request]) continue;
        if (mesh_job_count_ == kMaxMeshJobs) {
            if (!warned_mesh_jobs_) {
                warned_mesh_jobs_ = true;
                ENGINE_LOG_WARN("Particles: more than {} mesh emitters spawn in one frame; the rest wait", kMaxMeshJobs);
            }
            break;
        }
        const MeshSource& m = mesh_sources_[st.mesh_request];
        MeshEmitParams mp{};
        mp.world = m.world;
        mp.info = glm::uvec4(s, m.first, m.count, m.skinned ? 1u : 0u);
        mp.skin = glm::uvec4(m.skin_offset, 0u, 0u, 0u);
        const UniformRing::Allocation a = uniforms.push(mp);
        if (!a) break;
        mesh_job_params_[mesh_job_count_] = a;
        mesh_jobs_[mesh_job_count_++] = {static_cast<std::uint16_t>(s), st.mesh_request};
    }
    // Per-effect GPU time: the instance measured this window (round robin over live instances).
    profile_instance_ = kNone;
    if (profile) {
        if (profile_frames_ % kProfileWindow == 0) {
            // The next live instance after the cursor; past the last one, a calibration window.
            std::uint32_t next = kProfileCalibrate;
            for (std::uint32_t i = profile_cursor_; i < kMaxInstances; ++i) {
                if (instances_[i].id != 0 && instances_[i].seen) {
                    next = i;
                    break;
                }
            }
            profile_history_[0] = next;
            profile_cursor_ = next == kProfileCalibrate ? 0u : next + 1;
        }
        profile_instance_ = profile_history_[0];
        if (profile_instance_ != kProfileCalibrate && instances_[profile_instance_].id == 0) profile_instance_ = kNone;
        if (ribbon_list_.size() < kMaxRibbons) {
            // The no-pixel draw's ribbon entry (calibration, empty passes): no points.
            const std::size_t b = kListRibbon + std::size_t{kMaxRibbons - 1} * 4;
            lists[b] = lists[b + 1] = lists[b + 2] = lists[b + 3] = 0u;
        }
        ++profile_frames_;
    }
    std::copy(spawn_list_.begin(), spawn_list_.end(), lists);
    std::copy(sort_list_.begin(), sort_list_.end(), lists + kListSort);
    for (std::size_t r = 0; r < ribbon_list_.size(); ++r) {
        std::memcpy(lists + kListRibbon + r * 4, &ribbon_list_[r], sizeof(glm::uvec4));
    }

    // Top-down occlusion map: re-rendered when the camera moved a quarter of its extent away
    // from the map's centre, or every ~10 s (moving objects), when an effect needs it.
    bool needs_map = false;
    for (std::uint32_t s = 0; s < slot_high_ && !needs_map; ++s) {
        if (!slots_[s].used) continue;
        const InstanceState& st = instances_[slots_[s].instance];
        needs_map = effects_[st.entry].desc->emitters[slots_[s].emitter].collision.mode == fx::CollisionMode::HeightMap;
    }
    occlusion_due_ = false;
    if (needs_map) {
        const glm::vec2 d(view_.position.x - occlusion_center_.x, view_.position.z - occlusion_center_.z);
        const glm::vec2 y(info.scene_y.x - 1.0f, info.scene_y.y + 1.0f);
        if (!occlusion_valid_ || glm::length(d) > kOcclusionExtent * 0.25f || info.frame - occlusion_frame_ > 600 ||
            y != occlusion_y_) {
            const float texel = kOcclusionExtent / static_cast<float>(kOcclusionResolution);
            occlusion_center_ = glm::vec3(std::floor(view_.position.x / texel) * texel, 0.0f,
                                          std::floor(view_.position.z / texel) * texel);
            occlusion_y_ = y;
            const float r = kOcclusionExtent * 0.5f;
            const float h = std::max(y.y - y.x, 1.0f);
            // Looking down -Y, reverse Z: y = top -> depth 1, y = bottom -> depth 0.
            glm::mat4 m(0.0f);
            m[0][0] = 1.0f / r;
            m[3][0] = -occlusion_center_.x / r;
            m[2][1] = -1.0f / r;
            m[3][1] = occlusion_center_.z / r;
            m[1][2] = 1.0f / h;
            m[3][2] = -y.x / h;
            m[3][3] = 1.0f;
            occlusion_view_proj_ = m;
            occlusion_due_ = true;
            occlusion_frame_ = info.frame;
        }
    }

    gpu::ParticleSimParams p{};
    p.occlusion_view_proj = occlusion_view_proj_;
    p.camera = glm::vec4(view_.position, dt_);
    p.wind = glm::vec4(wind_, time_);
    p.counts = glm::uvec4(pool_, list_in_, slot_high_, static_cast<std::uint32_t>(sort_list_.size()));
    p.counts2 = glm::uvec4(static_cast<std::uint32_t>(ribbon_list_.size()), static_cast<std::uint32_t>(spawn_list_.size()),
                           static_cast<std::uint32_t>(info.frame), (occlusion_valid_ || occlusion_due_) ? 1u : 0u);
    p.depth = glm::vec4(static_cast<float>(info.render_width), static_cast<float>(info.render_height), info.proj[2][2],
                        info.proj[3][2]);
    p.occlusion = glm::vec4(occlusion_y_.x, occlusion_y_.y, static_cast<float>(kOcclusionResolution),
                            uses_shapes_ ? static_cast<float>(collider_count_) : 0.0f);
    p.forward = glm::vec4(view_.forward, kSortRange);
    sim_alloc_ = uniforms.push(p);
    gpu::ParticleRenderParams rp{};
    rp.depth = p.depth;
    rp.camera_right = glm::vec4(view_.right, view_.near_plane);
    rp.camera_up = glm::vec4(view_.up, uses_distortion_ ? 1.0f : 0.0f);
    rp.camera_forward = glm::vec4(view_.forward, time_);
    render_alloc_ = uniforms.push(rp);
}

// ---- Recording ---------------------------------------------------------------------------------

void ParticleSystem::record_simulate(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                     rhi::TextureHandle depth, rhi::TextureHandle shadow_map,
                                     rhi::TextureHandle irradiance, rhi::TextureHandle cloud_shadow,
                                     rhi::SamplerHandle linear_clamp, rhi::SamplerHandle shadow_sampler,
                                     std::uint32_t timing_slot, const UniformRing::Allocation& probes,
                                     rhi::TextureHandle probe_atlas) {
    if (!sim_alloc_ || !emitters_alloc_ || !lists_alloc_ || !frame) return;
    ENGINE_PROFILE_SCOPE("Record particle simulation");
    using S = rhi::ResourceState;
    const std::size_t stats_offset = stats_region_ * device_->frame_index();
    auto pass = [&](std::string_view label, rhi::ComputePipelineHandle pipeline, std::uint32_t slot) {
        cmd.begin_compute_pass(label, slot);
        cmd.set_compute_pipeline(pipeline);
        cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
        cmd.set_uniform_buffer(1, sim_alloc_.buffer, sim_alloc_.offset);
        cmd.set_texture(0, depth);
        cmd.set_texture(1, shadow_map);
        cmd.set_texture(2, irradiance);
        cmd.set_texture(3, occlusion_map_);
        cmd.set_texture(4, cloud_shadow);
        if (probes && probe_atlas.valid()) {  // light probes (particleLight)
            cmd.set_uniform_buffer(5, probes.buffer, probes.offset);
            cmd.set_texture(5, probe_atlas);
        }
        cmd.set_sampler(0, linear_clamp);
        cmd.set_sampler(1, shadow_sampler);
        cmd.set_storage_buffer(8, table_, 0);
        cmd.set_storage_buffer(9, emitters_alloc_.buffer, emitters_alloc_.offset);
        cmd.set_storage_buffer(10, lists_alloc_.buffer, lists_alloc_.offset);
        cmd.set_storage_buffer(11, particles_, 0);
        cmd.set_storage_buffer(12, indices_, 0);
        cmd.set_storage_buffer(13, counters_, 0);
        cmd.set_storage_buffer(14, stats_buffer_, stats_offset);
        cmd.set_storage_buffer(15, ribbons_, 0);
    };
    // Vulkan: last frame's draws read the counters as indirect arguments and the lists as
    // shader inputs.
    cmd.buffer_barrier(counters_, S::IndirectArgument, S::ShaderWrite);
    cmd.buffer_barrier(indices_, S::ShaderRead, S::ShaderWrite);
    cmd.buffer_barrier(particles_, S::ShaderRead, S::ShaderWrite);
    cmd.buffer_barrier(ribbons_, S::ShaderRead, S::ShaderWrite);
    pass("Particles: begin", begin_pipeline_, rhi::kNoTiming);
    cmd.dispatch(groups_for(std::max(slot_high_, 1u), 64));
    cmd.end_compute_pass();
    cmd.buffer_barrier(counters_, S::ShaderWrite, S::ShaderWrite);
    if (!spawn_list_.empty()) {
        pass("Particles: emit", emit_pipeline_, rhi::kNoTiming);
        cmd.dispatch(groups_for(max_spawn_, 64), static_cast<std::uint32_t>(spawn_list_.size()));
        cmd.end_compute_pass();
        cmd.buffer_barrier(counters_, S::ShaderWrite, S::ShaderWrite);
    }
    // Mesh emitters: one dispatch per instance (its triangle table and vertices bound).
    for (std::uint32_t j = 0; j < mesh_job_count_; ++j) {
        const MeshSource& m = mesh_sources_[mesh_jobs_[j].request];
        pass("Particles: emit (mesh)", emit_mesh_pipeline_, rhi::kNoTiming);
        cmd.set_uniform_buffer(2, mesh_job_params_[j].buffer, mesh_job_params_[j].offset);
        cmd.set_storage_buffer(14, m.table, 0);  // particle_emit_mesh.slang: in place of stats, ribbons
        cmd.set_storage_buffer(15, m.vertices, 0);
        cmd.dispatch(groups_for(slots_[mesh_jobs_[j].slot].spawn, 64));
        cmd.end_compute_pass();
        cmd.buffer_barrier(counters_, S::ShaderWrite, S::ShaderWrite);
    }
    pass("Particles: arguments", args_pipeline_, rhi::kNoTiming);
    cmd.dispatch(1);
    cmd.end_compute_pass();
    cmd.buffer_barrier(counters_, S::ShaderWrite, S::IndirectArgument);
    pass("Particles: simulate", simulate_pipeline_, rhi::kNoTiming);
    cmd.dispatch_indirect(counters_, 0);
    cmd.end_compute_pass();
    cmd.buffer_barrier(counters_, S::IndirectArgument, S::ShaderWrite);
    if (splash_active_) {
        pass("Particles: splashes", splash_pipeline_, rhi::kNoTiming);
        cmd.dispatch(groups_for(kMaxSplashes, 64));
        cmd.end_compute_pass();
        cmd.buffer_barrier(counters_, S::ShaderWrite, S::ShaderWrite);
    }
    // Timed here, not on the (optional) sort and ribbon passes after it: a counter sample on
    // the small ribbon encoder measured a 5.5 ms GPU stall on the M3 Pro when two effect
    // lights were active (README "Particles"). Sort and ribbons are charged to the next
    // timed pass (exclusive accounting).
    pass("Particles: finish", finish_pipeline_, timing_slot);
    cmd.dispatch(groups_for(std::max(slot_high_, 1u), 64));
    cmd.end_compute_pass();
    if (!sort_list_.empty()) {
        cmd.buffer_barrier(counters_, S::ShaderWrite, S::ShaderRead);
        pass("Particles: sort", sort_pipeline_, rhi::kNoTiming);
        cmd.dispatch(static_cast<std::uint32_t>(sort_list_.size()));
        cmd.end_compute_pass();
        cmd.buffer_barrier(counters_, S::ShaderRead, S::ShaderWrite);
    }
    if (!ribbon_list_.empty()) {
        pass("Particles: ribbons", ribbon_pipeline_, rhi::kNoTiming);
        cmd.dispatch(static_cast<std::uint32_t>(ribbon_list_.size()));
        cmd.end_compute_pass();
    }
    cmd.buffer_barrier(counters_, S::ShaderWrite, S::IndirectArgument);
    cmd.buffer_barrier(indices_, S::ShaderWrite, S::ShaderRead);
    cmd.buffer_barrier(particles_, S::ShaderWrite, S::ShaderRead);
    cmd.buffer_barrier(ribbons_, S::ShaderWrite, S::ShaderRead);
    list_in_ ^= 1u;
}

// Bindings every simulation pass declares (the shader file lays out all entry points' globals
// together): b2 mesh emission parameters, 4 collider shapes, 5 emission table, 6 vertices.
// Placeholders where a pass does not use them.
void ParticleSystem::record_copy(rhi::CommandList& cmd, rhi::TextureHandle hdr, rhi::TextureHandle copy) {
    rhi::RenderPassDesc pass;
    pass.label = "Scene color copy (distortion)";
    pass.color_count = 1;
    pass.colors[0] = {copy, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
    bool any = false;
    for (const DrawItem& d : draws_) any = any || d.distortion;
    if (any) {
        cmd.set_pipeline(copy_pipeline_);
        cmd.set_texture(4, hdr);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

void ParticleSystem::record_draw(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                                 rhi::TextureHandle reactive,
                                 rhi::TextureHandle depth, rhi::TextureHandle fog_volume, rhi::TextureHandle scene_copy,
                                 rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot, std::uint32_t probe_slot,
                                 std::uint32_t rest_slot) {
    rhi::RenderPassDesc pass;
    pass.label = "Particles";
    pass.timing_slot = timing_slot;
    pass.color_count = 2;
    pass.colors[0] = {hdr, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    pass.colors[1] = {reactive, rhi::LoadOp::Clear, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 0.0f}};
    const bool ready = !draws_.empty() && render_alloc_ && emitters_alloc_ && lists_alloc_ && frame;
    // Per-effect GPU time: the other instances' draws in the usual pass, then the measured
    // instance's draws alone in a pass timed with probe_slot, then a pass with one draw that
    // makes no pixels (rest_slot). The measured instance is drawn after the others while
    // profiling (its draws need not be contiguous: camera-volume emitters sort last).
    bool probe = false;
    bool others = false;
    if (ready && profile && profile_instance_ != kNone && profile_instance_ != kProfileCalibrate &&
        probe_slot != rhi::kNoTiming && rest_slot != rhi::kNoTiming) {
        for (const DrawItem& d : draws_) {
            (slots_[d.slot].instance == profile_instance_ ? probe : others) = true;
        }
    }
    // Calibration window: the probe pass holds one draw that makes no pixels (a ribbon entry
    // with no points), so its time is what a render pass of its own costs (loading and storing
    // the targets); measured draws subtract it.
    const bool spare_ribbon = ribbon_list_.size() < kMaxRibbons;
    const bool calibrate = ready && profile && profile_instance_ == kProfileCalibrate && probe_slot != rhi::kNoTiming &&
                           rest_slot != rhi::kNoTiming && spare_ribbon;
    if (!probe && !calibrate) {
        cmd.begin_render_pass(pass);
        if (ready) record_draws(cmd, 0, draws_.size(), frame, depth, fog_volume, scene_copy, linear_clamp);
        cmd.end_render_pass();
        return;
    }
    if (calibrate) others = true;
    // Empty segments get no pass (Metal does not time a pass without draws: its load and store
    // would be charged to the next timed pass).
    bool first_pass = true;
    auto segment = [&](std::string_view label, std::uint32_t slot) {
        pass.label = label;
        pass.timing_slot = slot;
        pass.colors[1].load = first_pass ? rhi::LoadOp::Clear : rhi::LoadOp::Load;
        first_pass = false;
        cmd.begin_render_pass(pass);
    };
    // A draw that makes no pixels (a ribbon entry with no points, culled in the vertex shader).
    auto no_pixels = [&] {
        if (!spare_ribbon) return;
        cmd.set_pipeline(ribbon_draw_pipeline_);
        cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
        cmd.set_uniform_buffer(1, render_alloc_.buffer, render_alloc_.offset);
        cmd.set_texture(0, flipbook_atlas_);
        cmd.set_texture(1, sprite_atlas_);
        cmd.set_texture(2, depth);
        cmd.set_texture(3, fog_volume);
        cmd.set_texture(4, scene_copy.valid() ? scene_copy : dummy_color_);
        cmd.set_texture(5, custom_atlas_);
        cmd.set_sampler(0, atlas_sampler_);
        cmd.set_sampler(1, linear_clamp);
        cmd.set_storage_buffer(8, table_, 0);
        cmd.set_storage_buffer(9, emitters_alloc_.buffer, emitters_alloc_.offset);
        cmd.set_storage_buffer(10, lists_alloc_.buffer, lists_alloc_.offset);
        cmd.set_storage_buffer(11, particles_, 0);
        cmd.set_storage_buffer(12, indices_, std::size_t{pool_} * 3 * sizeof(std::uint32_t));
        cmd.set_storage_buffer(15, ribbons_, 0);
        cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
        cmd.draw_indexed(6, 1, 0, 0, (kMaxRibbons - 1) * kRibbonPoints);
    };
    if (others) {
        segment("Particles", timing_slot);
        if (calibrate) {
            record_draws(cmd, 0, draws_.size(), frame, depth, fog_volume, scene_copy, linear_clamp);
        } else {
            record_draws(cmd, 0, draws_.size(), frame, depth, fog_volume, scene_copy, linear_clamp, profile_instance_, false);
        }
        cmd.end_render_pass();
    }
    segment(calibrate ? "Particles (profile calibration)" : "Particles (measured effect)", probe_slot);
    if (calibrate) {
        no_pixels();
    } else {
        record_draws(cmd, 0, draws_.size(), frame, depth, fog_volume, scene_copy, linear_clamp, profile_instance_, true);
    }
    cmd.end_render_pass();
    // Always a timed pass after the probe (with a draw): the last pass on the targets measured
    // ~0.1 ms more on the M4 Pro even when it drew nothing (the trailing store).
    segment("Particles (after the measured effect)", rest_slot);
    no_pixels();
    cmd.end_render_pass();
}

void ParticleSystem::record_draws(rhi::CommandList& cmd, std::size_t first, std::size_t end,
                                  const UniformRing::Allocation& frame, rhi::TextureHandle depth,
                                  rhi::TextureHandle fog_volume, rhi::TextureHandle scene_copy,
                                  rhi::SamplerHandle linear_clamp, std::uint32_t instance, bool only) {
    {
        if (first >= end) return;
        ENGINE_PROFILE_SCOPE("Record particles");
        const std::size_t draw_region = std::size_t{pool_} * 3 * sizeof(std::uint32_t);
        rhi::GraphicsPipelineHandle bound{};
        bool have_bound = false;
        for (std::size_t di = first; di < end; ++di) {
            const DrawItem& d = draws_[di];
            // With `instance`: only its draws (`only`) or every draw but its.
            if (instance != kNone && (slots_[d.slot].instance == instance) != only) continue;
            rhi::GraphicsPipelineHandle p = d.ribbon ? ribbon_draw_pipeline_ : draw_pipeline_;
            if (d.distortion) {
                if (!scene_copy.valid()) continue;
                p = distortion_pipeline_;
            }
            if (!have_bound || p != bound) {
                bound = p;
                have_bound = true;
                cmd.set_pipeline(p);
                cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
                cmd.set_uniform_buffer(1, render_alloc_.buffer, render_alloc_.offset);
                cmd.set_texture(0, flipbook_atlas_);
                cmd.set_texture(1, sprite_atlas_);
                cmd.set_texture(2, depth);
                cmd.set_texture(3, fog_volume);
                cmd.set_texture(4, scene_copy.valid() ? scene_copy : dummy_color_);
                cmd.set_texture(5, custom_atlas_);
                cmd.set_sampler(0, atlas_sampler_);
                cmd.set_sampler(1, linear_clamp);
                cmd.set_storage_buffer(8, table_, 0);
                cmd.set_storage_buffer(9, emitters_alloc_.buffer, emitters_alloc_.offset);
                cmd.set_storage_buffer(10, lists_alloc_.buffer, lists_alloc_.offset);
                cmd.set_storage_buffer(11, particles_, 0);
                cmd.set_storage_buffer(12, indices_, draw_region);
                cmd.set_storage_buffer(15, ribbons_, 0);
                cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
            }
            if (d.ribbon) {
                cmd.draw_indexed(6, kRibbonPoints - 1, 0, 0, std::uint32_t{d.ribbon_list} * kRibbonPoints);
            } else {
                cmd.draw_indexed_indirect(counters_, (std::size_t{kCounterArgs} + std::size_t{d.slot} * 5) * 4);
            }
        }
    }
}

}  // namespace engine
