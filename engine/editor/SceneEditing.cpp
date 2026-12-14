#include "editor/SceneEditing.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <system_error>

#include "core/JsonUtil.h"
#include "platform/FileSystem.h"
#include "scene/SceneJson.h"
#include "scene/SceneSerializer.h"

namespace engine::editor {

namespace {

// ---- A JSON scanner that keeps byte offsets ------------------------------------------------------
// Only used on text that already parsed (parse_scene), so it does not validate: it finds where
// values start and end, so an edit can replace one value and leave every other byte alone.

struct Range {
    std::size_t begin = 0, end = 0;
};

struct Member {
    std::string key;
    std::size_t key_begin = 0;
    Range value;
};

std::size_t skip_ws(const std::string& s, std::size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return i;
}

std::size_t scan_string(const std::string& s, std::size_t i) {  // i at the opening quote
    for (++i; i < s.size(); ++i) {
        if (s[i] == '\\') {
            ++i;
        } else if (s[i] == '"') {
            return i + 1;
        }
    }
    return s.size();
}

std::size_t scan_value(const std::string& s, std::size_t i) {
    if (i >= s.size()) return i;
    if (s[i] == '"') return scan_string(s, i);
    if (s[i] == '{' || s[i] == '[') {
        int depth = 0;
        for (; i < s.size(); ++i) {
            const char c = s[i];
            if (c == '"') {
                i = scan_string(s, i) - 1;
            } else if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                if (--depth == 0) return i + 1;
            }
        }
        return s.size();
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' &&
           s[i] != '\r' && s[i] != '\t')
        ++i;
    return i;
}

std::string decode_key(const std::string& s, std::size_t begin, std::size_t end) {
    const json::ParseResult r = json::parse(std::string_view(s).substr(begin, end - begin));
    return r.ok() && r.value.is_string() ? r.value.get<std::string>() : std::string();
}

std::vector<Member> members(const std::string& s, std::size_t open) {  // open at '{'
    std::vector<Member> out;
    std::size_t i = skip_ws(s, open + 1);
    while (i < s.size() && s[i] == '"') {
        Member m;
        m.key_begin = i;
        const std::size_t key_end = scan_string(s, i);
        m.key = decode_key(s, i, key_end);
        i = skip_ws(s, key_end);
        if (i < s.size() && s[i] == ':') ++i;
        m.value.begin = skip_ws(s, i);
        m.value.end = scan_value(s, m.value.begin);
        out.push_back(std::move(m));
        i = skip_ws(s, out.back().value.end);
        if (i < s.size() && s[i] == ',') i = skip_ws(s, i + 1);
    }
    return out;
}

std::vector<Range> elements(const std::string& s, std::size_t open) {  // open at '['
    std::vector<Range> out;
    std::size_t i = skip_ws(s, open + 1);
    while (i < s.size() && s[i] != ']') {
        Range r{i, scan_value(s, i)};
        out.push_back(r);
        i = skip_ws(s, r.end);
        if (i < s.size() && s[i] == ',') i = skip_ws(s, i + 1);
    }
    return out;
}

const Member* find_member(const std::vector<Member>& ms, std::string_view key) {
    for (const Member& m : ms)
        if (m.key == key) return &m;
    return nullptr;
}

// The whitespace before `pos` on its line ("" if something else is there).
std::string indent_at(const std::string& s, std::size_t pos) {
    std::size_t start = pos;
    while (start > 0 && s[start - 1] != '\n') --start;
    for (std::size_t i = start; i < pos; ++i)
        if (s[i] != ' ' && s[i] != '\t') return {};
    return s.substr(start, pos - start);
}

// Value text taken out of the file at `indent` -> text as if at column 0, and back.
std::string dedent(const std::string& v, const std::string& indent) {
    if (indent.empty()) return v;
    std::string out;
    out.reserve(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out += v[i];
        if (v[i] == '\n' && v.compare(i + 1, indent.size(), indent) == 0) i += indent.size();
    }
    return out;
}

std::string reindent(const std::string& v, const std::string& indent) {
    std::string out;
    out.reserve(v.size());
    for (const char c : v) {
        out += c;
        if (c == '\n') out += indent;
    }
    return out;
}

// The "entities" array of the document and the id of each element (empty when it has none).
struct EntityList {
    std::size_t array_open = std::string::npos;
    std::vector<Range> items;
    std::vector<std::string> ids;
};

std::string member_id(const std::string& s, const Member& m) {
    if (s[m.value.begin] == '"') return decode_key(s, m.value.begin, m.value.end);
    return s.substr(m.value.begin, m.value.end - m.value.begin);  // an integer id
}

EntityList entity_list(const std::string& s) {
    EntityList list;
    const std::size_t root = skip_ws(s, 0);
    if (root >= s.size() || s[root] != '{') return list;
    const auto top = members(s, root);
    const Member* entities = find_member(top, "entities");
    if (entities == nullptr || s[entities->value.begin] != '[') return list;
    list.array_open = entities->value.begin;
    list.items = elements(s, list.array_open);
    for (const Range& r : list.items) {
        std::string id;
        if (s[r.begin] == '{')
            if (const auto ms = members(s, r.begin); const Member* m = find_member(ms, "id")) id = member_id(s, *m);
        list.ids.push_back(std::move(id));
    }
    return list;
}

std::string parent_of(const std::string& s, const Range& entity) {
    if (s[entity.begin] != '{') return {};
    const auto ms = members(s, entity.begin);
    const Member* m = find_member(ms, "parent");
    return m != nullptr ? member_id(s, *m) : std::string();
}

// Removes element or member `index` of a list of ranges, with the comma that joins it to its
// neighbour, so the file stays valid JSON and keeps its layout.
void erase_item(std::string& s, const std::vector<Range>& items, std::size_t index) {
    if (index > 0) {
        s.erase(items[index - 1].end, items[index].end - items[index - 1].end);
    } else if (items.size() > 1) {
        s.erase(items[0].begin, items[1].begin - items[0].begin);
    } else {
        s.erase(items[0].begin, items[0].end - items[0].begin);
    }
}

bool write_file(const std::filesystem::path& file, const std::string& text, std::string& error) {
    // Through a temporary name the game's file watcher ignores, then a rename: the hot reload and
    // Claude Code never read a half-written scene.
    std::filesystem::path tmp = file;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = std::format("cannot write {}", tmp.string());
            return false;
        }
        out << text;
        if (!out) {
            error = std::format("cannot write {}", tmp.string());
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, file, ec);
    if (ec) {
        error = std::format("cannot replace {}: {}", file.string(), ec.message());
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

std::string quoted_list(const std::vector<std::string>& ids) {
    std::string out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) out += i + 1 == ids.size() ? " and " : ", ";
        out += "`" + ids[i] + "`";
    }
    return out;
}

}  // namespace

// ---- SceneDocument ----------------------------------------------------------------------------------

bool SceneDocument::load(const std::filesystem::path& game_dir, const std::string& scene_rel, std::string& error) {
    *this = SceneDocument();
    const std::filesystem::path file = game_dir / scene_rel;
    std::optional<std::string> text = fs::read_text_file(file, error);
    if (!text) return false;
    SceneLoadResult r = parse_scene(*text, scene_rel);
    if (!r.ok()) {
        error = r.errors.empty() ? std::format("{}: not a scene file", scene_rel) : r.errors.front();
        return false;
    }
    file_ = file;
    scene_rel_ = scene_rel;
    text_ = std::move(*text);
    scene_ = std::move(r.scene);
    problems_ = std::move(r.errors);
    problems_.insert(problems_.end(), r.warnings.begin(), r.warnings.end());
    remember_disk_state();
    return true;
}

void SceneDocument::remember_disk_state() {
    std::error_code ec;
    disk_time_ = std::filesystem::last_write_time(file_, ec);
    disk_size_ = std::filesystem::file_size(file_, ec);
    if (ec) disk_size_ = 0;
}

bool SceneDocument::commit(std::string text, std::string& error) {
    SceneLoadResult r = parse_scene(text, scene_rel_);
    if (!r.ok()) {
        error = std::format("the edit would break {}; nothing was written", scene_rel_);
        return false;
    }
    if (!write_file(file_, text, error)) return false;
    text_ = std::move(text);
    scene_ = std::move(r.scene);
    problems_ = std::move(r.errors);
    problems_.insert(problems_.end(), r.warnings.begin(), r.warnings.end());
    remember_disk_state();
    return true;
}

bool SceneDocument::apply_transform_text(const std::string& id, const std::string& value, std::string* previous,
                                         std::string& error) {
    const EntityList list = entity_list(text_);
    const auto it = std::find(list.ids.begin(), list.ids.end(), id);
    if (it == list.ids.end() || text_[list.items[static_cast<std::size_t>(it - list.ids.begin())].begin] != '{') {
        error = std::format("there is no entity \"{}\" in {} any more", id, scene_rel_);
        return false;
    }
    const Range entity = list.items[static_cast<std::size_t>(it - list.ids.begin())];
    const std::vector<Member> ms = members(text_, entity.begin);
    std::string text = text_;
    std::size_t index = ms.size();
    for (std::size_t i = 0; i < ms.size(); ++i)
        if (ms[i].key == "transform") index = i;

    if (index < ms.size()) {
        const Member& m = ms[index];
        const std::string indent = indent_at(text_, m.key_begin);
        if (previous != nullptr) *previous = dedent(text_.substr(m.value.begin, m.value.end - m.value.begin), indent);
        if (value.empty()) {
            std::vector<Range> ranges;
            for (const Member& x : ms) ranges.push_back({x.key_begin, x.value.end});
            erase_item(text, ranges, index);
        } else {
            text.replace(m.value.begin, m.value.end - m.value.begin, reindent(value, indent));
        }
    } else {
        if (previous != nullptr) previous->clear();
        if (value.empty()) return true;  // already without a transform
        // After the identifying keys (the place the serializer writes it), else first.
        std::size_t after = ms.size();
        for (std::size_t i = 0; i < ms.size(); ++i)
            if (ms[i].key == "id" || ms[i].key == "name" || ms[i].key == "parent" || ms[i].key == "parent_bone" ||
                ms[i].key == "tags")
                after = i;
        if (after < ms.size()) {
            const std::string indent = indent_at(text_, ms[after].key_begin);
            text.insert(ms[after].value.end, ",\n" + indent + "\"transform\": " + reindent(value, indent));
        } else if (!ms.empty()) {
            const std::string indent = indent_at(text_, ms[0].key_begin);
            text.insert(ms[0].key_begin, "\"transform\": " + reindent(value, indent) + ",\n" + indent);
        } else {
            const std::string outer = indent_at(text_, entity.begin);
            text.replace(entity.begin, entity.end - entity.begin,
                         "{\n" + outer + "  \"transform\": " + reindent(value, outer + "  ") + "\n" + outer + "}");
        }
    }
    if (text == text_) return true;
    return commit(std::move(text), error);
}

bool SceneDocument::apply_remove(const std::string& id, Step& step, std::string& error) {
    EntityList list = entity_list(text_);
    const auto it = std::find(list.ids.begin(), list.ids.end(), id);
    if (it == list.ids.end()) {
        error = std::format("there is no entity \"{}\" in {} any more", id, scene_rel_);
        return false;
    }
    // The entity and everything whose "parent" chain leads to it.
    std::set<std::string> doomed{id};
    for (bool grew = true; grew;) {
        grew = false;
        for (std::size_t i = 0; i < list.items.size(); ++i) {
            if (list.ids[i].empty() || doomed.contains(list.ids[i])) continue;
            if (doomed.contains(parent_of(text_, list.items[i]))) {
                doomed.insert(list.ids[i]);
                grew = true;
            }
        }
    }
    step.removed.clear();
    for (std::size_t i = 0; i < list.items.size(); ++i) {
        if (!doomed.contains(list.ids[i])) continue;
        const Range r = list.items[i];
        step.removed.emplace_back(i, dedent(text_.substr(r.begin, r.end - r.begin), indent_at(text_, r.begin)));
    }
    std::string text = text_;
    for (auto r = step.removed.rbegin(); r != step.removed.rend(); ++r) {
        const EntityList now = entity_list(text);
        erase_item(text, now.items, r->first);
    }
    return commit(std::move(text), error);
}

bool SceneDocument::apply_insert(const Step& step, std::string& error) {
    {
        const EntityList list = entity_list(text_);
        if (list.array_open == std::string::npos) {
            error = std::format("{} has no \"entities\" list any more", scene_rel_);
            return false;
        }
        for (const auto& [index, entity] : step.removed) {
            const json::ParseResult r = json::parse(entity);
            std::string rid;
            if (r.ok() && r.value.is_object() && r.value.contains("id")) {
                const auto& v = r.value["id"];
                rid = v.is_string() ? v.get<std::string>() : v.dump();
            }
            if (!rid.empty() && std::find(list.ids.begin(), list.ids.end(), rid) != list.ids.end()) {
                error = std::format("cannot bring \"{}\" back: the id is in use again", rid);
                return false;
            }
        }
    }
    std::string text = text_;
    for (const auto& [index, entity] : step.removed) {
        const EntityList list = entity_list(text);
        if (list.items.empty()) {
            const std::string outer = indent_at(text, list.array_open);
            const std::size_t close = skip_ws(text, list.array_open + 1);
            text.replace(list.array_open, close + 1 - list.array_open,
                         "[\n" + outer + "  " + reindent(entity, outer + "  ") + "\n" + outer + "]");
        } else if (index < list.items.size()) {
            const std::string indent = indent_at(text, list.items[index].begin);
            text.insert(list.items[index].begin, reindent(entity, indent) + ",\n" + indent);
        } else {
            const std::string indent = indent_at(text, list.items.back().begin);
            text.insert(list.items.back().end, ",\n" + indent + reindent(entity, indent));
        }
    }
    return commit(std::move(text), error);
}

bool SceneDocument::set_transform(const std::string& id, const LocalTransform& t, std::string& error) {
    if (!loaded()) {
        error = "no scene is open";
        return false;
    }
    const entt::entity e = scene_->find(id);
    if (e == entt::null) {
        error = std::format("there is no entity \"{}\" in {}", id, scene_rel_);
        return false;
    }
    // A click without a drag: the same values give no write (the file keeps its own layout).
    {
        const LocalTransform now = local_transform_of(*scene_, e);
        const auto same = [](const glm::vec3& a, const glm::vec3& b) { return glm::all(glm::lessThanEqual(glm::abs(a - b), glm::vec3(1e-6f))); };
        if (same(now.position, t.position) && same(now.scale, t.scale) &&
            std::abs(glm::dot(now.rotation, glm::normalize(t.rotation))) >= 1.0f - 1e-9f)
            return true;
    }
    // The value as the serializer writes it (rounding, scale shorthand, rotation omitted when none).
    scene_->registry().get<Transform>(e).set_local(t.position, t.rotation, t.scale);
    const std::string value = scene_json::write_entity(*scene_, e)["transform"].dump(2);
    Step step;
    step.kind = Step::Kind::Transform;
    step.id = id;
    step.after = value;
    const std::string before_text = text_;
    if (!apply_transform_text(id, value, &step.before, error)) {
        // Put the copy back to what the file says.
        if (SceneLoadResult r = parse_scene(text_, scene_rel_); r.ok()) scene_ = std::move(r.scene);
        return false;
    }
    if (text_ == before_text) return true;
    step.file_before = before_text;
    step.file_after = text_;
    undo_.push_back(std::move(step));
    redo_.clear();
    note("moved", id);
    return true;
}

bool SceneDocument::remove(const std::string& id, std::string& error) {
    if (!loaded()) {
        error = "no scene is open";
        return false;
    }
    Step step;
    step.kind = Step::Kind::Remove;
    step.id = id;
    step.file_before = text_;
    if (!apply_remove(id, step, error)) return false;
    step.file_after = text_;
    note(step.removed.size() > 1 ? std::format("deleted (with {} children)", step.removed.size() - 1) : "deleted", id);
    undo_.push_back(std::move(step));
    redo_.clear();
    return true;
}

bool SceneDocument::undo(std::string& error) {
    if (undo_.empty()) return false;
    Step step = std::move(undo_.back());
    undo_.pop_back();
    bool ok = false;
    const std::string start = text_;
    if (!step.file_after.empty() && text_ == step.file_after) {
        ok = commit(step.file_before, error);  // nobody touched the file since: put it back exactly
    } else if (step.kind == Step::Kind::Transform) {
        ok = apply_transform_text(step.id, step.before, nullptr, error);
    } else {
        ok = apply_insert(step, error);
    }
    if (ok) {
        note(step.kind == Step::Kind::Transform ? "moved" : "restored", step.id);
        // For redo: the file as it is now, and as it was before this undo.
        step.file_after = start;
        step.file_before = text_;
        redo_.push_back(std::move(step));
    }
    return ok;
}

bool SceneDocument::redo(std::string& error) {
    if (redo_.empty()) return false;
    Step step = std::move(redo_.back());
    redo_.pop_back();
    bool ok = false;
    const std::string start = text_;
    if (!step.file_before.empty() && text_ == step.file_before) {
        ok = commit(step.file_after, error);
    } else if (step.kind == Step::Kind::Transform) {
        ok = apply_transform_text(step.id, step.after, nullptr, error);
    } else {
        ok = apply_remove(step.id, step, error);
    }
    if (ok) {
        note(step.kind == Step::Kind::Transform ? "moved" : "deleted", step.id);
        step.file_before = start;
        step.file_after = text_;
        undo_.push_back(std::move(step));
    }
    return ok;
}

bool SceneDocument::poll(std::string& error) {
    if (!loaded()) return false;
    std::error_code ec;
    const auto time = std::filesystem::last_write_time(file_, ec);
    if (ec) return false;  // gone for a moment (an editor replacing it); look again later
    const auto size = std::filesystem::file_size(file_, ec);
    if (ec || (time == disk_time_ && size == disk_size_)) return false;
    disk_time_ = time;
    disk_size_ = size;
    std::optional<std::string> text = fs::read_text_file(file_, error);
    if (!text || *text == text_) return false;
    SceneLoadResult r = parse_scene(*text, scene_rel_);
    if (!r.ok()) {
        error = r.errors.empty() ? std::format("{}: not a scene file", scene_rel_) : r.errors.front();
        return false;
    }
    text_ = std::move(*text);
    scene_ = std::move(r.scene);
    problems_ = std::move(r.errors);
    problems_.insert(problems_.end(), r.warnings.begin(), r.warnings.end());
    return true;
}

void SceneDocument::note(const std::string& verb, const std::string& id) {
    const std::pair<std::string, std::string> n{verb, id};
    if (std::find(notes_.begin(), notes_.end(), n) == notes_.end()) notes_.push_back(n);
}

std::string SceneDocument::take_chat_note() {
    std::string out = chat_note();
    notes_.clear();
    return out;
}

std::string SceneDocument::chat_note() const {
    if (notes_.empty()) return {};
    // Group the ids by verb, in the order the verbs first appeared.
    std::vector<std::string> verbs;
    std::map<std::string, std::vector<std::string>> ids;
    for (const auto& [verb, id] : notes_) {
        if (!ids.contains(verb)) verbs.push_back(verb);
        ids[verb].push_back(id);
    }
    std::string out = "In the scene editor the user ";
    for (std::size_t i = 0; i < verbs.size(); ++i) {
        if (i > 0) out += i + 1 == verbs.size() ? " and " : ", ";
        const std::string& verb = verbs[i];
        const auto paren = verb.find(" (");
        if (paren == std::string::npos) {
            out += verb + " " + quoted_list(ids[verb]);
        } else {
            out += verb.substr(0, paren) + " " + quoted_list(ids[verb]) + verb.substr(paren);
        }
    }
    out += " in " + scene_rel_ + ". The file on disk has these changes.";
    return out;
}

// ---- Helpers ----------------------------------------------------------------------------------------

LocalTransform local_transform_of(const Scene& scene, entt::entity e) {
    LocalTransform t;
    if (!scene.valid(e)) return t;
    if (const Transform* tr = scene.registry().try_get<Transform>(e)) {
        t.position = tr->position();
        t.rotation = tr->rotation();
        t.scale = tr->scale();
    }
    return t;
}

bool sync_live(Scene& live, const std::string& id, const LocalTransform& t) {
    const entt::entity e = live.find(id);
    if (!live.alive(e)) return false;
    Transform* tr = live.registry().try_get<Transform>(e);
    if (tr == nullptr) return false;
    tr->set_local(t.position, t.rotation, t.scale);
    return true;
}

std::optional<float> ray_box(const glm::vec3& origin, const glm::vec3& dir, const glm::vec3& min, const glm::vec3& max) {
    float t0 = 0.0f;
    float t1 = std::numeric_limits<float>::max();
    for (int a = 0; a < 3; ++a) {
        if (std::abs(dir[a]) < 1e-12f) {
            if (origin[a] < min[a] || origin[a] > max[a]) return std::nullopt;
            continue;
        }
        float n = (min[a] - origin[a]) / dir[a];
        float f = (max[a] - origin[a]) / dir[a];
        if (n > f) std::swap(n, f);
        t0 = std::max(t0, n);
        t1 = std::min(t1, f);
        if (t0 > t1) return std::nullopt;
    }
    return t0;
}

std::string pick(const glm::vec3& origin, const glm::vec3& dir, const std::vector<PickBox>& boxes) {
    struct Hit {
        float distance;
        float volume;
        const std::string* id;
    };
    std::vector<Hit> hits;
    for (const PickBox& b : boxes) {
        if (const auto d = ray_box(origin, dir, b.min, b.max)) {
            const glm::vec3 e = glm::max(b.max - b.min, glm::vec3(0.0f));
            hits.push_back({*d, e.x * e.y * e.z, &b.id});
        }
    }
    if (hits.empty()) return {};
    // Boxes around the camera (a room, the terrain) would hide everything in front of it: they
    // count only when nothing else is under the cursor.
    if (std::any_of(hits.begin(), hits.end(), [](const Hit& h) { return h.distance > 0.0f; }))
        std::erase_if(hits, [](const Hit& h) { return h.distance <= 0.0f; });
    const float nearest = std::min_element(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
                              return a.distance < b.distance;
                          })->distance;
    const float tie = nearest * 0.01f + 1e-4f;
    const Hit* best = nullptr;
    for (const Hit& h : hits)
        if (h.distance <= nearest + tie && (best == nullptr || h.volume < best->volume)) best = &h;
    return *best->id;
}

}  // namespace engine::editor
