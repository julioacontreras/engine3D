#include "simulation/Fracture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace engine::fracture {
namespace {

constexpr std::uint32_t kNone = ~0u;

// ---- Deterministic random numbers (splitmix64; no std distributions: they differ by library) ----
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }  // [0, 1)
};

struct Tri {
    std::uint32_t v[3];
    std::uint32_t material;
};

// A closed piece being cut: welded positions (topology), attribute vertices pointing at them,
// triangles of attribute vertices. Compact: every position and attribute vertex is used.
struct Piece {
    std::vector<glm::dvec3> pos;
    std::vector<Vertex> attrs;
    std::vector<std::uint32_t> attr_pos;
    std::vector<Tri> tris;
    void clear() {
        pos.clear();
        attrs.clear();
        attr_pos.clear();
        tris.clear();
    }
};

struct Plane {
    glm::dvec3 n{0.0};
    double c = 0.0;  // inside: dot(n, p) <= c
};

struct P2 {
    double x = 0.0, y = 0.0;
};
bool operator==(const P2& a, const P2& b) { return a.x == b.x && a.y == b.y; }
double cross2(const P2& o, const P2& a, const P2& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); }

std::uint64_t pair_key(std::uint32_t a, std::uint32_t b) {
    const std::uint32_t lo = std::min(a, b), hi = std::max(a, b);
    return (static_cast<std::uint64_t>(lo) << 32) | hi;
}
std::uint64_t directed_key(std::uint32_t a, std::uint32_t b) { return (static_cast<std::uint64_t>(a) << 32) | b; }

// ---- Cap triangulation -------------------------------------------------------------------------

// Ear clipping of one loop (indices into `pts`), `sign` = +1 for a counter-clockwise loop.
// Triangles follow the loop's order (prev, ear, next), so the winding matches the loop whatever the
// geometry: the cap's edges always pair with the cut edges (watertight).
void ear_clip(const std::vector<std::uint32_t>& loop, const std::vector<P2>& pts, double sign,
              std::vector<std::uint32_t>& out) {
    const std::size_t n = loop.size();
    if (n < 3) return;
    std::vector<std::uint32_t> prev(n), next(n);
    for (std::size_t i = 0; i < n; ++i) {
        prev[i] = static_cast<std::uint32_t>((i + n - 1) % n);
        next[i] = static_cast<std::uint32_t>((i + 1) % n);
    }
    auto is_ear = [&](std::uint32_t i) {
        const std::uint32_t p = prev[i], q = next[i];
        const P2 &a = pts[loop[p]], &b = pts[loop[i]], &c = pts[loop[q]];
        if (sign * cross2(a, b, c) <= 0.0) return false;
        for (std::uint32_t k = next[q]; k != p; k = next[k]) {
            const P2& v = pts[loop[k]];
            if (v == a || v == b || v == c) continue;
            if (sign * cross2(a, b, v) >= 0.0 && sign * cross2(b, c, v) >= 0.0 && sign * cross2(c, a, v) >= 0.0) {
                return false;
            }
        }
        return true;
    };
    auto emit = [&](std::uint32_t i) {
        out.push_back(loop[prev[i]]);
        out.push_back(loop[i]);
        out.push_back(loop[next[i]]);
        next[prev[i]] = next[i];
        prev[next[i]] = prev[i];
    };
    std::size_t remaining = n;
    std::uint32_t i = 0;
    while (remaining > 3) {
        bool found = false;
        for (std::size_t step = 0; step < remaining; ++step, i = next[i]) {
            if (is_ear(i)) {
                found = true;
                break;
            }
        }
        if (!found) {
            // Degenerate (collinear or numerically tangled): clip a vertex that is not reflex if
            // there is one, else any. Topology stays valid; the area may be thin.
            std::uint32_t pick = i;
            for (std::size_t step = 0; step < remaining; ++step, i = next[i]) {
                if (sign * cross2(pts[loop[prev[i]]], pts[loop[i]], pts[loop[next[i]]]) >= 0.0) {
                    pick = i;
                    break;
                }
            }
            i = pick;
        }
        const std::uint32_t after = next[i];
        emit(i);
        i = after;
        --remaining;
    }
    emit(i);
}

double loop_area(const std::vector<std::uint32_t>& loop, const std::vector<P2>& pts) {
    double a = 0.0;
    for (std::size_t i = 0, n = loop.size(); i < n; ++i) {
        const P2 &p = pts[loop[i]], &q = pts[loop[(i + 1) % n]];
        a += p.x * q.y - q.x * p.y;
    }
    return 0.5 * a;
}

bool point_in_loop(const P2& p, const std::vector<std::uint32_t>& loop, const std::vector<P2>& pts) {
    bool inside = false;
    for (std::size_t i = 0, n = loop.size(), j = n - 1; i < n; j = i++) {
        const P2 &a = pts[loop[i]], &b = pts[loop[j]];
        if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) inside = !inside;
    }
    return inside;
}

// Splices `hole` (clockwise) into `outer` (counter-clockwise) through a bridge from the hole's
// rightmost vertex to a visible vertex of the outer loop (Eberly, "Triangulation by ear clipping").
void bridge_hole(std::vector<std::uint32_t>& outer, const std::vector<std::uint32_t>& hole, const std::vector<P2>& pts) {
    std::size_t m = 0;
    for (std::size_t i = 1; i < hole.size(); ++i) {
        const P2 &a = pts[hole[i]], &b = pts[hole[m]];
        if (a.x > b.x || (a.x == b.x && a.y < b.y)) m = i;
    }
    const P2 M = pts[hole[m]];
    double best_x = std::numeric_limits<double>::infinity();
    std::size_t best_p = kNone;
    for (std::size_t k = 0, n = outer.size(); k < n; ++k) {
        const P2 &a = pts[outer[k]], &b = pts[outer[(k + 1) % n]];
        // Edges crossing the horizontal line through M (half-open: a vertex on it counts once).
        if ((a.y > M.y) == (b.y > M.y)) continue;
        const double ix = a.x + (M.y - a.y) * (b.x - a.x) / (b.y - a.y);
        const std::size_t endpoint = a.x > b.x ? k : (k + 1) % n;
        if (ix < M.x || ix >= best_x) continue;
        best_x = ix;
        best_p = endpoint;
    }
    std::size_t p = best_p;
    if (p == kNone) {
        // No edge to the right (numerical trouble): the nearest outer vertex.
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < outer.size(); ++k) {
            const P2& v = pts[outer[k]];
            const double d = (v.x - M.x) * (v.x - M.x) + (v.y - M.y) * (v.y - M.y);
            if (d < best) best = d, p = k;
        }
    } else {
        // Reflex vertices inside the triangle (M, I, P) may hide P: take the one closest in angle.
        const P2 I{best_x, M.y};
        const P2 P = pts[outer[p]];
        double best_tan = std::numeric_limits<double>::infinity(), best_d = best_tan;
        const double tri_sign = cross2(M, I, P) >= 0.0 ? 1.0 : -1.0;
        for (std::size_t k = 0, n = outer.size(); k < n; ++k) {
            if (k == p) continue;
            const P2& v = pts[outer[k]];
            if (v == P) continue;
            const P2 &a = pts[outer[(k + n - 1) % n]], &c = pts[outer[(k + 1) % n]];
            if (cross2(a, v, c) >= 0.0) continue;  // convex: cannot hide P
            if (tri_sign * cross2(M, I, v) < 0.0 || tri_sign * cross2(I, P, v) < 0.0 || tri_sign * cross2(P, M, v) < 0.0) {
                continue;
            }
            const double dx = v.x - M.x;
            if (dx <= 0.0) continue;
            const double t = std::abs(v.y - M.y) / dx;
            const double d = dx * dx + (v.y - M.y) * (v.y - M.y);
            if (t < best_tan || (t == best_tan && d < best_d)) best_tan = t, best_d = d, p = k;
        }
    }
    std::vector<std::uint32_t> merged;
    merged.reserve(outer.size() + hole.size() + 2);
    merged.insert(merged.end(), outer.begin(), outer.begin() + static_cast<std::ptrdiff_t>(p) + 1);
    for (std::size_t i = 0; i <= hole.size(); ++i) merged.push_back(hole[(m + i) % hole.size()]);
    merged.insert(merged.end(), outer.begin() + static_cast<std::ptrdiff_t>(p), outer.end());
    outer = std::move(merged);
}

// Triangulates the loops of one cap (indices into `pts`): outer loops counter-clockwise, holes
// clockwise, each hole inside the smallest outer loop that contains it.
void triangulate_cap(std::vector<std::vector<std::uint32_t>>& loops, const std::vector<P2>& pts,
                     std::vector<std::uint32_t>& out) {
    std::vector<double> area(loops.size());
    for (std::size_t i = 0; i < loops.size(); ++i) area[i] = loop_area(loops[i], pts);
    std::vector<std::vector<std::size_t>> holes_of(loops.size());
    std::vector<bool> is_hole(loops.size(), false);
    for (std::size_t h = 0; h < loops.size(); ++h) {
        if (area[h] >= 0.0) continue;
        std::size_t best = kNone;
        for (std::size_t o = 0; o < loops.size(); ++o) {
            if (area[o] <= 0.0) continue;
            if (!point_in_loop(pts[loops[h][0]], loops[o], pts)) continue;
            if (best == kNone || area[o] < area[best]) best = o;
        }
        if (best != kNone) {
            holes_of[best].push_back(h);
            is_hole[h] = true;
        }
    }
    for (std::size_t o = 0; o < loops.size(); ++o) {
        if (is_hole[o]) continue;
        std::vector<std::uint32_t> poly = loops[o];
        std::vector<std::size_t>& holes = holes_of[o];
        auto max_x = [&](std::size_t h) {
            double x = -std::numeric_limits<double>::infinity();
            for (std::uint32_t v : loops[h]) x = std::max(x, pts[v].x);
            return x;
        };
        std::stable_sort(holes.begin(), holes.end(), [&](std::size_t a, std::size_t b) { return max_x(a) > max_x(b); });
        for (std::size_t h : holes) bridge_hole(poly, loops[h], pts);
        ear_clip(poly, pts, area[o] >= 0.0 ? 1.0 : -1.0, out);
    }
}

// ---- Clipping -----------------------------------------------------------------------------------

struct Scratch {
    std::vector<double> d;
    std::vector<std::uint32_t> pos_remap, attr_remap;
    std::unordered_map<std::uint64_t, std::uint32_t> pos_cut, attr_cut;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> cap_edges;  // (enter, exit) cut positions
    std::vector<std::uint32_t> cap_next, cap_attr;
    std::vector<std::vector<std::uint32_t>> loops;
    std::vector<P2> pts;
    std::vector<std::uint32_t> cap_tris;
    std::uint32_t open_loops = 0;
};

Vertex lerp_vertex(const Vertex& a, const Vertex& b, float t) {
    Vertex v;
    v.normal = a.normal + (b.normal - a.normal) * t;
    const float nl = glm::length(v.normal);
    v.normal = nl > 1e-12f ? v.normal / nl : a.normal;
    glm::vec3 tg = glm::vec3(a.tangent) + (glm::vec3(b.tangent) - glm::vec3(a.tangent)) * t;
    const float tl = glm::length(tg);
    tg = tl > 1e-12f ? tg / tl : glm::vec3(a.tangent);
    v.tangent = glm::vec4(tg, t < 0.5f ? a.tangent.w : b.tangent.w);
    v.uv = a.uv + (b.uv - a.uv) * t;
    return v;
}

enum class ClipResult { Unchanged, Empty, Cut };

ClipResult clip(const Piece& in, const Plane& pl, std::uint32_t interior_material, float uv_scale, Piece& out,
                Scratch& s) {
    s.d.resize(in.pos.size());
    bool any_out = false, any_in = false;
    for (std::size_t i = 0; i < in.pos.size(); ++i) {
        s.d[i] = glm::dot(pl.n, in.pos[i]) - pl.c;
        if (s.d[i] > 0.0) {
            any_out = true;
        } else {
            any_in = true;
        }
    }
    if (!any_out) return ClipResult::Unchanged;
    if (!any_in) return ClipResult::Empty;

    out.clear();
    s.pos_remap.assign(in.pos.size(), kNone);
    s.attr_remap.assign(in.attrs.size(), kNone);
    s.pos_cut.clear();
    s.attr_cut.clear();
    s.cap_edges.clear();

    auto keep_attr = [&](std::uint32_t a) {
        if (s.attr_remap[a] != kNone) return s.attr_remap[a];
        const std::uint32_t p = in.attr_pos[a];
        if (s.pos_remap[p] == kNone) {
            s.pos_remap[p] = static_cast<std::uint32_t>(out.pos.size());
            out.pos.push_back(in.pos[p]);
        }
        s.attr_remap[a] = static_cast<std::uint32_t>(out.attrs.size());
        out.attrs.push_back(in.attrs[a]);
        out.attr_pos.push_back(s.pos_remap[p]);
        return s.attr_remap[a];
    };
    // The cut point of edge (a, b) of attribute vertices, one of them outside.
    auto cut_attr = [&](std::uint32_t a, std::uint32_t b) {
        const std::uint32_t pa = in.attr_pos[a], pb = in.attr_pos[b];
        const std::uint32_t lo = std::min(pa, pb), hi = std::max(pa, pb);
        auto [pit, pnew] = s.pos_cut.try_emplace(pair_key(pa, pb), 0u);
        if (pnew) {
            // Always from the lower id: both triangles of the edge get the very same point.
            const double t = s.d[lo] / (s.d[lo] - s.d[hi]);
            pit->second = static_cast<std::uint32_t>(out.pos.size());
            out.pos.push_back(in.pos[lo] + (in.pos[hi] - in.pos[lo]) * t);
        }
        const std::uint32_t pid = pit->second;
        auto [ait, anew] = s.attr_cut.try_emplace(pair_key(a, b), 0u);
        if (anew) {
            const std::uint32_t first = std::min(a, b), second = std::max(a, b);
            const std::uint32_t pf = in.attr_pos[first], ps = in.attr_pos[second];
            const float t = static_cast<float>(s.d[pf] / (s.d[pf] - s.d[ps]));
            ait->second = static_cast<std::uint32_t>(out.attrs.size());
            out.attrs.push_back(lerp_vertex(in.attrs[first], in.attrs[second], t));
            out.attr_pos.push_back(pid);
        }
        return ait->second;
    };

    for (const Tri& t : in.tris) {
        bool o[3];
        int outside = 0;
        for (int k = 0; k < 3; ++k) {
            o[k] = s.d[in.attr_pos[t.v[k]]] > 0.0;
            outside += o[k] ? 1 : 0;
        }
        if (outside == 3) continue;
        if (outside == 0) {
            out.tris.push_back({{keep_attr(t.v[0]), keep_attr(t.v[1]), keep_attr(t.v[2])}, t.material});
            continue;
        }
        std::array<std::uint32_t, 4> poly{};
        std::size_t count = 0;
        std::uint32_t enter = kNone, exit = kNone;
        for (int k = 0; k < 3; ++k) {
            const int k1 = (k + 1) % 3;
            if (!o[k]) poly[count++] = keep_attr(t.v[k]);
            if (o[k] != o[k1]) {
                const std::uint32_t c = cut_attr(t.v[k], t.v[k1]);
                poly[count++] = c;
                (o[k] ? enter : exit) = out.attr_pos[c];
            }
        }
        for (std::size_t i = 1; i + 1 < count; ++i) out.tris.push_back({{poly[0], poly[i], poly[i + 1]}, t.material});
        // The piece's triangles run along the cut from exit to enter; the cap runs back.
        s.cap_edges.emplace_back(enter, exit);
    }

    // The cap: loops of cut points, triangulated in the plane.
    s.cap_next.assign(out.pos.size(), kNone);
    for (const auto& [e, x] : s.cap_edges) s.cap_next[e] = x;
    for (auto& l : s.loops) l.clear();
    std::size_t loop_count = 0;
    for (const auto& [start, unused] : s.cap_edges) {
        (void)unused;
        if (s.cap_next[start] == kNone) continue;  // visited
        if (loop_count == s.loops.size()) s.loops.emplace_back();
        std::vector<std::uint32_t>& loop = s.loops[loop_count];
        std::uint32_t v = start;
        bool closed = false;
        for (std::size_t guard = 0; guard <= out.pos.size(); ++guard) {
            const std::uint32_t nx = s.cap_next[v];
            if (nx == kNone) break;
            loop.push_back(v);
            s.cap_next[v] = kNone;
            v = nx;
            if (v == start) {
                closed = true;
                break;
            }
        }
        if (!closed || loop.size() < 3) {
            if (!closed) ++s.open_loops;
            loop.clear();
            continue;
        }
        ++loop_count;
    }
    if (loop_count == 0) return ClipResult::Cut;

    // Frame of the plane: a x b = n, so counter-clockwise in (a, b) faces +n (out of the piece).
    const glm::dvec3 helper = std::abs(pl.n.x) < 0.9 ? glm::dvec3(1, 0, 0) : glm::dvec3(0, 1, 0);
    const glm::dvec3 a = glm::normalize(glm::cross(helper, pl.n));
    const glm::dvec3 b = glm::cross(pl.n, a);
    s.pts.resize(out.pos.size());
    s.cap_attr.assign(out.pos.size(), kNone);
    std::vector<std::vector<std::uint32_t>> loops(s.loops.begin(), s.loops.begin() + static_cast<std::ptrdiff_t>(loop_count));
    for (const auto& loop : loops) {
        for (std::uint32_t v : loop) {
            const glm::dvec3& p = out.pos[v];
            s.pts[v] = {glm::dot(p, a), glm::dot(p, b)};
            if (s.cap_attr[v] != kNone) continue;
            Vertex cv;
            cv.normal = glm::vec3(pl.n);
            cv.tangent = glm::vec4(glm::vec3(a), -1.0f);  // bitangent = cross(N, T) * w = -b: the image's up
            cv.uv = glm::vec2(static_cast<float>(s.pts[v].x), static_cast<float>(s.pts[v].y)) * uv_scale;
            s.cap_attr[v] = static_cast<std::uint32_t>(out.attrs.size());
            out.attrs.push_back(cv);
            out.attr_pos.push_back(v);
        }
    }
    s.cap_tris.clear();
    triangulate_cap(loops, s.pts, s.cap_tris);
    for (std::size_t i = 0; i + 2 < s.cap_tris.size(); i += 3) {
        out.tris.push_back({{s.cap_attr[s.cap_tris[i]], s.cap_attr[s.cap_tris[i + 1]], s.cap_attr[s.cap_tris[i + 2]]},
                            interior_material});
    }
    return ClipResult::Cut;
}

// ---- Input preparation ----------------------------------------------------------------------------

struct PosKey {
    std::uint32_t x, y, z;
    bool operator==(const PosKey&) const = default;
};
struct PosKeyHash {
    std::size_t operator()(const PosKey& k) const {
        std::uint64_t h = k.x * 0x9E3779B1ull;
        h ^= (k.y + 0x7F4A7C15ull + (h << 6) + (h >> 2)) * 0x85EBCA77ull;
        h ^= (k.z + 0x165667B1ull + (h << 6) + (h >> 2)) * 0xC2B2AE3Dull;
        return static_cast<std::size_t>(h);
    }
};
PosKey pos_key(const glm::vec3& p) {
    PosKey k;
    const float x = p.x == 0.0f ? 0.0f : p.x, y = p.y == 0.0f ? 0.0f : p.y, z = p.z == 0.0f ? 0.0f : p.z;  // -0 == 0
    std::memcpy(&k.x, &x, 4);
    std::memcpy(&k.y, &y, 4);
    std::memcpy(&k.z, &z, 4);
    return k;
}

bool prepare(const SourceMesh& mesh, const VoronoiParams& params, Piece& out, Result& result, std::string& error) {
    if (params.chunks < kMinChunks || params.chunks > kMaxChunks) {
        error = std::format("chunks must be {} to {}, got {}", kMinChunks, kMaxChunks, params.chunks);
        return false;
    }
    if (mesh.indices.empty() || mesh.indices.size() % 3 != 0) {
        error = std::format("the mesh needs whole triangles (3 indices each), got {} indices", mesh.indices.size());
        return false;
    }
    const std::size_t tri_count = mesh.indices.size() / 3;
    if (tri_count > params.max_triangles) {
        error = std::format("the mesh has {} triangles; at most {} can be fractured", tri_count, params.max_triangles);
        return false;
    }
    if (!mesh.materials.empty() && mesh.materials.size() != tri_count) {
        error = std::format("materials: one per triangle expected ({}), got {}", tri_count, mesh.materials.size());
        return false;
    }
    for (std::uint32_t i : mesh.indices) {
        if (i >= mesh.vertices.size()) {
            error = std::format("index {} is out of range ({} vertices)", i, mesh.vertices.size());
            return false;
        }
    }
    for (const Vertex& v : mesh.vertices) {
        if (!std::isfinite(v.position.x) || !std::isfinite(v.position.y) || !std::isfinite(v.position.z)) {
            error = "the mesh has a vertex with a non-finite position";
            return false;
        }
    }
    // Weld positions: the topology the cuts follow (seams of UVs and normals share positions).
    out.clear();
    std::unordered_map<PosKey, std::uint32_t, PosKeyHash> welded;
    welded.reserve(mesh.vertices.size());
    std::vector<std::uint32_t> attr_of(mesh.vertices.size(), kNone);
    out.tris.reserve(tri_count);
    for (std::size_t t = 0; t < tri_count; ++t) {
        Tri tri{};
        tri.material = mesh.materials.empty() ? 0u : mesh.materials[t];
        std::uint32_t pos_ids[3];
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t v = mesh.indices[t * 3 + static_cast<std::size_t>(k)];
            if (attr_of[v] == kNone) {
                auto [it, fresh] = welded.try_emplace(pos_key(mesh.vertices[v].position),
                                                      static_cast<std::uint32_t>(out.pos.size()));
                if (fresh) out.pos.push_back(glm::dvec3(mesh.vertices[v].position));
                attr_of[v] = static_cast<std::uint32_t>(out.attrs.size());
                out.attrs.push_back(mesh.vertices[v]);
                out.attr_pos.push_back(it->second);
            }
            tri.v[k] = attr_of[v];
            pos_ids[k] = out.attr_pos[attr_of[v]];
        }
        if (pos_ids[0] == pos_ids[1] || pos_ids[1] == pos_ids[2] || pos_ids[2] == pos_ids[0]) continue;  // degenerate
        out.tris.push_back(tri);
    }
    if (out.tris.empty()) {
        error = "the mesh has no triangle with three distinct corners";
        return false;
    }
    // Closed and manifold: every directed edge once, and its reverse once.
    std::unordered_map<std::uint64_t, std::uint32_t> edges;
    edges.reserve(out.tris.size() * 3);
    for (const Tri& t : out.tris) {
        for (int k = 0; k < 3; ++k) ++edges[directed_key(out.attr_pos[t.v[k]], out.attr_pos[t.v[(k + 1) % 3]])];
    }
    std::size_t open = 0, shared = 0;
    for (const auto& [key, count] : edges) {
        if (count > 1) ++shared;
        const auto reverse = edges.find((key << 32) | (key >> 32));
        if (reverse == edges.end() || reverse->second != count) ++open;
    }
    if (open > 0 || shared > 0) {
        error = std::format("the mesh is not a closed manifold surface ({} open edges, {} edges used by more than two "
                            "triangles or with inconsistent winding); fracture needs a watertight model",
                            open, shared);
        return false;
    }
    double volume = 0.0;
    for (const Tri& t : out.tris) {
        const glm::dvec3 &p0 = out.pos[out.attr_pos[t.v[0]]], &p1 = out.pos[out.attr_pos[t.v[1]]],
                         &p2 = out.pos[out.attr_pos[t.v[2]]];
        volume += glm::dot(p0, glm::cross(p1, p2)) / 6.0;
    }
    glm::dvec3 lo(std::numeric_limits<double>::infinity()), hi(-std::numeric_limits<double>::infinity());
    for (const glm::dvec3& p : out.pos) lo = glm::min(lo, p), hi = glm::max(hi, p);
    const glm::dvec3 ext = hi - lo;
    if (!(std::abs(volume) > 1e-9 * std::max(1e-30, ext.x * ext.y * ext.z)) || std::abs(volume) < 1e-15) {
        error = "the mesh encloses no volume (flat or degenerate)";
        return false;
    }
    if (volume < 0.0) {  // inside out: turn every triangle around
        for (Tri& t : out.tris) std::swap(t.v[1], t.v[2]);
        for (Vertex& v : out.attrs) v.normal = -v.normal;
        volume = -volume;
        result.flipped = true;
    }
    result.input_volume = static_cast<float>(volume);
    return true;
}

// Inside test by ray parity (a skewed direction avoids hitting edges exactly).
bool inside_mesh(const Piece& m, const glm::dvec3& p) {
    const glm::dvec3 dir = glm::normalize(glm::dvec3(0.8371, 0.4127, 0.3592));
    int hits = 0;
    for (const Tri& t : m.tris) {
        const glm::dvec3 &a = m.pos[m.attr_pos[t.v[0]]], &b = m.pos[m.attr_pos[t.v[1]]], &c = m.pos[m.attr_pos[t.v[2]]];
        const glm::dvec3 e1 = b - a, e2 = c - a;
        const glm::dvec3 h = glm::cross(dir, e2);
        const double det = glm::dot(e1, h);
        if (std::abs(det) < 1e-18) continue;
        const double inv = 1.0 / det;
        const glm::dvec3 sv = p - a;
        const double u = glm::dot(sv, h) * inv;
        if (u < 0.0 || u > 1.0) continue;
        const glm::dvec3 q = glm::cross(sv, e1);
        const double v = glm::dot(dir, q) * inv;
        if (v < 0.0 || u + v > 1.0) continue;
        if (glm::dot(e2, q) * inv > 0.0) ++hits;
    }
    return (hits & 1) != 0;
}

std::vector<glm::dvec3> make_sites(const Piece& m, const VoronoiParams& params, std::uint32_t& in_bounds) {
    glm::dvec3 lo(std::numeric_limits<double>::infinity()), hi(-std::numeric_limits<double>::infinity());
    for (const glm::dvec3& p : m.pos) lo = glm::min(lo, p), hi = glm::max(hi, p);
    const glm::dvec3 ext = hi - lo;
    const double diag = glm::length(ext);
    const double min_sep2 = (1e-4 * diag) * (1e-4 * diag);
    Rng rng(params.seed);
    std::vector<glm::dvec3> sites;
    sites.reserve(params.chunks);
    const std::uint32_t near_impact =
        params.has_impact ? static_cast<std::uint32_t>(std::lround(std::clamp(params.impact_share, 0.0f, 1.0f) *
                                                                   static_cast<float>(params.chunks)))
                          : 0u;
    const double radius = params.impact_radius > 0.0f ? params.impact_radius : 0.25 * diag;
    const glm::dvec3 impact(params.impact_point);
    auto distinct = [&](const glm::dvec3& p) {
        for (const glm::dvec3& s : sites) {
            const glm::dvec3 d = s - p;
            if (glm::dot(d, d) < min_sep2) return false;
        }
        return true;
    };
    for (std::uint32_t i = 0; i < params.chunks; ++i) {
        glm::dvec3 p(0.0);
        bool ok = false;
        for (int attempt = 0; attempt < 64 && !ok; ++attempt) {
            if (i < near_impact) {
                // Denser towards the point: radius * u^2 along a random direction.
                const double z = 2.0 * rng.uniform() - 1.0, phi = 6.283185307179586 * rng.uniform();
                const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
                const double u = rng.uniform();
                p = impact + glm::dvec3(r * std::cos(phi), r * std::sin(phi), z) * (radius * u * u);
            } else {
                p = lo + glm::dvec3(rng.uniform(), rng.uniform(), rng.uniform()) * ext;
            }
            ok = inside_mesh(m, p) && distinct(p);
        }
        if (!ok) {
            // Could not find a point inside (very thin model): any distinct point in the bounds.
            ++in_bounds;
            do {
                p = lo + glm::dvec3(rng.uniform(), rng.uniform(), rng.uniform()) * ext;
            } while (!distinct(p));
        }
        sites.push_back(p);
    }
    return sites;
}

const std::array<glm::dvec3, kMaxHullPoints>& hull_directions() {
    static const std::array<glm::dvec3, kMaxHullPoints> dirs = [] {
        std::array<glm::dvec3, kMaxHullPoints> d{};
        const double golden = 2.399963229728653;  // pi * (3 - sqrt(5))
        for (std::uint32_t i = 0; i < kMaxHullPoints; ++i) {
            const double z = 1.0 - 2.0 * (i + 0.5) / kMaxHullPoints;
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            d[i] = glm::dvec3(r * std::cos(golden * i), r * std::sin(golden * i), z);
        }
        return d;
    }();
    return dirs;
}

void make_chunk(const Piece& p, const glm::dvec3& site, std::uint32_t interior_material, Chunk& c) {
    c.site = glm::vec3(site);
    // Vertices: every attribute vertex used, position from the topology.
    c.vertices.resize(p.attrs.size());
    for (std::size_t i = 0; i < p.attrs.size(); ++i) {
        c.vertices[i] = p.attrs[i];
        c.vertices[i].position = glm::vec3(p.pos[p.attr_pos[i]]);
    }
    // Positions that round to the same float (cut points a hair apart) become one corner;
    // triangles that collapse then are dropped. Their neighbours pair up across them, so the
    // surface stays closed in float precision too.
    std::vector<std::uint32_t> canon(p.pos.size());
    {
        std::unordered_map<PosKey, std::uint32_t, PosKeyHash> seen;
        seen.reserve(p.pos.size());
        for (std::uint32_t i = 0; i < p.pos.size(); ++i) {
            canon[i] = seen.try_emplace(pos_key(glm::vec3(p.pos[i])), i).first->second;
        }
    }
    std::vector<std::uint32_t> order;
    order.reserve(p.tris.size());
    for (std::uint32_t t = 0; t < p.tris.size(); ++t) {
        const Tri& tri = p.tris[t];
        const std::uint32_t a = canon[p.attr_pos[tri.v[0]]], b = canon[p.attr_pos[tri.v[1]]],
                            d = canon[p.attr_pos[tri.v[2]]];
        if (a != b && b != d && d != a) order.push_back(t);
    }
    // Triangles grouped by material.
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return p.tris[a].material < p.tris[b].material; });
    c.indices.clear();
    c.submeshes.clear();
    c.interior_triangles = 0;
    c.indices.reserve(p.tris.size() * 3);
    for (std::uint32_t t : order) {
        const Tri& tri = p.tris[t];
        if (c.submeshes.empty() || c.submeshes.back().material != tri.material) {
            c.submeshes.push_back({tri.material, static_cast<std::uint32_t>(c.indices.size()), 0});
        }
        c.indices.insert(c.indices.end(), {tri.v[0], tri.v[1], tri.v[2]});
        c.submeshes.back().index_count += 3;
        if (tri.material == interior_material) ++c.interior_triangles;
    }
    // Volume and centre of volume (tetrahedra from the site, for precision).
    double volume = 0.0;
    glm::dvec3 moment(0.0);
    for (const Tri& t : p.tris) {
        const glm::dvec3 a = p.pos[p.attr_pos[t.v[0]]] - site, b = p.pos[p.attr_pos[t.v[1]]] - site,
                         d = p.pos[p.attr_pos[t.v[2]]] - site;
        const double v = glm::dot(a, glm::cross(b, d)) / 6.0;
        volume += v;
        moment += v * (a + b + d) * 0.25;
    }
    c.volume = static_cast<float>(volume);
    c.centroid = glm::vec3(volume != 0.0 ? site + moment / volume : site);
    glm::dvec3 lo(std::numeric_limits<double>::infinity()), hi(-std::numeric_limits<double>::infinity());
    for (const glm::dvec3& q : p.pos) lo = glm::min(lo, q), hi = glm::max(hi, q);
    c.bounds_min = glm::vec3(lo);
    c.bounds_max = glm::vec3(hi);
    // Hull points: the positions when few, else support points along fixed directions.
    c.hull_points.clear();
    if (p.pos.size() <= 64) {
        for (const glm::dvec3& q : p.pos) c.hull_points.push_back(glm::vec3(q));
    } else {
        std::vector<std::uint32_t> picked;
        picked.reserve(kMaxHullPoints);
        const glm::dvec3 centre(c.centroid);
        for (const glm::dvec3& dir : hull_directions()) {
            std::uint32_t best = 0;
            double best_d = -std::numeric_limits<double>::infinity();
            for (std::uint32_t i = 0; i < p.pos.size(); ++i) {
                const double d = glm::dot(p.pos[i] - centre, dir);
                if (d > best_d) best_d = d, best = i;
            }
            if (std::find(picked.begin(), picked.end(), best) == picked.end()) picked.push_back(best);
        }
        for (std::uint32_t i : picked) c.hull_points.push_back(glm::vec3(p.pos[i]));
    }
}

}  // namespace

bool voronoi(const SourceMesh& mesh, const VoronoiParams& params, Result& out, std::string& error) {
    out = Result{};
    Piece whole;
    if (!prepare(mesh, params, whole, out, error)) return false;
    std::uint32_t in_bounds = 0;
    const std::vector<glm::dvec3> sites = make_sites(whole, params, in_bounds);
    out.sites_in_bounds = in_bounds;

    const std::uint32_t n = static_cast<std::uint32_t>(sites.size());
    std::vector<Chunk> cells(n);
    std::vector<std::uint8_t> filled(n, 0);
    std::vector<std::uint32_t> open_loops(n, 0);
    auto build_cell = [&](std::uint32_t i) {
        const glm::dvec3 si = sites[i];
        // Neighbours nearest first: the first cuts shrink the piece fastest.
        std::vector<std::pair<double, std::uint32_t>> order;
        order.reserve(n - 1);
        for (std::uint32_t j = 0; j < n; ++j) {
            if (j != i) order.emplace_back(glm::length(sites[j] - si), j);
        }
        std::sort(order.begin(), order.end());
        Piece cur = whole, next;
        Scratch scratch;
        auto radius = [&] {
            double r = 0.0;
            for (const glm::dvec3& p : cur.pos) r = std::max(r, glm::length(p - si));
            return r;
        };
        double r = radius();
        for (const auto& [dist, j] : order) {
            // No vertex of the piece lies farther than r from the site, so a bisector farther than
            // r cannot cut it (nor can any later one: they are sorted).
            if (0.5 * dist > r) break;
            Plane pl;
            pl.n = (sites[j] - si) / dist;
            pl.c = glm::dot(pl.n, 0.5 * (si + sites[j]));
            const ClipResult res = clip(cur, pl, params.interior_material, params.interior_uv_scale, next, scratch);
            if (res == ClipResult::Unchanged) continue;
            if (res == ClipResult::Empty) {
                cur.clear();
                break;
            }
            std::swap(cur, next);
            r = radius();
        }
        open_loops[i] = scratch.open_loops;
        if (cur.tris.empty()) return;
        make_chunk(cur, si, params.interior_material, cells[i]);
        filled[i] = cells[i].volume > 1e-9 * out.input_volume ? 1 : 0;
    };
    if (params.parallel_for) {
        params.parallel_for(n, build_cell);
    } else {
        for (std::uint32_t i = 0; i < n; ++i) build_cell(i);
    }
    const std::uint32_t open = std::accumulate(open_loops.begin(), open_loops.end(), 0u);
    if (open > 0) {
        error = std::format("internal error: {} cut loops did not close", open);
        return false;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        if (filled[i]) out.chunks.push_back(std::move(cells[i]));
    }
    if (out.chunks.empty()) {
        error = "no chunk was produced";
        return false;
    }
    return true;
}

double mesh_volume(const std::vector<Vertex>& vertices, const std::vector<std::uint32_t>& indices) {
    double v = 0.0;
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        const glm::dvec3 a(vertices[indices[i]].position), b(vertices[indices[i + 1]].position),
            c(vertices[indices[i + 2]].position);
        v += glm::dot(a, glm::cross(b, c)) / 6.0;
    }
    return v;
}

std::uint32_t open_edge_count(const std::vector<Vertex>& vertices, const std::vector<std::uint32_t>& indices) {
    std::unordered_map<PosKey, std::uint32_t, PosKeyHash> welded;
    std::vector<std::uint32_t> id(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        id[i] = welded.try_emplace(pos_key(vertices[i].position), static_cast<std::uint32_t>(welded.size())).first->second;
    }
    std::unordered_map<std::uint64_t, std::int32_t> edges;
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t a = id[indices[i + static_cast<std::size_t>(k)]];
            const std::uint32_t b = id[indices[i + static_cast<std::size_t>((k + 1) % 3)]];
            if (a == b) continue;
            ++edges[directed_key(a, b)];
        }
    }
    std::uint32_t open = 0;
    for (const auto& [key, count] : edges) {
        const auto reverse = edges.find((key << 32) | (key >> 32));
        if (count != 1 || reverse == edges.end() || reverse->second != 1) ++open;
    }
    return open;
}

}  // namespace engine::fracture
