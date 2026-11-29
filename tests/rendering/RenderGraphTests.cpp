#include <catch2/catch_test_macros.hpp>

#include <vector>

#include "rendering/RenderGraph.h"

using namespace engine;
using S = rhi::ResourceState;

namespace {

rhi::TextureDesc tex(std::uint32_t w, std::uint32_t h) {
    rhi::TextureDesc d;
    d.width = w;
    d.height = h;
    d.format = rhi::Format::RGBA16Float;
    d.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
    return d;
}

// Plan only (no device): 8 bytes per texel, 256-byte alignment.
RenderGraph::CompileOptions plan_options(bool alias = true) {
    RenderGraph::CompileOptions o;
    o.alias_memory = alias;
    o.create_resources = false;
    o.requirements = [](const rhi::TextureDesc& d) {
        return rhi::MemoryRequirements{std::uint64_t{d.width} * d.height * 8, 256};
    };
    return o;
}

bool ranges_overlap(const RenderGraph& g, RenderGraph::ResourceId a, RenderGraph::ResourceId b) {
    return g.heap_offset(a) < g.heap_offset(b) + g.resource_size(b) &&
           g.heap_offset(b) < g.heap_offset(a) + g.resource_size(a);
}

}  // namespace

TEST_CASE("render graph: barriers follow each resource's state from pass to pass", "[render_graph]") {
    RenderGraph g;
    g.reset(nullptr);
    const auto depth = g.create_texture("depth", tex(64, 64));
    const auto color = g.create_texture("color", tex(64, 64));
    const auto out = g.import_texture("swapchain", S::Undefined, S::Present);
    const auto prepass = g.add_pass("prepass", {});
    g.write(prepass, depth, S::DepthWrite);
    const auto forward = g.add_pass("forward", {});
    g.read(forward, depth, S::DepthRead);
    g.write(forward, color, S::RenderTarget);
    const auto tonemap = g.add_pass("tonemap", {});
    g.read(tonemap, color, S::ShaderRead);
    g.write(tonemap, out, S::RenderTarget);
    REQUIRE(g.compile(plan_options()));

    auto b = g.barriers_before(prepass);
    REQUIRE(b.size() == 1);
    CHECK((b[0].resource == depth && b[0].before == S::Undefined && b[0].after == S::DepthWrite));
    b = g.barriers_before(forward);
    REQUIRE(b.size() == 2);
    CHECK((b[0].resource == depth && b[0].before == S::DepthWrite && b[0].after == S::DepthRead));
    CHECK((b[1].resource == color && b[1].before == S::Undefined && b[1].after == S::RenderTarget));
    b = g.barriers_before(tonemap);
    REQUIRE(b.size() == 2);
    CHECK((b[0].resource == color && b[0].before == S::RenderTarget && b[0].after == S::ShaderRead));
    CHECK((b[1].resource == out && b[1].before == S::Undefined && b[1].after == S::RenderTarget));
    // Imported texture ends in its declared final state.
    REQUIRE(g.final_barriers().size() == 1);
    CHECK((g.final_barriers()[0].resource == out && g.final_barriers()[0].after == S::Present));
}

TEST_CASE("render graph: storage writes after storage writes get a barrier", "[render_graph]") {
    RenderGraph g;
    g.reset(nullptr);
    const auto volume = g.create_texture("volume", tex(16, 16));
    const auto out = g.import_texture("out", S::ShaderRead, S::ShaderRead);
    const auto a = g.add_pass("inject", {});
    g.write(a, volume, S::ShaderWrite);
    const auto b = g.add_pass("accumulate", {});
    g.write(b, volume, S::ShaderWrite);
    const auto c = g.add_pass("consume", {});
    g.read(c, volume, S::ShaderRead);
    g.write(c, out, S::ShaderWrite);
    REQUIRE(g.compile(plan_options()));
    const auto barriers = g.barriers_before(b);
    REQUIRE(barriers.size() == 1);
    CHECK((barriers[0].before == S::ShaderWrite && barriers[0].after == S::ShaderWrite));
    // "out" went ShaderRead -> ShaderWrite and must return to ShaderRead.
    REQUIRE(g.final_barriers().size() == 1);
    CHECK((g.final_barriers()[0].before == S::ShaderWrite && g.final_barriers()[0].after == S::ShaderRead));
}

TEST_CASE("render graph: passes whose results are unused are culled", "[render_graph]") {
    RenderGraph g;
    g.reset(nullptr);
    const auto used = g.create_texture("used", tex(8, 8));
    const auto unused = g.create_texture("unused", tex(8, 8));
    const auto out = g.import_texture("out", S::Undefined, S::Undefined);
    const auto p0 = g.add_pass("produce used", {});
    g.write(p0, used, S::RenderTarget);
    const auto p1 = g.add_pass("produce unused", {});
    g.write(p1, unused, S::RenderTarget);
    const auto p2 = g.add_pass("present", {});
    g.read(p2, used, S::ShaderRead);
    g.write(p2, out, S::RenderTarget);
    const auto p3 = g.add_pass("side effect", {}, true);
    REQUIRE(g.compile(plan_options()));
    CHECK_FALSE(g.culled(p0));
    CHECK(g.culled(p1));
    CHECK_FALSE(g.culled(p2));
    CHECK_FALSE(g.culled(p3));
    CHECK(g.barriers_before(p1).empty());
    CHECK(g.first_use(unused) < 0);  // never allocated
}

TEST_CASE("render graph: transients with disjoint lifetimes share memory", "[render_graph]") {
    RenderGraph g;
    g.reset(nullptr);
    // a -> b -> c -> d chain: a and c (and b and d) are never alive at the same time.
    const auto a = g.create_texture("a", tex(256, 256));
    const auto b = g.create_texture("b", tex(256, 256));
    const auto c = g.create_texture("c", tex(256, 256));
    const auto d = g.create_texture("d", tex(128, 128));
    const auto out = g.import_texture("out", S::Undefined, S::Undefined);
    auto p = g.add_pass("a", {});
    g.write(p, a, S::RenderTarget);
    p = g.add_pass("b", {});
    g.read(p, a, S::ShaderRead);
    g.write(p, b, S::RenderTarget);
    p = g.add_pass("c", {});
    g.read(p, b, S::ShaderRead);
    g.write(p, c, S::RenderTarget);
    p = g.add_pass("d", {});
    g.read(p, c, S::ShaderRead);
    g.write(p, d, S::RenderTarget);
    p = g.add_pass("out", {});
    g.read(p, d, S::ShaderRead);
    g.write(p, out, S::RenderTarget);
    REQUIRE(g.compile(plan_options()));

    const std::uint64_t big = 256 * 256 * 8;
    CHECK(g.unaliased_bytes() == 3 * big + big / 4);
    CHECK(g.transient_bytes() == 2 * big);  // two live at a time
    // Resources alive at the same time never overlap in memory.
    const std::vector<RenderGraph::ResourceId> ids{a, b, c, d};
    for (auto x : ids) {
        for (auto y : ids) {
            if (x == y) continue;
            const bool alive_together = g.first_use(x) <= g.last_use(y) && g.first_use(y) <= g.last_use(x);
            if (alive_together) CHECK_FALSE(ranges_overlap(g, x, y));
        }
    }
    CHECK(ranges_overlap(g, a, c));  // reused
    // Each aliased texture starts from Undefined at its first use.
    for (auto x : ids) {
        bool found = false;
        for (RenderGraph::PassId i = 0; i < g.pass_count(); ++i) {
            for (const auto& br : g.barriers_before(i)) {
                if (br.resource == x && !found) {
                    CHECK(br.before == S::Undefined);
                    found = true;
                }
            }
        }
        CHECK(found);
    }

    // Without aliasing, every transient gets its own memory.
    REQUIRE(g.compile(plan_options(false)));
    CHECK(g.transient_bytes() == g.unaliased_bytes());
}

TEST_CASE("render graph: views extend the lifetime of their texture and keep their own state", "[render_graph]") {
    RenderGraph g;
    g.reset(nullptr);
    rhi::TextureDesc chain = tex(64, 64);
    chain.mip_levels = 2;
    const auto parent = g.create_texture("chain", chain);
    rhi::TextureViewDesc v;
    const auto mip0 = g.create_view("mip 0", parent, v);
    v.base_mip = 1;
    const auto mip1 = g.create_view("mip 1", parent, v);
    const auto other = g.create_texture("other", tex(64, 64));
    const auto out = g.import_texture("out", S::Undefined, S::Undefined);
    auto p0 = g.add_pass("down 0", {});
    g.write(p0, mip0, S::RenderTarget);
    auto p1 = g.add_pass("down 1", {});
    g.read(p1, mip0, S::ShaderRead);
    g.write(p1, mip1, S::RenderTarget);
    auto p2 = g.add_pass("up 0", {});
    g.read(p2, mip1, S::ShaderRead);
    g.write(p2, mip0, S::RenderTarget);
    auto p3 = g.add_pass("other", {});
    g.write(p3, other, S::RenderTarget);
    auto p4 = g.add_pass("out", {});
    g.read(p4, mip0, S::ShaderRead);
    g.read(p4, other, S::ShaderRead);
    g.write(p4, out, S::RenderTarget);
    REQUIRE(g.compile(plan_options()));
    CHECK(g.first_use(parent) == 0);
    CHECK(g.last_use(parent) == 4);
    CHECK_FALSE(ranges_overlap(g, parent, other));  // both alive in pass 4
    const auto b = g.barriers_before(p2);
    REQUIRE(b.size() == 2);
    CHECK((b[0].resource == mip1 && b[0].before == S::RenderTarget && b[0].after == S::ShaderRead));
    CHECK((b[1].resource == mip0 && b[1].before == S::ShaderRead && b[1].after == S::RenderTarget));
}

TEST_CASE("render graph: one resource in two states in a pass is an error", "[render_graph]") {
    RenderGraph g;
    g.reset(nullptr);
    const auto t = g.create_texture("t", tex(8, 8));
    const auto p = g.add_pass("bad", {}, true);
    g.write(p, t, S::RenderTarget);
    g.read(p, t, S::ShaderRead);
    CHECK_FALSE(g.compile(plan_options()));
}
