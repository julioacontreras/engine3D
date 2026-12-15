#include <catch2/catch_test_macros.hpp>

#include "rendering/DebugOverlay.h"
#include "rendering/RenderQuality.h"

using namespace engine;

TEST_CASE("Render quality presets", "[rendering][quality]") {
    SECTION("names round-trip") {
        for (RenderQuality q : {RenderQuality::Low, RenderQuality::Medium, RenderQuality::High}) {
            REQUIRE(parse_render_quality(render_quality_name(q)) == q);
        }
        REQUIRE_FALSE(parse_render_quality("ultra").has_value());
    }

    SECTION("medium is the RenderSettings defaults") {
        RenderSettings s;
        apply_render_quality(s, RenderQuality::Low);
        apply_render_quality(s, RenderQuality::Medium);
        const RenderSettings d;
        REQUIRE(s.quality == 1);
        REQUIRE(s.taa_render_scale == d.taa_render_scale);
        REQUIRE(s.ssr == d.ssr);
        REQUIRE(s.contact_shadows == d.contact_shadows);
        REQUIRE(s.shadow_resolution == d.shadow_resolution);
        REQUIRE(s.vgeo_pixel_error == d.vgeo_pixel_error);
        REQUIRE(s.lod_bias == d.lod_bias);
        REQUIRE(s.lod_crossfade == d.lod_crossfade);
        REQUIRE(s.grass_shadow_scale == d.grass_shadow_scale);
        REQUIRE(s.local_shadow_lights == d.local_shadow_lights);
        REQUIRE(s.probe_budget_scale == d.probe_budget_scale);
        REQUIRE(s.fluid_resolution == d.fluid_resolution);
    }

    SECTION("levels order cost: low <= medium <= high") {
        RenderSettings low, medium, high;
        apply_render_quality(low, RenderQuality::Low);
        apply_render_quality(medium, RenderQuality::Medium);
        apply_render_quality(high, RenderQuality::High);
        REQUIRE(low.taa_render_scale <= medium.taa_render_scale);
        REQUIRE(low.shadow_resolution <= medium.shadow_resolution);
        REQUIRE(medium.shadow_resolution <= high.shadow_resolution);
        REQUIRE(low.vgeo_pixel_error >= medium.vgeo_pixel_error);
        REQUIRE(medium.vgeo_pixel_error >= high.vgeo_pixel_error);
        REQUIRE(low.lod_bias >= medium.lod_bias);
        REQUIRE(medium.lod_bias >= high.lod_bias);
        REQUIRE_FALSE(low.ssr);
        REQUIRE(high.ssr);
    }

    SECTION("other settings are left alone") {
        RenderSettings s;
        s.bloom = false;
        s.exposure_ev = 1.5f;
        s.shadow_distance = 123.0f;
        apply_render_quality(s, RenderQuality::High);
        REQUIRE_FALSE(s.bloom);
        REQUIRE(s.exposure_ev == 1.5f);
        REQUIRE(s.shadow_distance == 123.0f);
    }
}
