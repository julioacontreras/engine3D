// Screen-space fluid, first passes (Phase 9d; README "Fluid"): the particles as camera-facing
// sphere impostors.
//   fluidDepthVertex / fluidDepthFragment      the nearest sphere surface per pixel: linear view
//       depth (R32F) and the particle's screen motion (RG16F), with the pass's own depth buffer
//       (reverse Z) keeping the nearest; fragments behind the opaque scene are dropped
//   fluidThicknessVertex / fluidThicknessFragment   half resolution, additive: water thickness
//       along the view (R) and foam (G), from larger soft spheres
//   fluidShadowVertex / fluidShadowFragment    into a sun shadow cascade: discs facing the sun,
//       the size of the surface splat (b2 FluidShadowPass)
// Spray (particles flying free, density under FluidDraw.spray.x) is not part of the surface: the
// composite pass draws it as droplets.
//
// Bindings: b0 FrameData, b1 FluidDraw, b2 FluidShadowPass (shadow entry points); t0 scene depth
// (reverse Z); storage 8 work (particles).

#include "include/common.slang"
#include "include/fluid_common.slang"
#include "include/fluid_draw.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<FluidDraw> draw : register(b1);
[[vk::binding(16)]] Texture2D<float> sceneDepth : register(t0);
[[vk::binding(72)]] StructuredBuffer<float4> work : register(t8, space1);

struct SplatVSOutput
{
    float4 position : SV_Position;
    float3 center   : TEXCOORD0;  // view space
    float2 corner   : TEXCOORD1;  // across the quad in radii: x along the stretch, y across
    float  radius   : TEXCOORD2;  // m
    float2 motion   : TEXCOORD3;  // uv units, current -> previous
    float  foam     : TEXCOORD4;
    float  stretch  : TEXCOORD5;  // half-length of the capsule's segment, in radii
    float2 axis     : TEXCOORD6;  // unit stretch direction in the view plane
};

// Fast particles become capsules along their motion (in the view plane), reaching about half
// way to the next particle of their stream: jets and sheets draw as continuous water instead of
// a string of beads.
SplatVSOutput splatVertex(uint vertexId, uint instanceId, float scale)
{
    FluidParticle p = loadParticle(work, draw, instanceId);
    SplatVSOutput o;
    o.radius = draw.particle.x * scale;
    o.foam = p.foam;
    o.motion = 0.0;
    o.center = mul(frame.view, float4(p.position, 1.0)).xyz;
    float3 vv = mul(frame.view, float4(p.velocity, 0.0)).xyz;
    float vlen = length(vv.xy);
    o.axis = vlen > 1e-4 ? vv.xy / vlen : float2(1.0, 0.0);
    // Up to one particle radius (of the surface splat) at 1.5 m/s and faster.
    o.stretch = saturate((length(p.velocity) - 0.5) / 1.0) * saturate(vlen / max(length(vv), 1e-4)) *
                draw.particle.x / o.radius;
    float2 c = float2((vertexId & 1u) != 0u ? 1.0 : -1.0, (vertexId & 2u) != 0u ? 1.0 : -1.0);
    o.corner = float2(c.x * (1.0 + o.stretch), c.y) * 1.15;
    if (p.density < draw.spray.x)
    {
        o.position = float4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume: spray is drawn later
        return o;
    }
    float2 b = float2(-o.axis.y, o.axis.x);
    float2 offset = (o.axis * o.corner.x + b * o.corner.y) * o.radius;
    // Toward the camera by a radius so the front of the sphere is not clipped.
    float3 v = o.center + float3(offset, o.radius);
    o.position = mul(frame.proj, float4(v, 1.0));
    float4 current = mul(frame.unjitteredViewProj, float4(p.position, 1.0));
    float4 previous = mul(frame.prevUnjitteredViewProj, float4(p.position - p.velocity * draw.particle.z, 1.0));
    o.motion = motionVector(current, previous);
    return o;
}

// Distance from the capsule's axis in radii (squared), and the fragment's offset in the view
// plane (m).
float capsule(SplatVSOutput input, out float2 offset)
{
    float t = input.corner.x;
    float along = clamp(t, -input.stretch, input.stretch);
    float2 q = float2(t - along, input.corner.y);
    float2 b = float2(-input.axis.y, input.axis.x);
    offset = (input.axis * t + b * input.corner.y) * input.radius;
    return dot(q, q);
}

[shader("vertex")]
SplatVSOutput fluidDepthVertex(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    return splatVertex(vertexId, instanceId, draw.spray.z);
}

struct DepthOutput
{
    float viewDepth : SV_Target0;
    float2 motion   : SV_Target1;
    float depth     : SV_Depth;
};

[shader("fragment")]
DepthOutput fluidDepthFragment(SplatVSOutput input)
{
    float2 offset;
    float r2 = capsule(input, offset);
    if (r2 > 1.0) discard;
    // A sphere larger than the particle (spray.z x its radius) so neighbours overlap and the
    // lattice's valleys fill in, moved back so its crown stays where the particle's own sphere
    // would have it.
    float3 view = input.center + float3(offset, sqrt(1.0 - r2) * input.radius - (input.radius - draw.particle.x));
    float4 clip = mul(frame.proj, float4(view, 1.0));
    float deviceDepth = clip.z / clip.w;
    float scene = sceneDepth.Load(int3(int2(input.position.xy), 0));
    if (deviceDepth < scene) discard;  // reverse Z: behind the opaque scene
    DepthOutput o;
    o.viewDepth = -view.z;
    o.motion = input.motion;
    o.depth = deviceDepth;
    return o;
}

struct FluidShadowPass
{
    float4x4 lightViewProj;  // the cascade's
    float4 right;            // xyz world: unit vectors across the sun's view; w opacity (0..1)
    float4 up;               // w unused
    float4 back;             // xyz world: the direction light travels
};
[[vk::binding(2)]] ConstantBuffer<FluidShadowPass> shadowPass : register(b2);

struct FluidShadowVSOutput
{
    float4 position : SV_Position;
    float2 corner   : TEXCOORD0;  // across the disc in radii
};

[shader("vertex")]
FluidShadowVSOutput fluidShadowVertex(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    FluidParticle p = loadParticle(work, draw, instanceId);
    FluidShadowVSOutput o;
    o.corner = float2((vertexId & 1u) != 0u ? 1.0 : -1.0, (vertexId & 2u) != 0u ? 1.0 : -1.0);
    if (p.density < draw.spray.x)
    {
        o.position = float4(2.0, 2.0, 2.0, 1.0);  // spray casts no shadow
        return o;
    }
    float r = draw.particle.x * 1.25;  // neighbours (2 radii apart) still overlap in the sun's view
    // Back from the sun by a radius: the water's top does not shadow itself.
    float3 w = p.position + shadowPass.back.xyz * r +
               (shadowPass.right.xyz * o.corner.x + shadowPass.up.xyz * o.corner.y) * r;
    o.position = mul(shadowPass.lightViewProj, float4(w, 1.0));
    return o;
}

// Water lets most light through: the discs cover a fixed ordered pattern of the shadow map's
// texels (the same for every particle, so deep water is no darker than shallow), which the
// lit shaders' PCF averages into a partial shadow of about `opacity`.
[shader("fragment")]
void fluidShadowFragment(FluidShadowVSOutput input)
{
    if (dot(input.corner, input.corner) > 1.0) discard;
    static const float kBayer[16] = { 0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0 };
    uint2 t = uint2(input.position.xy) & 3u;
    if ((kBayer[t.y * 4u + t.x] + 0.5) / 16.0 >= shadowPass.right.w) discard;
}

[shader("vertex")]
SplatVSOutput fluidThicknessVertex(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    return splatVertex(vertexId, instanceId, 2.0);
}

[shader("fragment")]
float2 fluidThicknessFragment(SplatVSOutput input) : SV_Target0
{
    float2 offset;
    float r2 = capsule(input, offset);
    if (r2 > 1.0) discard;
    // The scene in front of this part of the sphere hides it (full-resolution depth at the
    // centre of the 2 x 2 block).
    float3 view = input.center + float3(offset, 0.0);
    float4 clip = mul(frame.proj, float4(view, 1.0));
    int2 full = clamp(int2(input.position.xy * 2.0), int2(0, 0), int2(frame.renderSize.xy) - 1);
    if (clip.z / clip.w < sceneDepth.Load(int3(full, 0))) discard;
    // A soft sphere: its chord, smoothed to zero at the edge. Each particle stands for a
    // spacing^3 of water: the larger splat's chord is scaled to keep the integral.
    float chord = 2.0 * sqrt(1.0 - r2) * input.radius * (1.0 - r2);
    // A capsule holds the same water as the sphere it was stretched from (its integral is
    // 1 + 1.875 x stretch times the sphere's).
    float t = chord * draw.particle.w / (1.0 + 1.875 * input.stretch);
    return float2(t, t * input.foam);
}
