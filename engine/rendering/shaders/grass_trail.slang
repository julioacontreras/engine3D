// Grass interaction (README "Vegetation", "Grass interaction"; rendering/GrassTrail.h): the push
// each blade gets from characters and moving bodies, on a texture around the camera. Last frame's
// texture is read at the same world point (the corner moved by whole texels), scaled toward zero
// (the blades stand up again), then each bender pushes the blades around it away from its centre;
// the stronger push wins. rg: the push direction times its strength (-1..1), x and z.
// Bindings: b0 GrassTrailData, t0 last frame's texture, u1 this frame's.

static const uint kMaxBenders = 16;

struct GrassTrailData
{
    float4 corner;   // xy this frame's corner (world x z), zw last frame's
    float4 params;   // x keep factor, y bender count, z texel size (m), w 1 = history valid
    float4 benders[kMaxBenders];  // xyz centre at the ground, w radius
};

[[vk::binding(0)]] ConstantBuffer<GrassTrailData> trail : register(b0);
[[vk::binding(16)]] Texture2D<float2> previous : register(t0);
[[vk::binding(49)]] RWTexture2D<float2> output : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint2 size;
    output.GetDimensions(size.x, size.y);
    if (any(id.xy >= size)) return;
    float texel = trail.params.z;
    float2 world = trail.corner.xy + (float2(id.xy) + 0.5) * texel;
    float2 push = float2(0.0, 0.0);
    if (trail.params.w > 0.5)
    {
        int2 src = int2(floor((world - trail.corner.zw) / texel));
        if (all(src >= int2(0, 0)) && all(src < int2(size)))
            push = previous.Load(int3(src, 0)) * trail.params.x;
    }
    uint count = uint(trail.params.y);
    for (uint i = 0; i < count; ++i)
    {
        float4 b = trail.benders[i];
        float2 d = world - b.xz;
        float dist = length(d);
        float reach = b.w * 1.6;
        if (dist >= reach) continue;
        float strength = saturate(1.0 - dist / reach);
        strength = strength * strength * (3.0 - 2.0 * strength);
        float2 dir = dist > 1e-3 ? d / dist : float2(0.0, 0.0);
        float2 p = dir * strength;
        if (dot(p, p) > dot(push, push)) push = p;
    }
    output[id.xy] = push;
}
