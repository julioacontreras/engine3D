// Volumetric clouds, step 4 (README "Volumetric clouds"): the accumulated clouds over the scene
// geometry, for clouds in front of mountains and buildings and for a camera above the cloud base
// looking down on the ground. Drawn after the opaque scene, the ocean and SSR, blended
// (One, SrcAlpha) onto the HDR color: color x transmittance + scattering.
// The march stops each ray at the farthest surface of its block of pixels, so a pixel whose own
// surface is nearer than the clouds of its block keeps its color (the fade over the last tenth
// of the distance hides the block edges). Sky pixels are left to the sky shader, which
// composites the clouds before its fog (sky_atmosphere.slang), except with an image sky
// (clouds.sky.w = 1), whose sky shader has no clouds: they are composited here.
// Bindings: b0 CloudData, t0 cloud history (rgb scattering, a transmittance), t1 this frame's
// cloud distance, t2 scene depth, s1 linear clamp.

#include "include/clouds_common.slang"

[[vk::binding(0)]] ConstantBuffer<CloudData> clouds : register(b0);
[[vk::binding(16)]] Texture2D<float4> cloudTexture : register(t0);
[[vk::binding(17)]] Texture2D<float> cloudDistance : register(t1);
[[vk::binding(18)]] Texture2D<float> sceneDepth : register(t2);
[[vk::binding(33)]] SamplerState linearClamp : register(s1);

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint id : SV_VertexID)
{
    VSOutput output;
    output.uv = float2(float((id << 1) & 2), float(id & 2));
    output.position = float4(output.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    float depth = sceneDepth.Load(int3(int2(input.position.xy), 0));
    float weight = 1.0;
    if (depth <= 0.0)
    {
        if (clouds.sky.w == 0.0) return float4(0.0, 0.0, 0.0, 1.0);
    }
    else
    {
        float4 p = mul(clouds.invViewProj, float4(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0, depth, 1.0));
        float surface = length(p.xyz / p.w - clouds.camera.xyz);
        float cloud = cloudDistance.SampleLevel(linearClamp, input.uv, 0);
        weight = saturate((surface - cloud) / max(surface * 0.1, 1.0));
        if (weight <= 0.0) return float4(0.0, 0.0, 0.0, 1.0);
    }
    float4 c = cloudTexture.SampleLevel(linearClamp, input.uv, 0);
    return float4(c.rgb * weight, lerp(1.0, c.a, weight));
}
