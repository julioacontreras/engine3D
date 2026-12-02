// Procedural sky background (the scene's sky is the atmosphere): a fullscreen triangle at
// the far plane, like sky.slang, reading the per-frame sky-view LUT plus the sun disk,
// optionally blended with an HDRI. Volumetric fog in front of the sky is applied by the
// same function the forward pass uses (fogAtInfinity).
// The volumetric clouds (README "Volumetric clouds") are composited over the sky before the
// fog: their reduced-resolution accumulated result, upsampled bilinearly.
// Bindings: b0 FrameData, b1 AtmosphereData, t0 sky-view LUT, t1 transmittance LUT,
// t2 HDRI environment cube, t3 integrated fog volume, t4 clouds (rgb scattering, a
// transmittance), s0 linear clamp.

#include "include/common.slang"
#include "include/atmosphere.slang"
#include "include/fog_apply.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<AtmosphereData> atmosphere : register(b1);
[[vk::binding(16)]] Texture2D<float4> skyViewLut : register(t0);
[[vk::binding(17)]] Texture2D<float4> transmittanceLut : register(t1);
[[vk::binding(18)]] TextureCube hdri : register(t2);
[[vk::binding(19)]] Texture3D<float4> fogVolume : register(t3);
[[vk::binding(20)]] Texture2D<float4> cloudTexture : register(t4);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);

struct VSOutput
{
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint id : SV_VertexID)
{
    VSOutput output;
    float2 uv;
    fullscreenTriangle(id, 0.0, output.position, uv);
    output.ndc = output.position.xy;
    return output;
}

struct SkyOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

SkyOutput shadeSky(VSOutput input)
{
    float4 world = mul(frame.invViewProj, float4(input.ndc, 1.0, 1.0));
    float3 dir = normalize(world.xyz / world.w - frame.cameraPosition.xyz);
    float3 color = skyFromLut(atmosphere, skyViewLut, linearClamp, dir);
    color += sunDisk(atmosphere, transmittanceLut, linearClamp, dir);
    if (atmosphere.hdri.x > 0.0)
        color = lerp(color, hdri.SampleLevel(linearClamp, dir, 0).rgb * atmosphere.hdri.y, atmosphere.hdri.x);
    if (frame.weather.w != 0.0)
    {
        float4 c = cloudTexture.SampleLevel(linearClamp, input.position.xy * frame.renderSize.zw, 0);
        color = color * c.a + c.rgb;
    }
    color *= atmosphere.hdri.z;
    color = applyFogAtInfinity(frame, fogVolume, linearClamp, input.position.xy, color);
    SkyOutput output;
    output.color = float4(color, 1.0);
    output.motion = motionVector(mul(frame.unjitteredViewProj, float4(dir, 0.0)),
                                 mul(frame.prevUnjitteredViewProj, float4(dir, 0.0)));
    return output;
}

[shader("fragment")]
SkyOutput fragmentMain(VSOutput input)
{
    return shadeSky(input);
}

struct SkySsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
SkySsrOutput fragmentMainSsr(VSOutput input)
{
    SkyOutput s = shadeSky(input);
    SkySsrOutput output;
    output.color = s.color;
    output.motion = s.motion;
    output.normal = float2(0.5, 0.5);
    output.reflection = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}
