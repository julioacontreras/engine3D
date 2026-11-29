// Shared by the screen-space reflection passes (ssr_*.slang). Requires include/common.slang.
#pragma once

struct SsrParams
{
    float4 size;      // xy trace resolution (half of internal), zw 1 / size
    float4 params;    // x max roughness, y thickness (m), z max distance (m), w intensity
    float4 frame;     // x frame index, y history valid, z near plane (m), w history weight
    float4 hiz;       // x Hi-Z mip count, y max iterations, zw full-resolution size
};

float3 octDecode(float2 e)
{
    e = e * 2.0 - 1.0;
    float3 n = float3(e.xy, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, -t, t);
    return normalize(n);
}

// Positive view distance from reverse-Z device depth (infinite far plane: z = near / d).
float linearDepth(float deviceDepth, float near)
{
    return near / max(deviceDepth, 1e-7);
}

// Interleaved gradient noise (Jimenez 2014), animated per frame.
float ign(float2 pixel, float frameIndex)
{
    pixel += 5.588238 * fmod(frameIndex, 64.0);
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}
