// Octahedral impostor view mapping (Phase 9c): a line-for-line mirror of rendering/Impostor.cpp,
// shared by the bake (impostor_bake.slang) and the draws (impostor.slang, vegetation_shadow.slang).
// Directions point from the model's centre toward the viewer, in model space (+Y up). Frame
// (i, j) of an N x N grid looks from decode((i, j) / (N - 1)). README "Impostors".
#pragma once

float impostorSignNotZero(float v) { return v >= 0.0 ? 1.0 : -1.0; }

float2 impostorEncode(float3 d, bool hemisphere)
{
    if (hemisphere) d.y = max(d.y, 0.0);
    float l1 = abs(d.x) + abs(d.y) + abs(d.z);
    if (l1 < 1e-20) return float2(0.5, 0.5);
    d /= l1;
    float2 p = d.xz;
    if (hemisphere) return float2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
    if (d.y < 0.0) p = float2((1.0 - abs(p.y)) * impostorSignNotZero(p.x), (1.0 - abs(p.x)) * impostorSignNotZero(p.y));
    return p * 0.5 + 0.5;
}

float3 impostorDecode(float2 uv, bool hemisphere)
{
    float2 q = uv * 2.0 - 1.0;
    if (hemisphere)
    {
        float2 p = float2((q.x + q.y) * 0.5, (q.x - q.y) * 0.5);
        float y = 1.0 - abs(p.x) - abs(p.y);
        return normalize(float3(p.x, y, p.y));
    }
    float2 p = q;
    float y = 1.0 - abs(p.x) - abs(p.y);
    if (y < 0.0) p = float2((1.0 - abs(q.y)) * impostorSignNotZero(q.x), (1.0 - abs(q.x)) * impostorSignNotZero(q.y));
    return normalize(float3(p.x, y, p.y));
}

float3 impostorFrameDirection(uint2 frame, uint frames, bool hemisphere)
{
    return impostorDecode(float2(frame) / float(max(frames, 2u) - 1u), hemisphere);
}

void impostorFrameBasis(float3 d, out float3 right, out float3 up)
{
    float3 ref = abs(d.y) > 0.999 ? float3(0.0, 0.0, -1.0) : float3(0.0, 1.0, 0.0);
    right = normalize(cross(ref, d));
    up = cross(d, right);
}

// The three frames around a view direction and their barycentric weights.
void impostorBlendFrames(float3 d, uint frames, bool hemisphere, out uint2 f0, out uint2 f1, out uint2 f2, out float3 w)
{
    float n = float(max(frames, 2u) - 1u);
    float2 g = impostorEncode(d, hemisphere) * n;
    float2 cell = clamp(floor(g), 0.0, n - 1.0);
    float2 f = saturate(g - cell);
    uint2 c = uint2(cell);
    f0 = c;
    f2 = c + uint2(1u, 1u);
    if (f.x > f.y)
    {
        f1 = c + uint2(1u, 0u);
        w = float3(1.0 - f.x, f.x - f.y, f.y);
    }
    else
    {
        f1 = c + uint2(0u, 1u);
        w = float3(1.0 - f.y, f.y - f.x, f.x);
    }
}

float2 impostorProjectToFrame(float3 p, float3 center, float radius, float3 d)
{
    float3 right, up;
    impostorFrameBasis(d, right, up);
    float3 q = p - center;
    return float2(dot(q, right), dot(q, up)) / radius;
}

float2 impostorAtlasUv(uint2 frame, float2 local, uint frames)
{
    float2 inFrame = float2(local.x * 0.5 + 0.5, 0.5 - local.y * 0.5);
    return (float2(frame) + inFrame) / float(frames);
}

// Octahedral encoding of a unit normal into [0, 1]^2 (baked normals; z-up variant of octEncode).
float2 impostorNormalEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(n.yx)) * float2(impostorSignNotZero(n.x), impostorSignNotZero(n.y));
    return p * 0.5 + 0.5;
}

float3 impostorNormalDecode(float2 e)
{
    float2 p = e * 2.0 - 1.0;
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * float2(impostorSignNotZero(n.x), impostorSignNotZero(n.y));
    return normalize(n);
}
