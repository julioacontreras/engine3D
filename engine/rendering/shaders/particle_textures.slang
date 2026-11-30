// Built-in particle textures, generated once at renderer init (README "Particles"), so
// effects work without any image file. Two texture arrays (RGBA8 linear):
//   flipbooks (1024^2): layer 0 smoke, layer 1 fire; 4 x 4 frames of 256^2, row by row.
//     Smoke: rgb = sprite-space normal (x right, y up, z toward the viewer) * 0.5 + 0.5,
//     a = density. Fire: rgb = flame color (white-hot core to deep red), a = coverage.
//     Both evolve smoothly over the 16 frames (fire loops; smoke thins out).
//   sprites (256^2): 0 soft circle, 1 spark, 2 rain streak, 3 snowflake, 4 magic glow,
//     5 magic star, 6 trail cross-section. rgb = white unless noted, a = mask.
// Mip chains are box-filtered by the renderer afterwards.
// Bindings: u0 output array (one dispatch per array; z = layer).

#include "include/common.slang"

[[vk::binding(48)]] RWTexture2DArray<float4> output : register(u0);

// ---- Noise ---------------------------------------------------------------------------------
float hash31(float3 p)
{
    p = frac(p * 0.3183099 + float3(0.71, 0.113, 0.419));
    p *= 17.0;
    return frac(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float valueNoise(float3 p)
{
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i), n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0)), n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1)), n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1)), n111 = hash31(i + float3(1, 1, 1));
    return lerp(lerp(lerp(n000, n100, u.x), lerp(n010, n110, u.x), u.y),
                lerp(lerp(n001, n101, u.x), lerp(n011, n111, u.x), u.y), u.z);
}

float fbm(float3 p, int octaves)
{
    float sum = 0.0, amp = 0.5, norm = 0.0;
    for (int i = 0; i < octaves; ++i)
    {
        sum += valueNoise(p) * amp;
        norm += amp;
        p = p * 2.03 + float3(1.7, 9.2, 3.1);
        amp *= 0.5;
    }
    return sum / norm;
}

// ---- Smoke ------------------------------------------------------------------------------------
// Density of a puff at q in [-1, 1]^2 for animation phase t in [0, 1).
float smokeDensity(float2 q, float t, float frameSeed)
{
    float3 p = float3(q * 1.6, frameSeed);
    // Domain warp: billowing lobes.
    float3 w = float3(fbm(p + float3(0.0, 0.0, t * 1.5), 4), fbm(p + float3(5.2, 1.3, t * 1.5), 4), 0.0);
    float n = fbm(float3(q * 2.2 + (w.xy - 0.5) * 1.4, frameSeed + t * 2.0), 5);
    float d = length(q * float2(1.0, 1.05));
    // The puff grows and thins out over the animation.
    float radius = lerp(0.62, 0.86, t);
    float edge = saturate(1.0 - d / radius);
    float shape = edge * edge * (3.0 - 2.0 * edge);
    float density = saturate(shape * (0.55 + 1.15 * n) - lerp(0.12, 0.42, t) * (1.0 - n));
    // Fade to zero before the frame border (no bleeding into neighbours, also in mips).
    float border = saturate((1.0 - max(abs(q.x), abs(q.y))) * 8.0);
    return density * border;
}

float4 smokeTexel(float2 frameUv, uint frame)
{
    float t = float(frame) / 16.0;
    float frameSeed = 3.7;  // one puff evolving (consecutive frames blend smoothly)
    float2 q = frameUv * 2.0 - 1.0;
    float e = 2.0 / 256.0;
    float c = smokeDensity(q, t, frameSeed);
    float dx = smokeDensity(q + float2(e, 0.0), t, frameSeed) - smokeDensity(q - float2(e, 0.0), t, frameSeed);
    float dy = smokeDensity(q + float2(0.0, e), t, frameSeed) - smokeDensity(q - float2(0.0, e), t, frameSeed);
    // Normal: the density's slope (y up in sprite space = -v) plus a spherical bulge.
    float2 sphere = q * 0.75;
    float3 n = normalize(float3(-dx / (2.0 * e) * 0.18 + sphere.x, dy / (2.0 * e) * 0.18 - sphere.y, 1.0));
    return float4(n * 0.5 + 0.5, saturate(c * 1.25));
}

// ---- Fire -------------------------------------------------------------------------------------
float3 fireRamp(float i)
{
    // Black body-ish: deep red -> orange -> yellow -> white.
    float3 c = float3(saturate(i * 2.2), saturate(i * 1.6 - 0.35), saturate(i * 2.0 - 1.25));
    return c * c;
}

float4 fireTexel(float2 frameUv, uint frame)
{
    // Looping phase: noise coordinates move on a circle over the 16 frames.
    float a = 2.0 * PI * float(frame) / 16.0;
    float2 loopCoord = float2(cos(a), sin(a)) * 0.6;
    float x = frameUv.x * 2.0 - 1.0;
    float y = 1.0 - frameUv.y;  // 0 at the bottom of the frame
    float rise = float(frame) / 16.0;
    float3 p = float3(x * 2.0, y * 2.4 - rise * 2.4, 0.0) + float3(loopCoord, 0.0);
    float n = fbm(p + float3(0.0, 0.0, loopCoord.y * 2.0), 5);
    float n2 = fbm(p * 2.3 + float3(4.1, 1.7, loopCoord.x * 2.0), 4);
    // Flame silhouette: wide at the base, a licking tip; noise bends it sideways.
    float bend = (n - 0.5) * 0.65 * y;
    float width = 0.7 * pow(saturate(1.0 - y), 0.75) * saturate(y * 3.0 + 0.55);
    float dx = abs(x + bend) / max(width, 1e-3);
    float body = saturate(1.0 - dx * dx);
    float height = saturate(1.0 - y * (0.9 + 0.5 * n2));
    float i = body * height;
    i = saturate(i * (0.75 + 0.9 * n2) - 0.1);
    float border = saturate((1.0 - max(abs(x), abs(frameUv.y * 2.0 - 1.0))) * 10.0);
    i *= border;
    float alpha = smoothstep(0.0, 0.55, i);
    return float4(fireRamp(i * 1.1), alpha);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void flipbookTextures(uint3 id : SV_DispatchThreadID)
{
    uint w, h, layers;
    output.GetDimensions(w, h, layers);
    if (id.x >= w || id.y >= h || id.z >= layers) return;
    uint frameSize = w / 4u;
    uint frame = (id.y / frameSize) * 4u + (id.x / frameSize);
    float2 uv = (float2(id.xy % frameSize) + 0.5) / float(frameSize);
    float4 c = id.z == 0u ? smokeTexel(uv, frame) : fireTexel(uv, frame);
    output[id] = c;
}

// ---- Sprites -------------------------------------------------------------------------------------
float4 spriteTexel(float2 uv, uint layer)
{
    float2 q = uv * 2.0 - 1.0;
    float d = length(q);
    float a = 0.0;
    switch (layer)
    {
    case 0u:  // soft circle
    {
        float e = saturate(1.0 - d * d);
        a = e * e;
        break;
    }
    case 1u:  // spark: hot core, soft falloff
        a = saturate(exp(-d * d * 10.0) + 0.35 * exp(-d * 4.0)) * saturate(1.0 - d);
        break;
    case 2u:  // rain streak: thin vertical line fading at both ends, denser at the bottom
    {
        float across = exp(-q.x * q.x * 60.0);
        float along = smoothstep(-1.0, -0.4, q.y) * smoothstep(1.0, 0.55, q.y);
        a = across * along * lerp(0.6, 1.0, saturate(q.y * 0.5 + 0.5));
        break;
    }
    case 3u:  // snowflake: soft six-armed star with a round core
    {
        float ang = atan2(q.y, q.x);
        float arms = pow(abs(cos(3.0 * ang)), 24.0) * saturate(1.0 - d * 1.05);
        float branch = pow(abs(cos(3.0 * ang + 0.5)), 40.0) * smoothstep(0.25, 0.45, d) * saturate(0.8 - d);
        a = saturate(arms * 0.7 + branch * 0.4 + exp(-d * d * 14.0) * 0.95) * saturate((1.0 - d) * 4.0);
        a = max(a, 0.35 * exp(-d * d * 5.0));
        break;
    }
    case 4u:  // magic glow: bright core, wide halo
        a = saturate(exp(-d * d * 18.0) + 0.45 * exp(-d * 3.5)) * saturate((1.0 - d) * 3.0);
        break;
    case 5u:  // magic star: four thin rays and a glow
    {
        float rays = exp(-abs(q.x) * 45.0) * exp(-abs(q.y) * 2.2) + exp(-abs(q.y) * 45.0) * exp(-abs(q.x) * 2.2);
        float2 r = float2(q.x + q.y, q.x - q.y) * 0.7071;
        float diag = exp(-abs(r.x) * 60.0) * exp(-abs(r.y) * 5.0) + exp(-abs(r.y) * 60.0) * exp(-abs(r.x) * 5.0);
        a = saturate(rays + 0.4 * diag + exp(-d * d * 25.0) + 0.2 * exp(-d * 4.0)) * saturate((1.0 - d) * 3.0);
        break;
    }
    default:  // trail cross-section: soft across v, constant along u
    {
        float e = saturate(1.0 - q.y * q.y);
        a = e * e * (0.6 + 0.4 * exp(-q.y * q.y * 20.0));
        break;
    }
    }
    return float4(1.0, 1.0, 1.0, saturate(a));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void spriteTextures(uint3 id : SV_DispatchThreadID)
{
    uint w, h, layers;
    output.GetDimensions(w, h, layers);
    if (id.x >= w || id.y >= h || id.z >= layers) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(float(w), float(h));
    output[id] = spriteTexel(uv, id.z);
}
