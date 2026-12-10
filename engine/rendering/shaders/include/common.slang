// Shared shader code: constants, BRDF terms, sampling, direction mappings, the frame
// uniform layout. Included (#include) by the PBR, sky and IBL shaders; not compiled on
// its own. Must match the C++ structs in rendering/ShaderTypes.h.
#pragma once

static const float PI = 3.14159265358979;
static const uint kMaxLights = 8;
static const uint kCascadeCount = 4;
static const uint kRainOcclusionSize = 48;  // cells per side (ShaderTypes.h)
static const float kMinRoughness = 0.045;  // avoids aliasing and fp16 overflow in D

// ---- Frame uniforms ---------------------------------------------------------------------
struct Light
{
    float4 positionRange;  // xyz world position, w range (0 = infinite)
    float4 color;          // rgb color * intensity
    float4 directionType;  // xyz direction the light travels (spot), w type: 0 point, 1 spot
    float4 spot;           // x cone scale, y cone offset (KHR_lights_punctual formula)
};

struct FrameData
{
    float4x4 view;
    float4x4 proj;              // jittered (TAA / temporal upscaling)
    float4x4 viewProj;          // jittered: rasterization
    float4x4 invViewProj;       // jittered
    float4x4 unjitteredViewProj;      // this frame without jitter: motion vectors
    float4x4 prevUnjitteredViewProj;  // previous frame without jitter: motion vectors
    float4 cameraPosition;      // xyz
    float4 sunDirection;        // xyz direction sunlight travels (normalized)
    float4 sunColor;            // rgb illuminance on a surface facing the sun
    float4x4 cascadeViewProj[kCascadeCount];
    float4 cascadeSplits;       // view-space far distance of each cascade
    float4 cascadeTexelSize;    // world-space size of one shadow map texel per cascade
    float4 shadowParams;        // x normal offset (texels), y cascade blend fraction, z map size, w enabled
    float4 iblParams;           // x diffuse+specular IBL scale, y prefiltered mip count - 1, z env intensity
    uint4 debug;                // x debug view, y cascade visualization, z light count
    float4 renderSize;          // internal resolution: xy pixels, zw 1 / pixels
    float4 jitter;              // xy this frame's projection jitter in NDC units, zw previous frame's
    float4 aoParams;            // x SSAO enabled, y strength (power), z AO texture width, w height
    float4 fogParams;           // x volumetric fog on, y first slice depth (m), z last (m), w 1 / log(z / y)
    float4 fogGrid;             // xyz froxel grid size, w unused
    float4 ssrParams;           // x SSR on (forward writes the SSR inputs), y contact shadows on, zw unused
    float4 cloudShadow;         // xy cloud shadow map corner (world x z), z 1 / extent (m), w strength (0 = off)
    float4 cloudShadow2;        // x the map's plane height (m), y transmittance outside the map, zw unused
    float4 weather;             // x wetness, y snow cover, z lightning flash, w clouds drawn in the sky (0/1)
    Light lights[kMaxLights];
    float4 grassTrail;          // xy corner (world x z), z 1 / extent, w 1 = on (grass.slang grassTrailPush)
    float4 rainOcclusion;       // xy grid corner (world x z), z 1 / cell size (0 = off), w heights' base (m)
    uint4 rainHeights[kRainOcclusionSize * kRainOcclusionSize / 8];  // half floats, 2 per uint, -inf = open
};


// Screen-space motion from the current to the previous frame's position, in UV units
// (x right, y down), from unjittered clip positions: previous uv = uv + motion.
float2 motionVector(float4 currentClip, float4 previousClip)
{
    float2 current = currentClip.xy / currentClip.w;
    float2 previous = previousClip.xy / previousClip.w;
    return (previous - current) * float2(0.5, -0.5);
}

// Luminance of linear Rec.709 color.
float luminance(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// ---- BRDF -------------------------------------------------------------------------------
float D_GGX(float NoH, float a)
{
    float a2 = a * a;
    float f = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / (PI * f * f);
}

// Height-correlated Smith visibility V = G / (4 NoL NoV) (Heitz 2014).
float V_SmithGGXCorrelated(float NoV, float NoL, float a)
{
    float a2 = a * a;
    float ggxV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float ggxL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-6);
}

float3 F_Schlick(float3 f0, float VoH)
{
    float f = pow(1.0 - VoH, 5.0);
    return f0 + (1.0 - f0) * f;
}

// ---- Sampling ------------------------------------------------------------------------------
float radicalInverse(uint bits)
{
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 hammersley(uint i, uint n)
{
    return float2(float(i) / float(n), radicalInverse(i));
}

// Orthonormal basis around n (Duff et al. 2017).
void basis(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// GGX half vector around +Z for roughness alpha a.
float3 importanceSampleGGX(float2 u, float a)
{
    float phi = 2.0 * PI * u.x;
    float cosTheta = sqrt((1.0 - u.y) / (1.0 + (a * a - 1.0) * u.y));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    return float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

float3 importanceSampleCosine(float2 u)
{
    float phi = 2.0 * PI * u.x;
    float cosTheta = sqrt(1.0 - u.y);
    float sinTheta = sqrt(u.y);
    return float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

// ---- Direction mappings -----------------------------------------------------------------------
// Cube face texel -> direction, faces +X, -X, +Y, -Y, +Z, -Z, with the face orientation
// used by Metal, Vulkan and D3D. uv in [0, 1], v down.
float3 cubeDirection(uint face, float2 uv)
{
    float2 p = uv * 2.0 - 1.0;
    float3 d;
    switch (face)
    {
    case 0: d = float3(1.0, -p.y, -p.x); break;
    case 1: d = float3(-1.0, -p.y, p.x); break;
    case 2: d = float3(p.x, 1.0, p.y); break;
    case 3: d = float3(p.x, -1.0, -p.y); break;
    case 4: d = float3(p.x, -p.y, 1.0); break;
    default: d = float3(-p.x, -p.y, -1.0); break;
    }
    return normalize(d);
}

// Equirectangular (latitude-longitude) mapping, shared with the CPU sun extraction in
// rendering/Environment.cpp: u = 0.5 looks toward -Z, u = 0.75 toward +X, v = 0 is +Y.
float2 directionToEquirect(float3 d)
{
    float u = atan2(d.x, -d.z) / (2.0 * PI) + 0.5;
    float v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return float2(u, v);
}

// Fullscreen triangle: vertex id 0..2 -> clip position (depth z) and uv (top-left 0,0).
void fullscreenTriangle(uint id, float z, out float4 position, out float2 uv)
{
    uv = float2(float((id << 1) & 2), float(id & 2));
    position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), z, 1.0);
}
