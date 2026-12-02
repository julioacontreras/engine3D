// Vegetation shared by its draw and culling shaders (Phase 9c; README "Vegetation"): the
// scattered instances, the frame's vegetation uniforms (wind now and last frame, camera, grass
// settings), the per-layer data, the instance transform (yaw, then a tilt toward the ground
// normal), wind sway, and the dither of the mesh <-> impostor cross-fade.
//
// Bindings: b2 VegetationUniforms, b3 VegetationLayerData (draws; the culling binds its own),
// storage slot 8 instances, 9 visible entries.
#pragma once

#include "wind.slang"

// simulation/VegetationDesc.h vegetation::Instance (32 bytes).
struct VegetationInstance
{
    float4 positionScale;  // xyz world position of the model's origin, w uniform scale
    float4 extra;          // x yaw (radians), y tilt x, z tilt z (up = normalize(x, 1, z)), w seed (asuint)
};

struct VegetationUniforms
{
    float4 camera;      // xyz camera position, w time (s, wrapped every hour)
    float4 prevCamera;  // xyz last frame's camera, w last frame's time
    WindParams wind;
    WindParams prevWind;  // last frame's (motion vectors)
    float4 sun;         // xyz direction sunlight travels, w frame index (dither)
    float4 grass0;      // x density (blades / m^2), y height (m), z height variation, w width (m)
    float4 grass1;      // x distance (m), y bend, z sway, w tile size (m)
    float4 grass2;      // x cos(max slope), y min local height, z max local height, w bare below this local height
    float4 grass3;      // x blades per tile (LOD 0), y thin-out start (fraction of distance), z max tiles per band list, w surfaces mask
    float4 grassColor;  // rgb tint of the terrain's grass color
    float4 grassTip;    // rgb tint toward the tip
    float4 view;        // x pixels per metre at distance 1 (LOD), y 1 = cross-fade dither on, zw unused
};

// One layer (and one level) of the draws.
struct VegetationLayerData
{
    float4 bounds;     // model-space bounding sphere: xyz centre, w radius
    float4 shape;      // x model min y, y model height, z sway, w impostor bake radius
    float4 fade;       // x cross-fade start (m), y impostor only from here, z max distance (0 = none), w LOD threshold (px)
    float4 lodErrors;  // model-space simplification error of LOD 0..3
    uint4 info;        // x LOD count, y impostor frames (0 = none), z flags (1 shadows, 2 hemisphere), w level (4 = impostor)
    uint4 lists;       // x first instance, y instance count, z entries base, w entries per list (capacity)
};

[[vk::binding(2)]] ConstantBuffer<VegetationUniforms> veg : register(b2);
// The grass and the culling declare their own storage buffers (they include the terrain's).
#ifndef VEG_NO_INSTANCE_BUFFERS
[[vk::binding(72)]] StructuredBuffer<VegetationInstance> vegInstances : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> vegEntries : register(t9, space1);
#endif

static const uint kVegFlagShadows = 1u;
static const uint kVegFlagHemisphere = 2u;
static const uint kVegImpostorLevel = 4u;

float vegSeed(VegetationInstance i) { return float(asuint(i.extra.w) & 0xFFFFu) * (1.0 / 65535.0); }

// Model space -> world orientation: yaw about +Y, then the tilt that takes +Y to the up axis
// (Rodrigues with k = cross(+Y, up), unnormalized: |k| = sin, up.y = cos).
float3 vegRotate(float4 extra, float3 v)
{
    float s = sin(extra.x), c = cos(extra.x);
    float3 r = float3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
    float3 u = normalize(float3(extra.y, 1.0, extra.z));
    float3 k = float3(u.z, 0.0, -u.x);
    return r * u.y + cross(k, r) + k * (dot(k, r) / (1.0 + u.y));
}

float3 vegRotateInverse(float4 extra, float3 v)
{
    float3 u = normalize(float3(extra.y, 1.0, extra.z));
    float3 k = float3(-u.z, 0.0, u.x);
    float3 r = v * u.y + cross(k, v) + k * (dot(k, v) / (1.0 + u.y));
    float s = sin(extra.x), c = cos(extra.x);
    return float3(c * r.x - s * r.z, r.y, s * r.x + c * r.z);
}

// World centre of an instance's bounding sphere.
float3 vegCenter(VegetationInstance i, VegetationLayerData layer)
{
    return i.positionScale.xyz + vegRotate(i.extra, layer.bounds.xyz * i.positionScale.w);
}

// Wind displacement (world) of a point `height` metres above the instance's base, on an
// instance `treeHeight` metres tall. The whole plant bends downwind with the wind's drag
// (about speed^2), swaying with the gusts; `flutter` adds the fast motion of leaves.
float3 vegSway(WindParams w, float time, float3 root, float height, float treeHeight, float sway, float seed, float3 local,
               bool flutter)
{
    if (sway <= 0.0) return 0.0;
    float t = saturate(height / max(treeHeight, 0.01));
    float2 W = windAt(w, root + float3(0.0, treeHeight * 0.5, 0.0));
    float speed = length(W);
    if (speed < 1e-3) return 0.0;
    float2 dir = W / speed;
    // Stiffer for taller plants (a 20 m tree bends less, relative to its height, than a bush).
    float stiffness = 1.0 / (1.0 + treeHeight * 0.06);
    float bend = sway * stiffness * min(0.0028 * speed * speed + 0.012 * speed, 0.3);
    bend *= 1.0 + 0.22 * sin(time * (1.1 + 0.5 * seed) + seed * 6.2831) * saturate(speed / 6.0);
    float3 d = float3(dir.x, 0.0, dir.y) * (bend * treeHeight * t * t);
    d.y = -0.5 * bend * bend * treeHeight * t * t * t;
    if (flutter)
    {
        float phase = dot(local, float3(2.3, 1.7, 3.1)) + seed * 6.2831;
        float amp = sway * 0.03 * saturate(speed / 10.0) * t;
        d += float3(sin(time * 7.0 + phase), 0.5 * sin(time * 9.1 + phase * 1.3), cos(time * 6.3 + phase * 0.7)) * amp;
    }
    return d;
}

// Interleaved gradient noise (Jimenez 2014), shifted every frame: the cross-fade's dither,
// which TAA smooths into a blend. The mesh keeps the pixels below its share, the impostor the rest.
float vegDither(float2 pixel, float frame)
{
    float2 p = floor(pixel) + float2(5.588238, 5.588238) * fmod(frame, 16.0);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

// Share of the mesh in the cross-fade at distance d (1 = mesh only, 0 = impostor only).
float vegMeshShare(VegetationLayerData layer, float d)
{
    if (layer.info.y == 0u) return 1.0;
    return 1.0 - saturate((d - layer.fade.x) / max(layer.fade.y - layer.fade.x, 1e-3));
}
