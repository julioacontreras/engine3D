// Screen-space fluid: the draw uniforms and the particle as the render passes see it
// (fluid_splat.slang, fluid_composite.slang). README "Fluid".
#pragma once

struct FluidDraw
{
    float4 particle;    // x particle radius (m), y interpolation alpha, z frame dt (s), w thickness scale
    float4 absorption;  // rgb absorption per metre, w refraction strength
    float4 scatter;     // rgb light scattered back by the water, w foam amount
    float4 thickness;   // xy thickness target size, zw 1 / size
    float4 spray;       // x density under which a particle is spray, y droplet size (x radius), z depth splat size (x radius),
                        // w anisotropic splat size (x radius x the axis scales)
    uint4 offsets;      // x particle array (float4 index into work), y capacity (particles per array), z anisotropy
                        // arrays (float4 index; fluid_simulate.slang writeAnisotropy), w flags (kFluidDraw*)
    float4 surface;     // the surface targets (depth, motion, smoothing): x internal pixels per surface pixel (1, or 2
                        // at half resolution), yz their size, w unused
};

static const uint kFluidDrawAnisotropic = 1u;   // ellipsoids from the neighbourhood (FluidLook::anisotropic)
static const uint kFluidDrawCullInterior = 2u;  // particles inside the water skip the depth and the shadow

struct FluidParticle
{
    float3 position;  // drawn position: between the last two steps
    float3 velocity;
    float foam;
    float density;
};

FluidParticle loadParticle(StructuredBuffer<float4> work, FluidDraw d, uint i)
{
    uint o = d.offsets.x + i;  // structure of arrays: x, v, p arrays of offsets.y float4 each
    float4 x = work[o];
    float4 v = work[o + d.offsets.y];
    float4 p = work[o + 2u * d.offsets.y];
    FluidParticle f;
    f.position = lerp(p.xyz, x.xyz, d.particle.y);
    f.velocity = v.xyz;
    f.foam = x.w;
    f.density = v.w;
    return f;
}

// The particle's ellipsoid (writeAnisotropy's output): world axes, scales (of the particle's
// draw radius) and the drawn centre's offset. `ellipsoid` false: draw a sphere.
struct FluidAniso
{
    float3 axis0, axis1, axis2;
    float3 scale;
    float3 offset;
    bool ellipsoid;
    bool interior;
};

// Inside the water (fluidFinish's anisotropy flags it; only with interior culling on): skipped by the
// depth and shadow splats. One load, before the particle's own, so the vertex shader of the many
// hidden particles ends early.
bool isInterior(StructuredBuffer<float4> work, FluidDraw d, uint i)
{
    return (d.offsets.w & kFluidDrawCullInterior) != 0u && work[d.offsets.z + i + 2u * d.offsets.y].w < 0.0;
}

FluidAniso loadAniso(StructuredBuffer<float4> work, FluidDraw d, uint i)
{
    uint o = d.offsets.z + i;
    float4 a0 = work[o];
    float4 a1 = work[o + d.offsets.y];
    float4 a2 = work[o + 2u * d.offsets.y];
    FluidAniso a;
    a.axis0 = a0.xyz;
    a.axis1 = a1.xyz;
    a.axis2 = cross(a0.xyz, a1.xyz);
    a.scale = float3(a0.w, a1.w, abs(a2.w));
    a.offset = a2.xyz;
    a.ellipsoid = a0.w > 0.0 && (d.offsets.w & kFluidDrawAnisotropic) != 0u;
    a.interior = a2.w < 0.0 && (d.offsets.w & kFluidDrawCullInterior) != 0u;
    return a;
}
