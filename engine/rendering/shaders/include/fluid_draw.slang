// Screen-space fluid: the draw uniforms and the particle as the render passes see it
// (fluid_splat.slang, fluid_composite.slang). README "Fluid".
#pragma once

struct FluidDraw
{
    float4 particle;    // x particle radius (m), y interpolation alpha, z frame dt (s), w thickness scale
    float4 absorption;  // rgb absorption per metre, w refraction strength
    float4 scatter;     // rgb light scattered back by the water, w foam amount
    float4 thickness;   // xy thickness target size, zw 1 / size
    float4 spray;       // x density under which a particle is spray, y droplet size (x radius), z depth splat size (x radius), w unused
    uint4 offsets;      // x particle array (float4 index into work), y capacity (particles per array)
};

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
