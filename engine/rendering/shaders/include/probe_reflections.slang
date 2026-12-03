// Light probes (Phase 10a; README "Light probes"): the local reflection probes' blend in the lit
// passes. Included after the shader declares `probeLighting` (ConstantBuffer<ProbeLightingData>),
// `reflectionProbes` (TextureCubeArray) and `linearClamp`: reading the uniform buffer in place
// instead of passing ~700 bytes by value keeps the forward shader's registers low.
#pragma once

#include "probe_common.slang"

// The specular environment at a surface: the local probes around it in blend order (each takes
// its influence of what the probes before it left), then the sky for the rest. `skySpecular` is
// the sky's prefiltered radiance for (R, roughness). `localWeight` returns how much the probes
// covered.
float3 blendReflectionProbes(float3 position, float3 R, float roughness, float3 skySpecular, out float localWeight)
{
    float remaining = 1.0;
    float3 sum = 0.0;
    uint count = min(probeLighting.reflection.x, kMaxReflectionProbes);
    float lod = roughness * float(max(probeLighting.reflection.y, 1u) - 1u);
    for (uint i = 0; i < count && remaining > 0.01; ++i)
    {
        ReflectionProbe p = probeLighting.probes[i];
        if (p.params.y == 0.0) continue;
        float w = reflectionInfluence(p, position);
        if (w <= 0.0) continue;
        float3 dir = R;
        if (p.params.x != 0.0)
        {
            // Box projection; rough lobes are wide, so the correction fades with roughness.
            dir = normalize(lerp(reflectionBoxProject(p, position, R), R, roughness * roughness));
        }
        float3 c = reflectionProbes.SampleLevel(linearClamp, float4(dir, p.capture.w), lod).rgb * p.boxMax.w;
        sum += c * (w * remaining);
        remaining *= 1.0 - w;
    }
    localWeight = 1.0 - remaining;
    return sum + skySpecular * remaining;
}
