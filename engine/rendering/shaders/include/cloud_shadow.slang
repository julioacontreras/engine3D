// Shadows of the cloud layer (README "Volumetric clouds"): the sun's transmittance through the
// clouds at a world point, from the cloud shadow map (clouds_shadow.slang). The map stores
// points of a horizontal plane in the middle of the layer; a point looks it up where its ray
// toward the sun crosses that plane. Outside the map the layer's mean transmittance applies.
// Requires include/common.slang (FrameData: cloudShadow, cloudShadow2).
#pragma once

float cloudShadow(FrameData frame, Texture2D<float> map, SamplerState s, float3 p)
{
    if (frame.cloudShadow.w == 0.0) return 1.0;
    float3 toSun = -frame.sunDirection.xyz;
    float sy = max(toSun.y, 0.08);
    float2 q = p.xz + toSun.xz * ((frame.cloudShadow2.x - p.y) / sy);
    float2 uv = (q - frame.cloudShadow.xy) * frame.cloudShadow.z;
    float T = map.SampleLevel(s, uv, 0);
    // Fade to the mean over the outer 10% of the map.
    float2 e = min(uv, 1.0 - uv);
    float inside = saturate(min(e.x, e.y) * 10.0);
    T = lerp(frame.cloudShadow2.y, T, inside);
    return lerp(1.0, T, frame.cloudShadow.w);
}
