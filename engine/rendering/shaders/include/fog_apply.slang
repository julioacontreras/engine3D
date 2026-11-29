// Applying the integrated volumetric fog (fog_integrate.slang) to a surface or the sky.
// The integrated volume holds, per froxel, the in-scattered radiance (rgb) and the
// transmittance (a) from the camera to the far boundary of that depth slice. Slices are
// spaced exponentially in view depth between fogParams.y and fogParams.z. Requires
// include/common.slang (FrameData).
#pragma once

// Volume texture z coordinate of a view depth: the value at slice boundary k sits at texel k.
float fogSliceCoordinate(FrameData frame, float viewDepth)
{
    float w = log(max(viewDepth, frame.fogParams.y) / frame.fogParams.y) * frame.fogParams.w;
    return saturate(w) - 0.5 / frame.fogGrid.z;
}

float3 applyFog(FrameData frame, Texture3D<float4> volume, SamplerState s, float2 pixel, float viewDepth, float3 color)
{
    if (frame.fogParams.x == 0.0) return color;
    float3 uvw = float3(pixel * frame.renderSize.zw, fogSliceCoordinate(frame, viewDepth));
    float4 fog = volume.SampleLevel(s, uvw, 0);
    return color * fog.a + fog.rgb;
}

float3 applyFogAtInfinity(FrameData frame, Texture3D<float4> volume, SamplerState s, float2 pixel, float3 color)
{
    if (frame.fogParams.x == 0.0) return color;
    float3 uvw = float3(pixel * frame.renderSize.zw, 1.0 - 0.5 / frame.fogGrid.z);
    float4 fog = volume.SampleLevel(s, uvw, 0);
    return color * fog.a + fog.rgb;
}
