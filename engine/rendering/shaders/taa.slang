// Temporal anti-aliasing, at the internal resolution or upsampling from it (TAAU: the
// output and its history at the output resolution, `output` != `size`). Inputs: this
// frame's jittered HDR color, the previous resolved frame (history), motion vectors and
// depth. MetalFX or FSR replace it with the temporal upscaler mode.
//
// Upsampling: each output pixel is reconstructed from the 3x3 input samples around it,
// weighted by their distance in output pixels (the jittered sample positions cover the
// output pixels over the jitter cycle); the current frame's weight is scaled by how close
// the nearest sample is, so the history fills in between samples. At native resolution
// every step reduces to the plain TAA below.
//
// 1. Current color: the 3x3 neighbourhood resampled at the pixel center with a
//    Blackman-Harris-like kernel around the jittered sample positions (removes the jitter
//    instead of letting it show as a sub-pixel wobble).
// 2. Motion: taken from the nearest-depth texel of the 3x3 neighbourhood (dilation), so
//    edges of foreground objects carry their own motion instead of the background's.
// 3. History: sampled at the reprojected position with a 5-tap Catmull-Rom filter
//    (sharper than bilinear; repeated bilinear resampling would blur the image over time).
// 4. Rejection: the history is clipped toward the neighbourhood mean, to the intersection
//    of the min/max box and the variance box (mean +- gamma * sigma, Salvi 2016), in YCoCg.
// 5. Blend: exponential moving average; the current frame's weight rises with motion
//    (fewer resampling generations) and when the history was clipped far (disocclusion).
//    An anti-flicker term lowers it where the current luminance jumps within the
//    neighbourhood's range, which is what thin sub-pixel geometry (chains, foliage) does
//    from one jitter position to the next.
// All filtering happens on exposure-scaled colors compressed by 1 / (1 + luma) (Karis
// 2014), so single bright samples do not dominate and the history is invertible.
//
// 6. Particles (no motion vectors) write a reactive mask (t4, particle_render.slang): where
//    it is set the current frame's weight rises to it, so fast particles (rain, sparks) do not
//    leave history trails.
//
// Bindings: b0 TaaParams, t0 current color, t1 history, t2 motion, t3 depth, t4 particle
// reactive mask (black when there are no particles), s0 linear clamp; storage t8 automatic
// exposure state.

#include "include/common.slang"

struct TaaParams
{
    float4 jitter;  // xy jitter in pixels (x right, y down), z history valid, w min current weight
    float4 size;    // xy render size, zw reciprocal
    float4 params;  // x max current weight, y clip gamma, z anti-flicker strength, w exposure
    float4 output;  // xy output (and history) size, zw reciprocal
    float4 exposure;  // x automatic exposure (1: multiply params.w by 2^state.x)
};

[[vk::binding(0)]] ConstantBuffer<TaaParams> params : register(b0);
[[vk::binding(16)]] Texture2D currentColor : register(t0);
[[vk::binding(17)]] Texture2D historyColor : register(t1);
[[vk::binding(18)]] Texture2D<float2> motionTexture : register(t2);
[[vk::binding(19)]] Texture2D<float> depthTexture : register(t3);
[[vk::binding(20)]] Texture2D<float> reactiveTexture : register(t4);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
// Automatic exposure state (README "Automatic exposure"): last frame's adaptation (this frame's
// is computed after the resolve); x = adaptation EV.
[[vk::binding(72)]] StructuredBuffer<float4> exposureState : register(t8, space1);

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint id : SV_VertexID)
{
    VSOutput output;
    fullscreenTriangle(id, 0.0, output.position, output.uv);
    return output;
}

float3 rgbToYCoCg(float3 c)
{
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 yCoCgToRgb(float3 c)
{
    float t = c.x - c.z;
    return float3(t + c.y, c.x + c.z, t - c.y);
}

float taaExposure()
{
    return params.exposure.x != 0.0 ? params.params.w * exp2(exposureState[0].x) : params.params.w;
}

// Exposure-scaled, luminance-compressed working space and its inverse.
float3 compress(float3 c)
{
    c = max(c, 0.0) * taaExposure();
    return c / (1.0 + luminance(c));
}

float3 decompress(float3 c)
{
    return c / (max(1.0 - luminance(c), 1e-4) * taaExposure());
}

float3 loadWorking(int2 p)
{
    p = clamp(p, int2(0, 0), int2(params.size.xy) - 1);
    return rgbToYCoCg(compress(currentColor.Load(int3(p, 0)).rgb));
}

// 5-tap Catmull-Rom (bilinear taps at the 4 corners dropped), Jimenez 2016 / Pettineo.
float3 sampleHistory(float2 uv)
{
    float2 samplePos = uv * params.output.xy;
    float2 texPos1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - texPos1;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 offset12 = w2 / w12;
    float2 texPos0 = (texPos1 - 1.0) * params.output.zw;
    float2 texPos3 = (texPos1 + 2.0) * params.output.zw;
    float2 texPos12 = (texPos1 + offset12) * params.output.zw;
    float3 result = 0.0;
    float weight = 0.0;
    float w;
    w = w12.x * w0.y; result += historyColor.SampleLevel(linearClamp, float2(texPos12.x, texPos0.y), 0).rgb * w; weight += w;
    w = w0.x * w12.y; result += historyColor.SampleLevel(linearClamp, float2(texPos0.x, texPos12.y), 0).rgb * w; weight += w;
    w = w12.x * w12.y; result += historyColor.SampleLevel(linearClamp, float2(texPos12.x, texPos12.y), 0).rgb * w; weight += w;
    w = w3.x * w12.y; result += historyColor.SampleLevel(linearClamp, float2(texPos3.x, texPos12.y), 0).rgb * w; weight += w;
    w = w12.x * w3.y; result += historyColor.SampleLevel(linearClamp, float2(texPos12.x, texPos3.y), 0).rgb * w; weight += w;
    return max(result / max(weight, 1e-4), 0.0);
}

// Moves `history` toward `center` until it lies inside the box [boxMin, boxMax].
float3 clipToBox(float3 history, float3 center, float3 boxMin, float3 boxMax)
{
    float3 extent = max((boxMax - boxMin) * 0.5, 1e-5);
    float3 mid = (boxMax + boxMin) * 0.5;
    float3 toHistory = history - mid;
    float3 units = abs(toHistory / extent);
    float maxUnit = max(units.x, max(units.y, units.z));
    if (maxUnit <= 1.0) return history;
    // Clip along the line from the mean (center) to the history sample.
    float3 dir = history - center;
    float3 safeDir = select(abs(dir) < 1e-6, 1e-6, dir);
    float3 tLow = (boxMin - center) / safeDir;
    float3 tHigh = (boxMax - center) / safeDir;
    float3 tExit = max(tLow, tHigh);
    float t = saturate(min(tExit.x, min(tExit.y, tExit.z)));
    return center + dir * t;
}

// `upsample` is a compile-time constant per entry point: the native path keeps the
// cheaper arithmetic of plain TAA.
[ForceInline]
float4 resolve(float2 position, bool upsample)
{
    float2 uv;
    float2 inputPos;
    int2 p;
    if (upsample)
    {
        // Output pixel -> its position in input pixels and the input texel containing it.
        uv = (floor(position) + 0.5) * params.output.zw;
        inputPos = uv * params.size.xy;
        p = int2(floor(inputPos));
    }
    else
    {
        p = int2(position);
        uv = (float2(p) + 0.5) * params.size.zw;
        inputPos = float2(p) + 0.5;
    }
    float2 jitter = params.jitter.xy;
    float2 outputPerInput = params.output.xy * params.size.zw;  // 1 at native resolution
    float nearestWeight = 0.0;

    float3 m1 = 0.0, m2 = 0.0;
    float3 boxMin = 1e9, boxMax = -1e9;
    float3 filtered = 0.0;
    float filterWeight = 0.0;
    float closestDepth = 0.0;
    int2 closestOffset = int2(0, 0);
    float3 centerSample = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            int2 o = int2(x, y);
            float3 c = loadWorking(p + o);
            if (x == 0 && y == 0) centerSample = c;
            m1 += c;
            m2 += c * c;
            boxMin = min(boxMin, c);
            boxMax = max(boxMax, c);
            // The neighbour's sample was taken at its pixel center minus the jitter; its
            // distance to this output pixel's center, in output pixels.
            float2 d = upsample ? (float2(p + o) + 0.5 - jitter - inputPos) * outputPerInput : float2(o) - jitter;
            float w = exp(-2.29 * dot(d, d));  // Gaussian fit of Blackman-Harris (radius 1.5)
            if (upsample) nearestWeight = max(nearestWeight, w);
            filtered += c * w;
            filterWeight += w;
            float depth = depthTexture.Load(int3(clamp(p + o, int2(0, 0), int2(params.size.xy) - 1), 0));
            if (depth > closestDepth)  // reverse Z: larger is nearer
            {
                closestDepth = depth;
                closestOffset = o;
            }
        }
    }
    filtered /= filterWeight;
    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, 0.0));

    int2 mp = clamp(p + closestOffset, int2(0, 0), int2(params.size.xy) - 1);
    float2 motion = motionTexture.Load(int3(mp, 0));
    float2 historyUv = uv + motion;
    bool historyValid = params.jitter.z != 0.0 && all(historyUv >= 0.0) && all(historyUv <= 1.0);
    if (!historyValid) return float4(decompress(yCoCgToRgb(filtered)), 1.0);

    float3 history = rgbToYCoCg(compress(sampleHistory(historyUv)));
    float gamma = params.params.y;
    float3 varMin = mean - gamma * sigma;
    float3 varMax = mean + gamma * sigma;
    float3 clipMin = max(boxMin, varMin);
    float3 clipMax = min(boxMax, varMax);
    float3 clipped = clipToBox(history, clamp(filtered, clipMin, clipMax), clipMin, clipMax);

    // Current-frame weight.
    float motionPixels = length(motion * params.output.xy);
    float weight = lerp(params.jitter.w, params.params.x, saturate(motionPixels / 8.0));
    // Upsampling: an output pixel far from every input sample this frame keeps more history.
    if (upsample) weight *= nearestWeight;
    // Disocclusion / strong change: the further history had to move, the less we trust it.
    float clipDistance = abs(clipped.x - history.x) / max(boxMax.x - boxMin.x, 1e-4);
    weight = lerp(weight, params.params.x, saturate(clipDistance));
    // Anti-flicker: where luminance contrast within the neighbourhood is high relative to
    // the mean (sub-pixel features), lean on the history.
    float contrast = (boxMax.x - boxMin.x) / max(mean.x, 1e-3);
    weight *= lerp(1.0, 0.5, saturate(contrast * params.params.z) * saturate(1.0 - motionPixels));

    weight = max(weight, reactiveTexture.Load(int3(p, 0)));
    float3 result = lerp(clipped, filtered, saturate(weight));
    return float4(decompress(yCoCgToRgb(result)), 1.0);
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    return resolve(input.position.xy, false);
}

[shader("fragment")]
float4 fragmentUpsample(VSOutput input) : SV_Target
{
    return resolve(input.position.xy, true);
}
