// Automatic exposure (eye adaptation; README "Automatic exposure", AutoExposure.h).
//
// One dispatch (meter), the frame's last pass: every group meters part of the resolved HDR image
// (TAA / upscaler output, as the tone mapper read it; the next frame's TAA and tone mapper use the
// result) on a low-resolution grid (128 cells across, 4
// bilinear taps per cell), in "exposed" units: luminance x the fixed part of
// the exposure (calibration, compensation, weather, script offset). Each cell adds a center
// weight (more for the middle of the frame, never zero) to one of kBins log2-luminance bins:
// group-shared atomics, then one global atomic add per non-empty bin.
//
// The last group to finish (a global counter after the bins) adapts: the weighted histogram's
// average log2 luminance between the low and high percentiles (the darkest and brightest parts
// of the frame do not pull the exposure), the stops that bring it to the target, clamped to
// [min, max], and exponential adaptation toward them with separate rates up and down
// (frame-rate independent). It writes the state the tone mapper and TAA read and a copy per
// frame in flight for the CPU (overlay, Lua), and clears the bins and the counter for the next
// frame. Nothing waits for the CPU.
//
// Bindings: b0 ExposureParams; t0 resolved HDR color; s0 linear clamp; storage u8 histogram
// (kBins uints, then the group counter; zero between frames), u9 state (float4: adaptation EV,
// average log2 luminance, target EV, valid), u10 readback (float4 per frame in flight).

#include "include/common.slang"

static const uint kBins = 128;

struct ExposureParams
{
    float4 meter;   // xy metering grid size (cells), zw 1 / grid size
    float4 range;   // x histogram min log2 luminance, y bins per stop, z aspect (width / height), w fixed exposure (linear)
    float4 adapt;   // x dt (s), y speed up, z speed down, w reset (1: jump to the target)
    float4 limits;  // x min EV, y max EV, z log2 target, w unused
    float4 clip;    // x low percentile, y high percentile, z center sigma (frame heights), w floor weight
    uint4 slot;     // x readback slot (frame in flight), y thread groups in the dispatch
};

[[vk::binding(0)]] ConstantBuffer<ExposureParams> params : register(b0);
[[vk::binding(16)]] Texture2D hdrColor : register(t0);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(72)]] RWStructuredBuffer<uint> histogram : register(u8, space1);
[[vk::binding(73)]] RWStructuredBuffer<float4> state : register(u9, space1);
[[vk::binding(74)]] RWStructuredBuffer<float4> readback : register(u10, space1);

groupshared uint localBins[kBins];
groupshared uint lastGroup;

[shader("compute")]
[numthreads(16, 16, 1)]
void meter(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (gi < kBins) localBins[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (all(float2(id.xy) < params.meter.xy))
    {
        float2 cell = (float2(id.xy) + 0.5) * params.meter.zw;
        float2 q = 0.25 * params.meter.zw;
        float lum = luminance(hdrColor.SampleLevel(linearClamp, cell + float2(-q.x, -q.y), 0).rgb) +
                    luminance(hdrColor.SampleLevel(linearClamp, cell + float2(q.x, -q.y), 0).rgb) +
                    luminance(hdrColor.SampleLevel(linearClamp, cell + float2(-q.x, q.y), 0).rgb) +
                    luminance(hdrColor.SampleLevel(linearClamp, cell + float2(q.x, q.y), 0).rgb);
        lum *= 0.25 * params.range.w;
        // NaN or Inf (a broken pixel) must not reach the bins.
        if (!(lum >= 0.0) || isinf(lum)) lum = 0.0;
        float l = log2(max(lum, 1e-8));
        uint bin = uint(clamp((l - params.range.x) * params.range.y, 0.0, float(kBins - 1)));
        // Center weight: a Gaussian in frame heights, never below the floor.
        float2 d = (cell - 0.5) * float2(params.range.z, 1.0);
        float sigma = params.clip.z;
        float w = params.clip.w + (1.0 - params.clip.w) * exp(-dot(d, d) / (2.0 * sigma * sigma));
        uint unused;
        InterlockedAdd(localBins[bin], uint(w * 64.0 + 0.5), unused);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < kBins && localBins[gi] != 0u)
    {
        uint unused;
        InterlockedAdd(histogram[gi], localBins[gi], unused);
    }
    // The last group to finish (a global counter after the histogram) adapts: one dispatch, no
    // second pass and no barrier between two.
    DeviceMemoryBarrierWithGroupSync();
    if (gi == 0u)
    {
        uint previous;
        InterlockedAdd(histogram[kBins], 1u, previous);
        lastGroup = previous + 1u == params.slot.y ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lastGroup == 0u) return;
    if (gi < kBins)
    {
        uint v;
        InterlockedExchange(histogram[gi], 0u, v);  // read and clear for the next frame
        localBins[gi] = v;
    }
    if (gi == 0u)
    {
        uint v;
        InterlockedExchange(histogram[kBins], 0u, v);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) return;

    float total = 0.0;
    for (uint b = 0; b < kBins; ++b) total += float(localBins[b]);
    float logTarget = params.limits.z;
    float average = logTarget;  // nothing metered: no change
    if (total > 0.0)
    {
        float lo = total * params.clip.x;
        float hi = total * params.clip.y;
        float cumulative = 0.0, weight = 0.0, sum = 0.0;
        for (uint b = 0; b < kBins; ++b)
        {
            float c = float(localBins[b]);
            float inside = max(min(cumulative + c, hi) - max(cumulative, lo), 0.0);
            sum += inside * (params.range.x + (float(b) + 0.5) / params.range.y);
            weight += inside;
            cumulative += c;
        }
        if (weight > 0.0) average = sum / weight;
    }
    float goal = clamp(logTarget - average, params.limits.x, params.limits.y);
    float4 s = state[0];
    float current = s.w > 0.0 ? s.x : 0.0;
    if (params.adapt.w != 0.0 || !(current == current))
    {
        current = goal;
    }
    else
    {
        float speed = goal > current ? params.adapt.y : params.adapt.z;
        current += (goal - current) * (1.0 - exp(-params.adapt.x * speed));
    }
    current = clamp(current, params.limits.x, params.limits.y);
    float4 result = float4(current, average, goal, 1.0);
    state[0] = result;
    readback[params.slot.x] = result;
}
