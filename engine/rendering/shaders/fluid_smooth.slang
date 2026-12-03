// Screen-space fluid: smoothing of the particle depth (Phase 9d; README "Fluid"). A separable
// narrow-range filter (Truong and Yuksel 2018): a Gaussian over a world-space radius (in pixels
// at the pixel's depth), where samples much farther than the centre (the background, another
// fluid layer) are left out and samples much nearer are clamped to the range, so the blobby
// sphere surface becomes smooth without bleeding across silhouettes. Run once along x, then y.
// Empty pixels (no fluid) hold 0 and stay 0.
//
// Bindings: b0 FluidSmooth; t0 depth in (R32F view depth), u1 depth out.

struct FluidSmooth
{
    float4 params;  // x world radius (m), y pixels per metre at 1 m, z max radius (px), w range (m)
    int4 direction; // xy step (1, 0) or (0, 1), zw size (px)
    int4 rect;      // xy first pixel, zw one past the last pixel of the region with fluid
};

[[vk::binding(0)]] ConstantBuffer<FluidSmooth> smooth : register(b0);
[[vk::binding(16)]] Texture2D<float> depthIn : register(t0);
[[vk::binding(49)]] RWTexture2D<float> depthOut : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void fluidSmooth(uint3 id : SV_DispatchThreadID)
{
    int2 p = int2(id.xy) + smooth.rect.xy;
    if (any(p >= smooth.rect.zw)) return;
    float d0 = depthIn.Load(int3(p, 0));
    if (d0 <= 0.0)
    {
        depthOut[p] = 0.0;
        return;
    }
    float radiusPx = min(smooth.params.x * smooth.params.y / d0, smooth.params.z);
    if (radiusPx < 1.0)
    {
        depthOut[p] = d0;
        return;
    }
    // The local slope along this direction (a surface seen at a grazing angle changes depth
    // quickly across pixels): samples are compared with the plane through the centre, not with
    // its depth, so a slanted surface is smoothed evenly instead of being pulled toward the
    // camera. The slope comes from the nearest samples on both sides that are part of the same
    // surface.
    int2 dir = smooth.direction.xy;
    int2 last = smooth.direction.zw - 1;
    float range = smooth.params.w;
    float slope = 0.0;
    {
        float a = depthIn.Load(int3(clamp(p + dir * 2, int2(0, 0), last), 0));
        float b = depthIn.Load(int3(clamp(p - dir * 2, int2(0, 0), last), 0));
        bool va = a > 0.0 && abs(a - d0) < range;
        bool vb = b > 0.0 && abs(b - d0) < range;
        if (va && vb) slope = (a - b) * 0.25;
        else if (va) slope = (a - d0) * 0.5;
        else if (vb) slope = (d0 - b) * 0.5;
        slope = clamp(slope, -range * 0.25, range * 0.25);
    }
    // Up to 24 taps a side: wider kernels step over pixels.
    int taps = int(ceil(radiusPx));
    int stride = max(1, (taps + 23) / 24);
    float sigma = radiusPx * 0.5;
    float inv2s2 = 1.0 / (2.0 * sigma * sigma);
    float sum = d0, weights = 1.0;
    for (int k = stride; k <= taps; k += stride)
    {
        float w = exp(-float(k * k) * inv2s2);
        [unroll]
        for (int s = 0; s < 2; ++s)
        {
            int o = s == 0 ? k : -k;
            int2 q = p + dir * o;
            if (any(q < int2(0, 0)) || any(q > last)) continue;
            float d = depthIn.Load(int3(q, 0));
            if (d <= 0.0) continue;
            float plane = d0 + slope * float(o);
            float diff = d - plane;
            if (diff > range) continue;         // background or a layer behind
            diff = max(diff, -range);           // a layer in front: clamped
            // Residual from the plane, weighted: the plane itself is kept exactly.
            sum += (d0 + diff) * w;
            weights += w;
        }
    }
    depthOut[p] = sum / weights;
}
