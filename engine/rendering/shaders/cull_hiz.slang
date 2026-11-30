// Hi-Z pyramid for occlusion culling (gpu_cull.slang): the farthest depth (reverse Z: the
// minimum) per cell, one dispatch per level. Level 0 is half the depth buffer (floor), each
// further level half the previous one (at least 1); the last cell of a row or column also
// covers the source's remainder, so every depth pixel is covered at every level
// (DrawBatching.h, hiz_level_size).
// Bindings: t0 source (scene depth or the previous level), u1 output level.

[[vk::binding(16)]] Texture2D<float> source : register(t0);
[[vk::binding(49)]] RWTexture2D<float> output : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void hizCullMain(uint3 id : SV_DispatchThreadID)
{
    uint w, h, sw, sh;
    output.GetDimensions(w, h);
    source.GetDimensions(sw, sh);
    if (id.x >= w || id.y >= h) return;
    int2 base = int2(id.xy) * 2;
    int2 extent = int2(id.x == w - 1 ? int(sw) - base.x : 2, id.y == h - 1 ? int(sh) - base.y : 2);
    extent = max(extent, int2(1, 1));
    float m = 1.0;
    for (int y = 0; y < extent.y; ++y)
    {
        for (int x = 0; x < extent.x; ++x)
        {
            int2 c = min(base + int2(x, y), int2(sw, sh) - 1);
            m = min(m, source.Load(int3(c, 0)));
        }
    }
    output[id.xy] = m;
}
