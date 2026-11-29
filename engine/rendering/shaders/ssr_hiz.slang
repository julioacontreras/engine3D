// Hierarchical depth for screen-space reflections: a pyramid of the closest depth (reverse
// Z: the maximum) per cell, one dispatch per mip (hizDownMain): mip 0 at half the internal
// resolution from the full-resolution depth, each further mip from the previous one (the
// odd last row or column folds into the last cell).
// Bindings: t0 source (depth or the previous mip), u1 output mip.

[[vk::binding(16)]] Texture2D<float> source : register(t0);
[[vk::binding(49)]] RWTexture2D<float> output : register(u1);

float maxOf(int2 base, int2 sourceSize, int2 extent)
{
    float m = 0.0;
    for (int y = 0; y < extent.y; ++y)
    {
        for (int x = 0; x < extent.x; ++x)
        {
            int2 c = min(base + int2(x, y), sourceSize - 1);
            m = max(m, source.Load(int3(c, 0)));
        }
    }
    return m;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void hizDownMain(uint3 id : SV_DispatchThreadID)
{
    uint w, h, sw, sh;
    output.GetDimensions(w, h);
    source.GetDimensions(sw, sh);
    if (id.x >= w || id.y >= h) return;
    // Odd source sizes: the last output cell also covers the extra row or column.
    int2 extent = int2(id.x == w - 1 && (sw & 1) != 0 ? 3 : 2, id.y == h - 1 && (sh & 1) != 0 ? 3 : 2);
    output[id.xy] = maxOf(int2(id.xy) * 2, int2(sw, sh), extent);
}
