// Virtual geometry: the software rasterizer's result (vgeo_raster.slang) into the scene depth and
// the visibility buffer (README "Virtual geometry", "Visibility buffer"). A full-screen triangle;
// pixels the software rasterizer did not cover are discarded, the others write their depth
// (SV_Depth, depth test GreaterEqual against the hardware-drawn depth: nearer wins) and their id.
//
// Bindings: b0 VgMergeData; storage slot 8 the software buffer (depth at [0, n), ids at [n, 2n)).

struct VgMergeData
{
    uint4 size;  // x width, y height, z width x height
};

[[vk::binding(0)]] ConstantBuffer<VgMergeData> merge : register(b0);
[[vk::binding(72)]] StructuredBuffer<uint> software : register(t8, space1);

struct VSOutput
{
    float4 position : SV_Position;
};

[shader("vertex")]
VSOutput vertexFullscreen(uint vertexId : SV_VertexID)
{
    VSOutput o;
    float2 uv = float2(float((vertexId << 1u) & 2u), float(vertexId & 2u));
    o.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

struct MergeOutput
{
    uint id : SV_Target0;
    float depth : SV_Depth;
};

[shader("fragment")]
MergeOutput fragmentMerge(VSOutput input)
{
    uint2 p = uint2(input.position.xy);
    uint pixel = p.y * merge.size.x + p.x;
    uint bits = software[pixel];
    if (bits == 0u) discard;
    MergeOutput o;
    o.depth = asfloat(bits);
    o.id = software[merge.size.z + pixel];
    return o;
}
