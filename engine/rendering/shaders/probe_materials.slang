// Light probes (Phase 10a; README "Ray tracing scene"): one material's layer of the ray tracing
// scene's albedo array (128 x 128 texels: base color texture x factor, alpha for the alpha test)
// and its record (emissive: the emissive texture's mean x factor; alpha cutoff; metallic: the
// metallic-roughness texture's mean blue channel x factor). One
// dispatch per material at the scene commit; the array's mips are generated afterwards.
//
// Bindings: b0 MaterialBuild; t0 base color, t1 emissive, t2 metallic-roughness; s0 trilinear
// repeat; u3 albedo layers (RW 2D array); storage u14 (space1) material records (RW).

struct MaterialBuild
{
    uint4 info;            // x material (layer), y layer size, z masked, w unused
    float4 baseColor;      // factor
    float4 emissive;       // rgb factor, w alpha cutoff
    float4 params;         // x metallic factor
};

[[vk::binding(0)]] ConstantBuffer<MaterialBuild> build : register(b0);
[[vk::binding(16)]] Texture2D<float4> baseColorTexture : register(t0);
[[vk::binding(17)]] Texture2D<float4> emissiveTexture : register(t1);
[[vk::binding(32)]] SamplerState textureSampler : register(s0);
[[vk::binding(18)]] Texture2D<float4> metallicRoughnessTexture : register(t2);
[[vk::binding(51)]] RWTexture2DArray<float4> layers : register(u3);
[[vk::binding(78)]] RWStructuredBuffer<float4> records : register(u14, space1);

[shader("compute")]
[numthreads(8, 8, 1)]
void buildMaterial(uint3 id : SV_DispatchThreadID)
{
    uint size = build.info.y;
    if (id.x >= size || id.y >= size) return;
    uint w, h, mips;
    baseColorTexture.GetDimensions(0, w, h, mips);
    // The mip whose texels match the layer's (a box filter of the texture).
    float lod = max(log2(float(max(w, h)) / float(size)), 0.0);
    float2 uv = (float2(id.xy) + 0.5) / float(size);
    float4 c = baseColorTexture.SampleLevel(textureSampler, uv, lod) * build.baseColor;
    if (build.info.z == 0u) c.a = 1.0;
    layers[uint3(id.xy, build.info.x)] = c;
    if (id.x == 0 && id.y == 0)
    {
        float3 e = emissiveTexture.SampleLevel(textureSampler, float2(0.5, 0.5), 16.0).rgb * build.emissive.rgb;
        records[build.info.x * 2] = float4(e, build.info.z != 0u ? build.emissive.w : 0.0);
        float metallic = metallicRoughnessTexture.SampleLevel(textureSampler, float2(0.5, 0.5), 16.0).b * build.params.x;
        records[build.info.x * 2 + 1] = float4(saturate(metallic), 0.0, 0.0, 0.0);
    }
}
