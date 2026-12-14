// Particle rendering (Phase 6c; README "Particles"), into the HDR scene color after the
// opaque scene (and SSR), before TAA / upscaling. One instanced indirect draw per emitter
// instance: instance i of the draw is particle indices[draw range + i]; the quad corners
// come from a 6-index quad. All blend modes use one blend state (One, OneMinusSrcAlpha):
// additive writes alpha 0, alpha and premultiplied write their coverage.
// Soft particles: the scene depth is sampled (no depth attachment): the fade against the
// scene is also the depth test. Lit emitters get their light per particle from the
// simulation (sun visibility through the cascades, sky, punctual lights) and shade a
// sphere (or the smoke texture's normals) with wrap lighting and forward scattering.
// Volumetric fog is applied like for surfaces (color * T + S at the particle's depth).
//
// Entry points: vertexParticle (billboards, stretched), vertexRibbon, fragmentParticle,
// fragmentDistortion (heat haze: refracts a copy of the scene color), vertexFullscreen +
// fragmentCopy (that copy).
// Bindings: b0 FrameData, b1 ParticleRenderParams; t0 flipbook atlas, t1 sprite atlas,
// t2 scene depth, t3 integrated fog volume, t4 scene color copy (distortion; the copy
// pass's source), t5 custom texture array (simulation-folder flipbooks); s0 atlas sampler (trilinear, clamp), s1 linear clamp; storage 8 table,
// 9 emitter records, 10 frame lists, 11 particles, 12 index lists (draw range region),
// 15 ribbon points.

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/particle_common.slang"

struct RenderParams
{
    float4 depth;          // xy render size, z proj[2][2], w proj[3][2]
    float4 cameraRight;    // xyz, w near plane
    float4 cameraUp;       // xyz, w distortion pass on
    float4 cameraForward;  // xyz, w time
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<RenderParams> params : register(b1);
[[vk::binding(16)]] Texture2DArray<float4> flipbookAtlas : register(t0);
[[vk::binding(17)]] Texture2DArray<float4> spriteAtlas : register(t1);
[[vk::binding(18)]] Texture2D<float> sceneDepth : register(t2);
[[vk::binding(19)]] Texture3D<float4> fogVolume : register(t3);
[[vk::binding(20)]] Texture2D<float4> sceneColor : register(t4);
[[vk::binding(21)]] Texture2DArray<float4> customAtlas : register(t5);  // simulation-folder flipbooks (sRGB)
[[vk::binding(32)]] SamplerState atlasSampler : register(s0);
[[vk::binding(33)]] SamplerState linearClamp : register(s1);
[[vk::binding(72)]] StructuredBuffer<float4> table : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<EmitterRecord> emitters : register(t9, space1);
[[vk::binding(74)]] StructuredBuffer<uint> lists : register(t10, space1);
[[vk::binding(75)]] StructuredBuffer<Particle> particles : register(t11, space1);
[[vk::binding(76)]] StructuredBuffer<uint> drawList : register(t12, space1);
[[vk::binding(79)]] StructuredBuffer<RibbonPoint> ribbons : register(t15, space1);

struct VSInput
{
    uint vertexId : SV_VertexID;
    uint instanceId : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct VSOutput
{
    float4 position : SV_Position;
    float4 uv : TEXCOORD0;      // xy frame 0, zw frame 1
    float4 color : COLOR0;      // rgb color (unlit: with emission), a opacity
    float4 light : TEXCOORD1;   // rgb sky + punctual, a sun visibility (lit)
    float3 right : TEXCOORD2;   // sprite axes in world space (lit normals)
    float3 up : TEXCOORD3;
    float4 misc : TEXCOORD4;    // x frame blend, y view depth, z emission (lit), w soft fade (m)
    float2 quad : TEXCOORD5;    // -1..1 across the sprite
    float3 toCamera : TEXCOORD6;
    nointerpolation uint4 flags : TEXCOORD7;    // x texture, y blend, z lit | normals << 1, w reactive (0..255)
    nointerpolation float4 shading : TEXCOORD8; // x wrap, y translucency, z camera fade, w distortion
};

static const float2 kCorners[4] = { float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0), float2(1.0, 1.0) };

VSOutput culled()
{
    VSOutput o = (VSOutput)0;
    o.position = float4(2.0, 2.0, 2.0, 1.0);  // outside the clip volume
    return o;
}

// Fills everything but position and the uv/quad geometry.
void shadeVertex(inout VSOutput o, EmitterDesc d, EmitterRecord e, uint descSlot, float age01, float variation)
{
    float4 c0 = sampleCurve(table, descSlot, 0u, age01);
    float4 c1 = sampleCurve(table, descSlot, 1u, age01);
    float lit = d.lighting.x;
    float emission = d.lighting.w * c1.z * e.velocity.w;
    float3 color = c0.rgb * e.tint.rgb * variation;
    o.color = float4(lit != 0.0 ? color : color * emission, saturate(c0.a * e.tint.a));
    o.misc.z = lit != 0.0 ? emission : 0.0;
    o.misc.w = d.render.w;
    // TAA reactivity: fast streaks and trails trust the current frame; soft volumes keep history.
    uint mode = uint(d.render.x);
    uint reactive = mode == kModeStretched ? 255u : mode == kModeRibbon ? 200u : 90u;
    o.flags = uint4(uint(d.render.z), uint(d.render.y), (lit != 0.0 ? 1u : 0u) | (d.misc.y != 0.0 ? 2u : 0u), reactive);
    o.shading = float4(d.lighting.y, d.lighting.z, d.flipbook2.w, d.misc.x);
}

[shader("vertex")]
VSOutput vertexParticle(VSInput input)
{
    uint index = drawList[input.baseInstance + input.instanceId];
    Particle p = particles[index];
    EmitterRecord e = emitters[p.emitter];
    uint descSlot = e.info.x;
    EmitterDesc d = loadDesc(table, descSlot);
    float age01 = saturate(p.age / p.lifetime);
    float4 c1 = sampleCurve(table, descSlot, 1u, age01);
    float size = p.size * c1.x;
    float2 corner = kCorners[input.vertexId & 3u];

    VSOutput o = (VSOutput)0;
    float variation = 1.0 - d.turbulence.w * random01(p.seed, 7u);
    shadeVertex(o, d, e, descSlot, age01, variation);

    float3 right = params.cameraRight.xyz;
    float3 up = params.cameraUp.xyz;
    float3 toCamera = frame.cameraPosition.xyz - p.position;
    float3 world;
    if (uint(d.render.x) == kModeStretched)
    {
        float3 v = p.velocity;
        float speed = length(v);
        float3 viewDir = normalize(toCamera);
        float3 axis = speed > 1e-4 ? v / speed : up;
        float3 side = cross(axis, viewDir);
        float sideLen = length(side);
        if (sideLen < 1e-3) { side = right; axis = up; } else side /= sideLen;
        float len = size + speed * d.flipbook2.z;
        // Head at the particle, the streak trails behind it; v = 0 at the head.
        world = p.position + side * (corner.x - 0.5) * size - axis * corner.y * len + axis * size * 0.25;
        right = side;
        up = axis;
    }
    else
    {
        float angle = p.rotation + c1.y;
        float s = sin(angle), c = cos(angle);
        float3 r = right * c + up * s;
        float3 u = up * c - right * s;
        world = p.position + (r * (corner.x - 0.5) + u * (0.5 - corner.y)) * size;
        right = r;
        up = u;
    }
    o.position = mul(frame.viewProj, float4(world, 1.0));
    o.misc.y = o.position.w;
    float3 f = flipbookFrame(d, p.age, age01, p.startFrame);
    o.uv = float4(flipbookUv(d, f.x, corner), flipbookUv(d, f.y, corner));
    o.misc.x = f.z;
    o.quad = corner * 2.0 - 1.0;
    o.right = right;
    o.up = up;
    o.toCamera = frame.cameraPosition.xyz - world;
    float2 l0 = unpackHalf2(p.lightRG), l1 = unpackHalf2(p.lightBA);
    o.light = float4(l0, l1);
    return o;
}

[shader("vertex")]
VSOutput vertexRibbon(VSInput input)
{
    uint listIndex = input.baseInstance / kRibbonPoints;
    uint segment = input.instanceId;
    uint b = kListRibbon + listIndex * 4u;
    uint slot = lists[b + 0u];
    uint ribbon = lists[b + 1u];
    uint head = lists[b + 2u];
    if (head < segment + 2u) return culled();
    uint seqA = head - 1u - segment;
    uint seqB = seqA - 1u;
    RibbonPoint a = ribbons[ribbon * kRibbonPoints + seqA % kRibbonPoints];
    RibbonPoint c = ribbons[ribbon * kRibbonPoints + seqB % kRibbonPoints];
    if (a.lifetime < 0.0 || c.lifetime < 0.0 || c.age >= c.lifetime) return culled();
    EmitterRecord e = emitters[slot];
    uint descSlot = e.info.x;
    EmitterDesc d = loadDesc(table, descSlot);
    float2 corner = kCorners[input.vertexId & 3u];
    RibbonPoint pt = corner.y < 0.5 ? a : c;
    float age01 = saturate(pt.age / max(pt.lifetime, 1e-3));

    VSOutput o = (VSOutput)0;
    shadeVertex(o, d, e, descSlot, age01, 1.0);
    if (pt.age >= pt.lifetime) o.color.a = 0.0;
    float4 c1 = sampleCurve(table, descSlot, 1u, age01);
    float width = d.misc.z * c1.x * e.previous.w;
    float3 tangent = a.position - c.position;
    float tl = length(tangent);
    tangent = tl > 1e-5 ? tangent / tl : params.cameraUp.xyz;
    float3 viewDir = normalize(frame.cameraPosition.xyz - pt.position);
    float3 side = cross(tangent, viewDir);
    float sl = length(side);
    side = sl > 1e-4 ? side / sl : params.cameraRight.xyz;
    float3 world = pt.position + side * (corner.x - 0.5) * width;
    o.position = mul(frame.viewProj, float4(world, 1.0));
    o.misc.y = o.position.w;
    // Across the trail = v of the texture (the trail layer is soft across v).
    float2 uv = float2(age01, corner.x);
    o.uv = float4(uv, uv);
    o.quad = float2(corner.x * 2.0 - 1.0, 0.0);
    o.right = side;
    o.up = tangent;
    o.toCamera = frame.cameraPosition.xyz - world;
    o.light = float4(0.0, 0.0, 0.0, 1.0);
    return o;
}

float4 sampleAtlas(uint texture, float2 uv)
{
    uint atlas = texture >> 8u;
    float layer = float(texture & 0xFFu);
    if (atlas == 2u) return customAtlas.Sample(atlasSampler, float3(uv, layer));
    return atlas == 0u ? flipbookAtlas.Sample(atlasSampler, float3(uv, layer))
                       : spriteAtlas.Sample(atlasSampler, float3(uv, layer));
}

float4 sampleFrames(VSOutput input)
{
    float4 t = sampleAtlas(input.flags.x, input.uv.xy);
    if (input.misc.x > 0.0) t = lerp(t, sampleAtlas(input.flags.x, input.uv.zw), input.misc.x);
    return t;
}

// Soft-particle and near-camera fade (also the depth test: 0 behind the scene).
float depthFade(VSOutput input)
{
    float d = sceneDepth.Load(int3(int2(input.position.xy), 0));
    float viewDepth = input.misc.y;
    float sceneDist = d > 0.0 ? params.depth.w / (d + params.depth.z) : 1e9;
    float soft = input.misc.w;
    float fade = soft > 0.0 ? saturate((sceneDist - viewDepth) / soft) : (sceneDist > viewDepth ? 1.0 : 0.0);
    float near = params.cameraRight.w;
    if (input.shading.z > 0.0) fade *= saturate((viewDepth - near) / input.shading.z);
    return fade;
}

struct ParticleOutput
{
    float4 color : SV_Target0;
    float reactive : SV_Target1;  // TAA reactive mask (max blend)
};

ParticleOutput output(float4 color, float alpha, VSOutput input)
{
    ParticleOutput o;
    o.color = color;
    o.reactive = saturate(alpha * 2.0) * float(input.flags.w) / 255.0;
    return o;
}

[shader("fragment")]
ParticleOutput fragmentParticle(VSOutput input)
{
    float4 tex = sampleFrames(input);
    bool normals = (input.flags.z & 2u) != 0u;
    float alpha = input.color.a * tex.a * depthFade(input);
    if (alpha < 1.0 / 1024.0) discard;
    float3 texColor = normals ? float3(1.0, 1.0, 1.0) : tex.rgb;
    float3 base = input.color.rgb * texColor;
    float3 radiance = base;
    if ((input.flags.z & 1u) != 0u)
    {
        float3 toCamera = normalize(input.toCamera);
        float3 n;
        if (normals)
        {
            n = tex.rgb * 2.0 - 1.0;
        }
        else
        {
            float2 q = input.quad;
            n = float3(q.x, -q.y, sqrt(saturate(1.0 - dot(q, q))));
        }
        float3 right = normalize(input.right);
        float3 up = normalize(input.up);
        float3 N = normalize(right * n.x + up * n.y + toCamera * max(n.z, 0.05));
        float3 L = -frame.sunDirection.xyz;
        float wrap = input.shading.x;
        float diffuse = saturate((dot(N, L) + wrap) / (1.0 + wrap));
        float forward = input.shading.y * pow(saturate(dot(L, -toCamera)), 6.0) * 4.0;
        float3 sun = frame.sunColor.rgb * input.light.a * (diffuse + forward) * (1.0 / PI);
        radiance = base * (input.light.rgb + sun) + base * input.misc.z;
    }
    uint blend = input.flags.y;
    float3 fogged = radiance;
    if (frame.fogParams.x != 0.0)
    {
        float3 uvw = float3(input.position.xy * frame.renderSize.zw, fogSliceCoordinate(frame, input.misc.y));
        float4 fog = fogVolume.SampleLevel(linearClamp, uvw, 0);
        fogged = blend == kBlendAdditive ? radiance * fog.a : radiance * fog.a + fog.rgb;
    }
    if (blend == kBlendAdditive) return output(float4(fogged * alpha, 0.0), alpha, input);
    if (blend == kBlendPremultiplied)
    {
        // The texture's color is premultiplied by its alpha: scale by the rest of the alpha.
        float rest = tex.a > 1e-4 ? alpha / tex.a : 0.0;
        return output(float4(fogged * rest, alpha), alpha, input);
    }
    return output(float4(fogged * alpha, alpha), alpha, input);
}

// Heat haze: replaces the scene behind the particle with a refracted copy of it.
[shader("fragment")]
ParticleOutput fragmentDistortion(VSOutput input)
{
    float4 tex = sampleFrames(input);
    float mask = input.color.a * tex.a * depthFade(input);
    if (mask < 1.0 / 256.0) discard;
    float2 n = (input.flags.z & 2u) != 0u ? tex.rg * 2.0 - 1.0 : input.quad;
    // Screen-space offset from the sprite's normal (x right, y up), as a fraction of the screen.
    float2 ss = float2(dot(input.right, params.cameraRight.xyz), dot(input.right, params.cameraUp.xyz)) * n.x +
                float2(dot(input.up, params.cameraRight.xyz), dot(input.up, params.cameraUp.xyz)) * n.y;
    float2 uv = input.position.xy * frame.renderSize.zw + ss * float2(1.0, -1.0) * input.shading.w * 0.01 * mask;
    float3 c = sceneColor.SampleLevel(linearClamp, saturate(uv), 0).rgb;
    float m = saturate(mask * 1.5);
    return output(float4(c * m, m), m, input);
}

struct FullscreenOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
FullscreenOut vertexFullscreen(uint id : SV_VertexID)
{
    FullscreenOut o;
    fullscreenTriangle(id, 0.0, o.position, o.uv);
    return o;
}

[shader("fragment")]
float4 fragmentCopy(FullscreenOut input) : SV_Target0
{
    return sceneColor.Load(int3(int2(input.position.xy), 0));
}
