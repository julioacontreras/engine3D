// Volumetric clouds (Phase 9c; README "Volumetric clouds"): the cloud layer's data, its geometry
// (a shell of a spherical planet between two altitudes), the density field (weather map +
// base and detail noise, Schneider 2015 / 2017) and the lighting of a sample (Beer's law with a
// powder term, a dual-lobe phase with the multiple-scattering approximation of Wrenninge 2013,
// ambient from the sky). Shared by the per-frame march (clouds_march.slang), the cloud shadow
// map (clouds_shadow.slang) and the sky capture of the image-based lighting
// (ibl_sky_capture.slang). Must match gpu::CloudData in rendering/ShaderTypes.h.
#pragma once

struct CloudData
{
    float4 layer;         // x bottom (m above y = 0), y top, z planet radius (m), w 1 / (top - bottom)
    float4 shape;         // x coverage, y extinction per metre at density 1, z type (0 stratus .. 1 cumulus), w darkness
    float4 scale;         // x 1 / weather tile (m), y 1 / base tile (m), z 1 / detail tile (m), w detail erosion
    float4 offset;        // xy offset of the weather map (m, x z), zw of the details (x z)
    float4 detailOffset;  // x vertical offset of the details (m), y details on (0/1), zw offset of the base shapes (x z)
    float4 sunColor;      // rgb sun illuminance reaching the clouds, w unused
    float4 sunDirection;  // xyz toward the sun, w unused
    float4 ambientTop;    // rgb sky radiance from above, w multiple-scattering strength
    float4 ambientBottom; // rgb light from below (ground bounce), w unused
    float4 march;         // x min steps, y max steps, z max distance (m), w light steps
    float4 camera;        // xyz camera (world), w camera altitude used for the shell (m)
    float4 lightning;     // xyz flash position (world), w radiance of the flash
    float4 shadow;        // xy world x z of the shadow map's corner, z 1 / extent (m), w on
    float4 shadow2;       // x plane height (m), y strength, z resolution (texels), w steps
    float4 frame;         // x frame index, y history weight, z history valid, w haze distance (m)
    float4 size;          // xy march target size, zw 1 / size
    float4 motion;        // xyz drift of the field since last frame (m), w unused
    float4 sky;           // rgb mean sky radiance at the horizon (haze, capture fallback), w unused
    float4x4 invViewProj;   // unjittered, this frame
    float4x4 prevViewProj;  // unjittered, last frame
};

static const float CLOUD_PI = 3.14159265358979;

float cloudRemap(float v, float lo, float hi, float newLo, float newHi)
{
    return newLo + (v - lo) / (hi - lo) * (newHi - newLo);
}

float cloudRemapSat(float v, float lo, float hi)
{
    return saturate((v - lo) / (hi - lo));
}

// ---- Geometry ------------------------------------------------------------------------------
// Altitude of a world point above the planet whose surface is y = 0 below the camera.
float cloudAltitude(CloudData c, float3 p)
{
    float2 dxz = p.xz - c.camera.xz;
    float R = c.layer.z;
    float y = p.y + R;
    // length(dxz, y) - R without cancellation: (|q|^2 - R^2) / (|q| + R).
    float q2 = dot(dxz, dxz) + p.y * (p.y + 2.0 * R);
    return q2 / (sqrt(dot(dxz, dxz) + y * y) + R);
}

// Ray from altitude h (above the planet's surface, straight above its centre) along d against
// the sphere at altitude hs: both roots (t0 <= t1), false when missed. Stable quadratic with
// c computed without cancellation (radii are ~6.4e6 m).
bool cloudSphere(CloudData c, float h, float3 d, float hs, out float t0, out float t1)
{
    float R = c.layer.z;
    float b = (R + h) * d.y;                 // dot(origin, d)
    float cc = (h - hs) * (2.0 * R + h + hs);  // |origin|^2 - (R + hs)^2
    float disc = b * b - cc;
    t0 = 0.0;
    t1 = 0.0;
    if (disc < 0.0) return false;
    float s = sqrt(disc);
    float q = -(b + (b >= 0.0 ? s : -s));
    float ra = q;
    float rb = q != 0.0 ? cc / q : 0.0;
    t0 = min(ra, rb);
    t1 = max(ra, rb);
    return true;
}

// The part of the ray (camera at altitude h, direction d) inside the cloud layer: [tStart, tEnd],
// false when there is none (the ground or nothing in front).
bool cloudLayerSegment(CloudData c, float h, float3 d, out float tStart, out float tEnd)
{
    float bottom = c.layer.x, top = c.layer.y;
    float b0, b1, u0, u1, g0, g1;
    bool hitBottom = cloudSphere(c, h, d, bottom, b0, b1);
    bool hitTop = cloudSphere(c, h, d, top, u0, u1);
    bool hitGround = cloudSphere(c, h, d, 0.0, g0, g1) && g0 > 0.0;
    tStart = 0.0;
    tEnd = 0.0;
    if (h < bottom)
    {
        if (!hitBottom || !hitTop) return false;
        if (hitGround && g0 < b1) return false;
        tStart = b1;
        tEnd = u1;
    }
    else if (h > top)
    {
        if (!hitTop || u0 < 0.0) return false;
        tStart = u0;
        tEnd = hitBottom && b0 > 0.0 ? b0 : u1;
    }
    else
    {
        tStart = 0.0;
        tEnd = hitBottom && b0 > 0.0 ? b0 : u1;
    }
    return tEnd > tStart;
}

// ---- Density -------------------------------------------------------------------------------
// Vertical profile of the layer for a height fraction (0 bottom .. 1 top) and a type.
float cloudProfile(float hf, float type)
{
    // Stratus: a thin sheet in the lower part; cumulus: a rounded base and a tall body that
    // thins toward the top. Between them the profile widens with the type.
    float stratus = cloudRemapSat(hf, 0.0, 0.06) * (1.0 - cloudRemapSat(hf, 0.18, 0.32));
    float strato = cloudRemapSat(hf, 0.0, 0.1) * (1.0 - cloudRemapSat(hf, 0.35, 0.6));
    float cumulus = cloudRemapSat(hf, 0.0, 0.12) * (1.0 - cloudRemapSat(hf, 0.55, 1.0));
    float a = saturate(type * 2.0);
    float b = saturate(type * 2.0 - 1.0);
    return lerp(lerp(stratus, strato, a), cumulus, b);
}

// Weather map at a world point: x local coverage (0..1), y local type.
float2 cloudWeather(CloudData c, Texture2D<float4> weatherMap, SamplerState repeatSampler, float3 p)
{
    float2 uv = (p.xz + c.offset.xy) * c.scale.x;
    float4 w = weatherMap.SampleLevel(repeatSampler, uv, 0);
    float cov = c.shape.x;
    // The map's large-scale noise decides where clouds grow: around the mean coverage, more where
    // the map is high, so a clear sky has a few cumulus, a cloudy one fields of them and an
    // overcast one an unbroken deck.
    float local = saturate(cov * 0.85 - 0.1 + (w.r - 0.5) * 1.6);
    local = max(local, cloudRemapSat(cov, 0.75, 1.0) * 0.8);
    local *= saturate(cov * 6.0);
    float type = saturate(c.shape.z + (w.g - 0.5) * 0.7);
    return float2(local, type);
}

// Density at p (0 outside the clouds). `detail` adds the erosion of the detail noise (skip it
// for shadow and far light samples).
float cloudDensity(CloudData c, Texture2D<float4> weatherMap, Texture3D<float4> baseNoise, Texture3D<float4> detailNoise,
                   SamplerState repeatSampler, float3 p, float altitude, bool detail)
{
    float hf = (altitude - c.layer.x) * c.layer.w;
    if (hf <= 0.0 || hf >= 1.0) return 0.0;
    float2 w = cloudWeather(c, weatherMap, repeatSampler, p);
    if (w.x <= 0.002) return 0.0;
    float profile = cloudProfile(hf, w.y);
    if (profile <= 0.0) return 0.0;

    float3 bp = float3(p.x + c.detailOffset.z, altitude, p.z + c.detailOffset.w) * c.scale.y;
    float4 n = baseNoise.SampleLevel(repeatSampler, bp, 0);
    float fbm = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    float base = cloudRemap(n.r, -(1.0 - fbm), 1.0, 0.0, 1.0);
    base *= profile;
    // Coverage carves the shapes: low coverage keeps only their densest cores.
    float cloud = saturate(cloudRemap(base, 1.0 - w.x, 1.0, 0.0, 1.0)) * saturate(w.x * 3.0);
    if (cloud <= 0.0) return 0.0;
    if (detail && c.detailOffset.y != 0.0)
    {
        float3 dp = (float3(p.x + c.offset.z, altitude + c.detailOffset.x, p.z + c.offset.w)) * c.scale.z;
        float3 dn = detailNoise.SampleLevel(repeatSampler, dp, 0).rgb;
        float dfbm = dn.r * 0.625 + dn.g * 0.25 + dn.b * 0.125;
        // Wispy at the base, billowy higher up.
        float mod = lerp(dfbm, 1.0 - dfbm, saturate(hf * 6.0));
        cloud = saturate(cloudRemap(cloud, mod * c.scale.w, 1.0, 0.0, 1.0));
    }
    return cloud;
}

// ---- Lighting ------------------------------------------------------------------------------
float cloudHG(float cosTheta, float g)
{
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * CLOUD_PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

// Sun light scattered toward the viewer at a sample whose optical depth toward the sun is
// `od`: three octaves of the multiple-scattering approximation (each scatters half as much,
// is half as attenuated and half as anisotropic), with the dual-lobe phase (a bright silver
// lining toward the sun, some back scattering) and a powder term (dark rims seen away from the
// sun, where little light has scattered yet).
float cloudSunScattering(float od, float cosTheta, float localDensity, float msStrength)
{
    float sum = 0.0;
    float a = 1.0, b = 1.0, cc = 1.0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float phase = lerp(cloudHG(cosTheta, 0.8 * cc), cloudHG(cosTheta, -0.25 * cc), 0.3);
        sum += a * phase * exp(-od * b);
        a *= 0.65 * msStrength;
        b *= 0.4;
        cc *= 0.55;
    }
    float powder = 1.0 - exp(-localDensity * 2.0);
    float powderWeight = lerp(1.0, powder, saturate(-cosTheta * 0.5 + 0.6));
    return sum * lerp(1.0, powderWeight, 0.7);
}

// Optical depth toward the sun from p: `steps` samples over segments growing by 1.8x from
// `stepLength` (the first two with the detail erosion).
float cloudLightOpticalDepth(CloudData c, Texture2D<float4> weatherMap, Texture3D<float4> baseNoise,
                             Texture3D<float4> detailNoise, SamplerState repeatSampler, float3 p, float3 toSun,
                             float stepLength, uint steps, bool detail)
{
    float od = 0.0;
    float t = 0.0;
    float seg = stepLength;
    for (uint i = 0; i < steps; ++i)
    {
        float3 q = p + toSun * (t + seg * 0.5);
        float alt = cloudAltitude(c, q);
        if (alt > c.layer.y) break;
        od += cloudDensity(c, weatherMap, baseNoise, detailNoise, repeatSampler, q, alt, detail && i < 2) * seg;
        t += seg;
        seg *= 1.8;
    }
    // Half the view extinction: the octaves below underestimate how much light multiple
    // scattering carries into a cloud (bright, not grey, cumulus).
    return od * c.shape.y * 0.5;
}

// Marches the layer along dir from the camera (altitude c.camera.w), up to `limit` metres.
// Returns rgb in-scattered radiance and a transmittance; `distance` = the transmittance-weighted
// distance of the clouds (or the middle of the segment when there are none).
float4 cloudMarch(CloudData c, Texture2D<float4> weatherMap, Texture3D<float4> baseNoise, Texture3D<float4> detailNoise,
                  SamplerState repeatSampler, float3 dir, float limit, float jitter, bool detail, out float distance)
{
    float tStart = 0.0, tEnd = 0.0;
    distance = c.layer.x;
    if (c.shape.x <= 0.0 || !cloudLayerSegment(c, c.camera.w, dir, tStart, tEnd) || tStart >= limit)
    {
        distance = max(tStart, c.layer.x);
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    tEnd = min(min(tEnd, tStart + c.march.z), limit);
    float path = tEnd - tStart;
    float thickness = c.layer.y - c.layer.x;
    float steps = floor(lerp(c.march.x, c.march.y, saturate(path / (thickness * 6.0))));
    float dt = path / steps;
    float t = tStart + dt * jitter;

    float3 camera = c.camera.xyz;
    float3 toSun = c.sunDirection.xyz;
    float cosTheta = dot(dir, toSun);
    float lightStep = thickness / 110.0;
    uint lightSteps = uint(c.march.w);
    float ext = c.shape.y;
    float darkness = c.shape.w;
    float3 S = 0.0;
    float T = 1.0;
    float weightedT = 0.0;
    uint count = uint(steps);
    for (uint i = 0; i < count; ++i)
    {
        float3 p = camera + dir * t;
        float alt = cloudAltitude(c, p);
        float density = cloudDensity(c, weatherMap, baseNoise, detailNoise, repeatSampler, p, alt, detail);
        if (density > 0.002)
        {
            float hf = saturate((alt - c.layer.x) * c.layer.w);
            float sigma = density * ext;
            float od = cloudLightOpticalDepth(c, weatherMap, baseNoise, detailNoise, repeatSampler, p, toSun, lightStep,
                                              lightSteps, detail);
            float sun = cloudSunScattering(od, cosTheta, sigma * 40.0, c.ambientTop.w);
            // Dark bases: rain-bearing clouds are thick and lose most light before their underside.
            float base = lerp(1.0, 0.25 + 0.75 * hf * hf, darkness);
            float3 ambient = lerp(c.ambientBottom.rgb, c.ambientTop.rgb, saturate(hf * 1.2 + 0.1)) *
                             lerp(1.0, 0.45 + 0.55 * hf, darkness);
            // Sunlight scattered many times inside the layer reaches the shaded parts from above.
            float3 inner = c.sunColor.rgb * (0.08 * (0.3 + 0.7 * hf) * (1.0 - 0.8 * darkness));
            float3 source = c.sunColor.rgb * sun * base + ambient + inner;
            if (c.lightning.w > 0.0)
            {
                float3 toFlash = p - c.lightning.xyz;
                source += float3(0.85, 0.9, 1.0) * c.lightning.w * exp(-dot(toFlash, toFlash) / (2200.0 * 2200.0));
            }
            float Tstep = exp(-sigma * dt);
            float absorbed = T * (1.0 - Tstep);
            S += source * absorbed;
            weightedT += t * absorbed;
            T *= Tstep;
            if (T < 0.01) break;
        }
        t += dt;
    }
    float cover = 1.0 - T;
    distance = cover > 1e-3 ? weightedT / cover : tStart + path * 0.5;
    return float4(S, T);
}

// Aerial perspective over a cloud result: the air in front of clouds `distance` metres away
// scatters the sky's light (`sky`: the sky's radiance in that direction) over them.
float4 cloudHaze(CloudData c, float4 result, float distance, float3 sky)
{
    float haze = 1.0 - exp(-distance / c.frame.w);
    return float4(result.rgb * (1.0 - haze) + sky * (1.0 - result.a) * haze, result.a);
}
