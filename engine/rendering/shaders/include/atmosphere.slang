// Physically based atmosphere (Hillaire 2020, "A Scalable and Production Ready Sky and
// Atmosphere Rendering Technique"): Rayleigh and Mie scattering, ozone absorption, a
// spherical planet; transmittance and multiple-scattering LUTs computed once, a sky-view
// LUT and an aerial-perspective volume per frame. Distances in km, planet centre at the
// origin of "atmosphere space" (world +Y up, the scene's ground at the bottom radius).
// Must match rendering/Atmosphere.h (AtmosphereData and the CPU reference functions).
#pragma once

static const float ATMO_PI = 3.14159265358979;

struct AtmosphereData
{
    float4 radii;           // x bottom radius, y top radius (km), z camera altitude (km), w world units -> km
    float4 rayleigh;        // rgb scattering (1/km), w -1 / scale height (1/km)
    float4 mie;             // x scattering, y extinction (1/km), z -1 / scale height, w phase g
    float4 ozone;           // rgb absorption (1/km), w centre altitude (km)
    float4 ozoneAlbedo;     // x half width (km), yzw ground albedo
    float4 sunDirection;    // xyz toward the sun (world), w cos of the sun's angular radius
    float4 sunIlluminance;  // rgb illuminance at the top of the atmosphere, w sun disk on
    float4 camera;          // xyz camera in atmosphere space (km)
    float4 lut;             // xy sky-view LUT size, z aerial-perspective slices, w aerial max distance (km)
    float4 hdri;            // x HDRI blend weight (0 = atmosphere only), y HDRI scale, z background scale
    float4x4 invViewProj;   // unjittered, for aerial-perspective froxel directions
};

// ---- Geometry --------------------------------------------------------------------------------
// Distance along the ray to the sphere of radius R around the origin, or -1 when missed
// (the nearest intersection in front of the origin).
float raySphere(float3 o, float3 d, float R)
{
    float b = dot(o, d);
    float c = dot(o, o) - R * R;
    float disc = b * b - c;
    if (disc < 0.0) return -1.0;
    float s = sqrt(disc);
    float t0 = -b - s;
    float t1 = -b + s;
    if (t0 >= 0.0) return t0;
    if (t1 >= 0.0) return t1;
    return -1.0;
}

// ---- Media ---------------------------------------------------------------------------------------
struct Medium
{
    float3 scatteringRayleigh;
    float scatteringMie;
    float3 extinction;
};

Medium sampleMedium(AtmosphereData a, float altitude)
{
    altitude = max(altitude, 0.0);
    float densityR = exp(altitude * a.rayleigh.w);
    float densityM = exp(altitude * a.mie.z);
    float densityO = max(0.0, 1.0 - abs(altitude - a.ozone.w) / a.ozoneAlbedo.x);
    Medium m;
    m.scatteringRayleigh = a.rayleigh.rgb * densityR;
    m.scatteringMie = a.mie.x * densityM;
    m.extinction = m.scatteringRayleigh + a.mie.y * densityM + a.ozone.rgb * densityO;
    return m;
}

float phaseRayleigh(float cosTheta)
{
    return 3.0 / (16.0 * ATMO_PI) * (1.0 + cosTheta * cosTheta);
}

// Cornette-Shanks (a normalized Henyey-Greenstein variant with a Rayleigh-like term).
float phaseMie(float cosTheta, float g)
{
    float g2 = g * g;
    float k = 3.0 / (8.0 * ATMO_PI) * (1.0 - g2) / (2.0 + g2);
    return k * (1.0 + cosTheta * cosTheta) / pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5);
}

// ---- Transmittance LUT parameterization (Bruneton 2017) --------------------------------------------
float2 transmittanceUv(AtmosphereData a, float r, float mu)
{
    float bottom = a.radii.x, top = a.radii.y;
    float H = sqrt(top * top - bottom * bottom);
    float rho = sqrt(max(r * r - bottom * bottom, 0.0));
    float disc = r * r * (mu * mu - 1.0) + top * top;
    float d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
    float dMin = top - r;
    float dMax = rho + H;
    return float2((d - dMin) / max(dMax - dMin, 1e-6), rho / H);
}

void transmittanceRMu(AtmosphereData a, float2 uv, out float r, out float mu)
{
    float bottom = a.radii.x, top = a.radii.y;
    float H = sqrt(top * top - bottom * bottom);
    float rho = H * uv.y;
    r = sqrt(rho * rho + bottom * bottom);
    float dMin = top - r;
    float dMax = rho + H;
    float d = dMin + uv.x * (dMax - dMin);
    mu = d == 0.0 ? 1.0 : (H * H - rho * rho - d * d) / (2.0 * r * d);
    mu = clamp(mu, -1.0, 1.0);
}

float3 sampleTransmittance(AtmosphereData a, Texture2D<float4> lut, SamplerState s, float r, float mu)
{
    return lut.SampleLevel(s, transmittanceUv(a, r, mu), 0).rgb;
}

// Transmittance from a point toward the sun, zero when the planet is in the way.
float3 sunTransmittance(AtmosphereData a, Texture2D<float4> lut, SamplerState s, float3 p, float3 sunDir)
{
    float r = length(p);
    float3 up = p / r;
    float mu = dot(up, sunDir);
    if (raySphere(p, sunDir, a.radii.x) > 0.0) return 0.0;
    return sampleTransmittance(a, lut, s, r, mu);
}

// ---- Multiple scattering LUT: x = sun cos zenith in [-1, 1], y = altitude fraction -------------------
float2 multiScatteringUv(AtmosphereData a, float r, float sunCosZenith)
{
    return float2(sunCosZenith * 0.5 + 0.5, saturate((r - a.radii.x) / (a.radii.y - a.radii.x)));
}

// ---- Scattering integral along a ray -----------------------------------------------------------------
struct ScatteringResult
{
    float3 luminance;      // in-scattered radiance per unit of sun illuminance
    float3 transmittance;  // along the ray
};

// Integrates single scattering (with the transmittance LUT) plus multiple scattering
// (from the multi-scattering LUT) from `p` along `d` over [0, tMax] (clamped to the
// atmosphere), in `steps` segments. Light comes from `sunDir` with unit illuminance.
ScatteringResult integrateScattering(AtmosphereData a, Texture2D<float4> transmittanceLut,
                                     Texture2D<float4> multiScatteringLut, SamplerState s, float3 p, float3 d,
                                     float3 sunDir, float tMax, float steps, bool addGround)
{
    ScatteringResult result;
    result.luminance = 0.0;
    result.transmittance = 1.0;
    float bottom = a.radii.x, top = a.radii.y;
    float r = length(p);
    // Enter the atmosphere if outside.
    float tStart = 0.0;
    if (r > top)
    {
        float tTop = raySphere(p, d, top);
        if (tTop < 0.0) return result;
        tStart = tTop;
    }
    float tGround = raySphere(p, d, bottom);
    float tTopExit = raySphere(p + d * (tStart + 1e-3), d, top) + tStart + 1e-3;
    float tEnd = tGround > 0.0 ? tGround : tTopExit;
    tEnd = min(tEnd, tMax);
    if (tEnd <= tStart) return result;

    float cosTheta = dot(d, sunDir);
    float pr = phaseRayleigh(cosTheta);
    float pm = phaseMie(cosTheta, a.mie.w);
    float dt = (tEnd - tStart) / steps;
    float3 T = 1.0;
    float3 L = 0.0;
    for (float i = 0.0; i < steps; i += 1.0)
    {
        float t = tStart + (i + 0.3) * dt;
        float3 x = p + d * t;
        float rx = length(x);
        Medium m = sampleMedium(a, rx - bottom);
        float3 up = x / rx;
        float sunCos = dot(up, sunDir);
        float3 Tsun = sunTransmittance(a, transmittanceLut, s, x, sunDir);
        float3 ms = multiScatteringLut.SampleLevel(s, multiScatteringUv(a, rx, sunCos), 0).rgb;
        float3 scattering = m.scatteringRayleigh + m.scatteringMie;
        float3 S = (m.scatteringRayleigh * pr + m.scatteringMie * pm) * Tsun + scattering * ms;
        // Analytic integration over the segment (energy conserving; Hillaire 2015).
        float3 Tstep = exp(-m.extinction * dt);
        float3 Sint = (S - S * Tstep) / max(m.extinction, 1e-6);
        L += T * Sint;
        T *= Tstep;
    }
    if (addGround && tGround > 0.0 && tGround <= tMax)
    {
        float3 x = p + d * tGround;
        float3 n = normalize(x);
        float3 Tsun = sampleTransmittance(a, transmittanceLut, s, length(x), dot(n, sunDir));
        L += T * Tsun * saturate(dot(n, sunDir)) * a.ozoneAlbedo.yzw / ATMO_PI;
    }
    result.luminance = L;
    result.transmittance = T;
    return result;
}

// ---- Sky-view LUT parameterization --------------------------------------------------------------
// u: azimuth from the sun in [0, pi] (the sky is symmetric about the sun's vertical plane),
// u = sqrt(azimuth / pi) for more resolution near the sun. v: view zenith angle, horizon at
// v = 0.5, v = 0.5 (1 - sqrt(1 - theta / thetaHorizon)) above it and 0.5 (1 + sqrt(...)) below,
// for more resolution near the horizon.
float skyViewHorizonZenith(AtmosphereData a, float r, out float beta)
{
    float cosBeta = sqrt(max(r * r - a.radii.x * a.radii.x, 0.0)) / r;
    beta = acos(clamp(cosBeta, -1.0, 1.0));
    return ATMO_PI - beta;
}

float2 skyViewUv(AtmosphereData a, float r, float viewZenith, float azimuth)
{
    float beta;
    float zh = skyViewHorizonZenith(a, r, beta);
    float v;
    if (viewZenith < zh)
        v = 0.5 * (1.0 - sqrt(saturate(1.0 - viewZenith / zh)));
    else
        v = 0.5 * (1.0 + sqrt(saturate((viewZenith - zh) / max(beta, 1e-4))));
    float u = sqrt(saturate(azimuth / ATMO_PI));
    // Texel centres: keep the samples inside the first and last texel centres.
    float2 size = a.lut.xy;
    return (float2(u, v) * (size - 1.0) + 0.5) / size;
}

void skyViewAngles(AtmosphereData a, float r, float2 uv, out float viewZenith, out float azimuth)
{
    float2 size = a.lut.xy;
    uv = (uv * size - 0.5) / (size - 1.0);
    float beta;
    float zh = skyViewHorizonZenith(a, r, beta);
    if (uv.y < 0.5)
    {
        float t = 1.0 - 2.0 * uv.y;
        viewZenith = zh * (1.0 - t * t);
    }
    else
    {
        float t = 2.0 * uv.y - 1.0;
        viewZenith = zh + beta * t * t;
    }
    azimuth = uv.x * uv.x * ATMO_PI;
}

// Direction in world space from view zenith and azimuth relative to the sun's azimuth.
float3 skyViewDirection(float3 sunDir, float viewZenith, float azimuth)
{
    float2 sunH = sunDir.xz;
    float len = length(sunH);
    sunH = len > 1e-5 ? sunH / len : float2(0.0, 1.0);
    float sinZ = sin(viewZenith);
    float ca = cos(azimuth), sa = sin(azimuth);
    float2 h = float2(sunH.x * ca - sunH.y * sa, sunH.x * sa + sunH.y * ca);
    return float3(h.x * sinZ, cos(viewZenith), h.y * sinZ);
}

// Azimuth of `dir` relative to the sun's azimuth, in [0, pi].
float azimuthFromSun(float3 sunDir, float3 dir)
{
    float2 a = sunDir.xz, b = dir.xz;
    float la = length(a), lb = length(b);
    if (la < 1e-5 || lb < 1e-5) return 0.0;
    return acos(clamp(dot(a / la, b / lb), -1.0, 1.0));
}

// Camera in atmosphere space (km).
float3 atmosphereCamera(AtmosphereData a)
{
    return a.camera.xyz;
}

// Sky radiance (sun illuminance applied) from the sky-view LUT for a world direction seen
// from the camera.
float3 skyFromLut(AtmosphereData a, Texture2D<float4> skyView, SamplerState s, float3 dir)
{
    float3 cam = atmosphereCamera(a);
    float r = length(cam);
    float viewZenith = acos(clamp(dir.y, -1.0, 1.0));
    float az = azimuthFromSun(a.sunDirection.xyz, dir);
    return skyView.SampleLevel(s, skyViewUv(a, r, viewZenith, az), 0).rgb;
}

// Sun disk radiance (with limb darkening) for a direction, zero outside the disk or below
// the horizon.
float3 sunDisk(AtmosphereData a, Texture2D<float4> transmittanceLut, SamplerState s, float3 dir)
{
    float cosAngle = dot(dir, a.sunDirection.xyz);
    float cosRadius = a.sunDirection.w;
    if (a.sunIlluminance.w == 0.0 || cosAngle < cosRadius) return 0.0;
    float3 cam = atmosphereCamera(a);
    if (raySphere(cam, dir, a.radii.x) > 0.0) return 0.0;
    float3 T = sampleTransmittance(a, transmittanceLut, s, length(cam), dot(normalize(cam), dir));
    float sinRadius = sqrt(max(1.0 - cosRadius * cosRadius, 1e-12));
    float solidAngle = 2.0 * ATMO_PI * (1.0 - cosRadius);
    // Limb darkening (Neckel and Labs, simplified): centre brighter than the edge.
    float x = saturate(sqrt(max(1.0 - cosAngle * cosAngle, 0.0)) / sinRadius);
    float mu = sqrt(max(1.0 - x * x, 0.0));
    float limb = 1.0 - 0.6 * (1.0 - mu);
    // Normalized so the disk integrates to the illuminance (mean limb factor 0.8).
    float3 radiance = a.sunIlluminance.rgb * T * (limb / 0.8) / solidAngle;
    return min(radiance, 30000.0);  // stay well inside RGBA16F
}
