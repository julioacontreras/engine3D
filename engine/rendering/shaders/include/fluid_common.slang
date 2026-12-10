// Particle fluid (Phase 9d; README "Fluid"): data layout and math shared by the simulation
// (fluid_simulate.slang) and the screen-space renderer (fluid_render.slang). The solver's math
// mirrors simulation/FluidSolver.cpp (the CPU reference) line for line.
//
// Buffers (one of each, created at the scene commit):
//   work  (float4): two particle arrays (ping-pong across the counting sort), each three arrays
//                   of `capacity` float4 (structure of arrays: x position + foam, v velocity +
//                   density, p position at the start of the last step), two predicted-position
//                   arrays (Jacobi ping-pong; w holds the particle's lambda during the solve), the
//                   vorticity and the lambda / density array
//   grid  (uint):   the state block (counts, indirect arguments, body impulses), then per cell
//                   the counts and starts of the counting sort, the scan's block sums, and per
//                   particle its cell and rank
//   input (float4): this frame's upload: collision shapes, spawn batches, impulses, drains
#pragma once

static const float kFluidPi = 3.14159265358979;

// ---- State block (grid buffer, uint indices) ------------------------------------------------
static const uint kStateAlive = 0u;
static const uint kStateDropped = 1u;
static const uint kStateSpawnBase = 2u;
static const uint kStateSpray = 3u;
static const uint kStateTop = 4u;          // highest particle above the domain floor, float bits
static const uint kStateDispatch = 8u;     // 3 x uint: groups of the per-particle dispatches
static const uint kStateDraw = 12u;        // DrawIndexedIndirectArgs (5 x uint)
static const uint kStateBodies = 32u;      // kMaxShapes x 4 ints: impulses (fixed point)
static const uint kStateSize = 320u;       // uints (1280 bytes)
// Water columns (the buoyancy readback): one per grid cell of the domain's x / z footprint,
// kColumnStride uints each: [0] highest settled particle above the domain floor (float bits),
// [1] settled particles, [2..4] the sum of their velocities (fixed point, kColumnVelScale).
static const uint kColumnStride = 5u;
static const float kColumnVelScale = 1000.0;
static const float kColumnDensity = 0.4;   // rho / rho_0 from which a particle counts as water (not spray)
static const uint kFluidGroup = 128u;      // threads per group of the per-particle kernels
static const float kImpulseScale = 1000.0; // fixed point of the body impulses (1 = 1 mN s)
static const float kVorticityScale = 5.0;  // FluidSolver.h
static const uint kMaxNeighbours = 48u;    // FluidSolver.h
// Anisotropic splats (simulation/FluidAnisotropy.h, the CPU reference).
static const float kAnisoSmoothing = 0.9;
static const float kAnisoMaxRatio = 4.0;
static const uint kAnisoMinNeighbours = 6u;
static const float kAnisoMinScale = 0.35;
static const float kAnisoMaxScale = 2.5;
static const uint kInteriorNeighbours = 24u;
static const float kInteriorOffset = 0.12;
static const uint kJacobiSweeps = 5u;

// Particle array a: x at index a + i, v at a + capacity + i, p at a + 2 capacity + i.
struct FluidSimParams
{
    float4 domainMin;    // xyz world, w particle radius
    float4 domainMax;    // xyz world, w container (0 box, 1 open)
    float4 gridOrigin;   // xyz world, w cell size
    uint4 gridDims;      // xyz cells per axis, w cells
    float4 solver;       // x kernel radius h, y 1 / W_0, z eps, w s_corr strength
    float4 solver2;      // x W(dq), y lowest C (cohesion), z XSPH viscosity, w vorticity
    float4 step;         // x substep dt, y friction, z particle mass, w coupling
    float4 gravity;      // xyz, w max speed
    float4 ground;       // xy world x z of sample (0, 0), z spacing, w samples (0 = none)
    float4 foam;         // x decay factor over the substep, y generation scale, z spray density, w alpha
    uint4 counts;        // x capacity, y shapes, z impulses (first substep only), w flags (1: first substep of a step)
    uint4 work;          // x particles in, y particles out, z predicted in, w predicted out (float4 indices)
    uint4 work2;         // x vorticity, y lambda / density (float4 index; .x lambda, .y density), z anisotropy
                         // (three arrays of capacity float4: axis 0 + scale, axis 1 + scale, offset + scale 2)
    uint4 grid;          // x cell counts, y cell starts, z block sums, w cell + rank per particle (uint indices)
    uint4 input;         // x shapes, y spawn batches, z impulses, w drains (float4 indices)
    uint4 spawn;         // x batches this step, y particles this step, z drains, w clear (fluidBegin)
    uint4 scan;          // x elements (cells + 1), y blocks, z neighbour lists, w neighbour counts (uint indices)
    uint4 columns;       // x water columns in the grid buffer (uint index), y the same in the statistics, z columns
};

struct FluidSpawn
{
    float4 a;  // block: first lattice point (world), w spacing; disc: centre, w radius
    float4 b;  // xyz velocity, w kind (0 block, 1 disc)
    uint4 c;   // block: lattice points per axis; disc: x points; w first particle in the frame
    uint4 d;   // x particles, y step
};

// ---- Kernels --------------------------------------------------------------------------------
float poly6(float r2, float h)
{
    float h2 = h * h;
    if (r2 >= h2) return 0.0;
    float d = h2 - r2;
    float h3 = h * h * h;
    return 315.0 / (64.0 * kFluidPi * h3 * h3 * h3) * d * d * d;
}

float3 spikyGradient(float3 r, float len, float h)
{
    if (len >= h || len <= 1e-9) return 0.0;
    float d = h - len;
    float h3 = h * h * h;
    return r * (-45.0 / (kFluidPi * h3 * h3) * d * d / len);
}

float3 quatRotate(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 quatRotateInverse(float4 q, float3 v)
{
    return quatRotate(float4(-q.xyz, q.w), v);
}

// Collision shape: 5 float4 (simulation/FluidSolver.h CollisionShape).
//   s0 xyz position, w type (0 box, 1 sphere, 2 capsule; bits as uint)
//   s1 rotation quaternion (x, y, z, w)
//   s2 xyz size, w dynamic (uint bits)
//   s3 xyz velocity, w id
//   s4 xyz angular velocity, w unused
float shapeDistance(float4 s0, float4 s1, float4 s2, float3 p, out float3 normal)
{
    uint type = asuint(s0.w);
    if (type == 1u)
    {
        float3 d = p - s0.xyz;
        float len = length(d);
        normal = len > 1e-6 ? d / len : float3(0.0, 1.0, 0.0);
        return len - s2.x;
    }
    if (type == 2u)
    {
        float3 q = quatRotateInverse(s1, p - s0.xyz);
        float3 c = float3(0.0, clamp(q.y, -s2.y, s2.y), 0.0);
        float3 d = q - c;
        float len = length(d);
        normal = quatRotate(s1, len > 1e-6 ? d / len : float3(1.0, 0.0, 0.0));
        return len - s2.x;
    }
    float3 local = quatRotateInverse(s1, p - s0.xyz);
    float3 q = abs(local) - s2.xyz;
    float3 outside = max(q, 0.0);
    float outLen = length(outside);
    float3 sgn = float3(local.x < 0.0 ? -1.0 : 1.0, local.y < 0.0 ? -1.0 : 1.0, local.z < 0.0 ? -1.0 : 1.0);
    float3 nLocal;
    float d;
    if (outLen > 0.0)
    {
        nLocal = sgn * outside / outLen;
        d = outLen;
    }
    else
    {
        nLocal = 0.0;
        if (q.x > q.y && q.x > q.z) { nLocal.x = sgn.x; d = q.x; }
        else if (q.y > q.z) { nLocal.y = sgn.y; d = q.y; }
        else { nLocal.z = sgn.z; d = q.z; }
    }
    normal = quatRotate(s1, nLocal);
    return d;
}

// Point i of n on the unit disc (sunflower; FluidDesc.cpp disc_point).
float2 discPoint(uint i, uint n)
{
    float r = sqrt((float(i) + 0.5) / float(max(n, 1u)));
    float a = float(i) * 2.39996323;
    return float2(cos(a), sin(a)) * r;
}

uint fluidHash(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// The density constraint's gradient between particles i and j (r = x_i - x_j). Particles at the
// same point have no direction between them: the gradient is zero, the solve never separates them,
// and every particle that lands on them stays too. A box domain clamps everything that hits a
// corner to the same point, so a dam break collected a quarter of its particles in the corner cell
// (and the neighbour search over that cell cost several milliseconds). Closer than
// kCoincident x h, the pair gets an arbitrary but fixed direction, opposite for j and i
// (FluidSolver.cpp pair_gradient).
static const float kCoincident = 1e-3;

float3 pairGradient(float3 r, float r2, uint i, uint j, float h)
{
    float e = kCoincident * h;
    if (r2 >= e * e) return spikyGradient(r, sqrt(r2), h);
    uint k = fluidHash(min(i, j) * 9781u + max(i, j) * 6271u);
    float3 d = float3(float(k & 1023u), float((k >> 10) & 1023u), float((k >> 20) & 1023u)) / 1023.0 - 0.5;
    d *= e / max(length(d), 1e-3);
    return spikyGradient(i < j ? d : -d, e, h);
}
