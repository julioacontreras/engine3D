// Mesh-surface particle emission (README "Particles", ParticleMesh.h): particle_sim.slang
// compiled with PARTICLE_EMIT_MESH, which binds the emission triangle table and the mesh's
// vertices in place of the stats and ribbon buffers and keeps only the particleEmitMesh kernel.
#define PARTICLE_EMIT_MESH 1
#include "particle_sim.slang"
