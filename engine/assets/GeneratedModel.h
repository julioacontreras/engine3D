#pragma once

// Models made from CPU mesh data instead of a glTF file (Phase 11: fracture chunks). Pure CPU
// code, allocates: load time only (the destruction system's fracture job, the asset pipeline's
// finishing job), never in the frame loop.
//
// A fractured model is ONE generated model with one mesh per chunk (ModelData::meshes[i] =
// chunk i, named "chunk_<i>"), so a chunk entity draws it with MeshRenderer{handle,
// mesh_index = i}: one upload, one vertex buffer and one ray-tracing structure for all the
// pieces of a source model. Each chunk mesh is drawn in its own space, centred on
// GeneratedMesh::pivot (the renderer removes ModelMesh::node_world = translate(pivot)), so the
// chunk entity's transform is its rigid body's transform (place the body at the pivot).
//
// Materials: build_fracture_model() copies every material of the source model, so the chunks'
// outside keeps the original look, and appends one interior material for the cut faces. The
// generated model has no textures of its own: ModelData::texture_model names the source model
// and the renderer shares that model's GPU textures (nothing is uploaded twice; the textures
// stay alive while either model uses them).
//
// Usage (destruction system, on a worker while the scene loads):
//
//   ModelData data;
//   std::string error;
//   if (!build_fracture_model(*source_slot->model, source_handle, desc.interior_material,
//                             std::move(chunks), data, error, &warning)) { ... }
//   // main thread:
//   ModelHandle h = assets.add_generated_model(name, std::move(data), error);
//   // chunk i: MeshRenderer{.mesh_index = i, .handle = h}, Transform at chunks[i].pivot.
//
// AssetManager::add_generated_model finishes the model on the job system like a glTF load
// (bounds, geometry hash, LODs, vertex order) and the renderer uploads it with the scene
// (SceneRenderAssets) on the background queue.

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "assets/AssetHandle.h"
#include "assets/GltfLoader.h"

namespace engine {

// Triangles of one material inside a GeneratedMesh.
struct GeneratedMeshPart {
    // Material index in the generated model. With build_fracture_model(): the source model's
    // material index for outside faces, or kInteriorMaterial for the cut faces.
    std::uint32_t material = 0;
    std::vector<std::uint32_t> indices;  // triangle list into GeneratedMesh::vertices
};

// One mesh of a generated model (one fracture chunk).
struct GeneratedMesh {
    std::string name;  // ModelMesh::name; empty = "chunk_<index>"
    // Vertices in the source model's space (as ModelData of the source: node transforms baked
    // in). A tangent of (0, 0, 0, 0) means "generate it": tangents are generated with
    // MikkTSpace for every part whose material has a normal map and has such a vertex.
    std::vector<MeshVertex> vertices;
    std::vector<GeneratedMeshPart> parts;
    // Origin of the mesh's own space, in source model space: the chunk's centre of mass (where
    // its rigid body sits). MeshRenderer draws the mesh relative to it.
    glm::vec3 pivot{0.0f};
};

// Material index of the interior faces for build_fracture_model(): resolved to
// source.materials.size() (the appended interior material).
inline constexpr std::uint32_t kInteriorMaterial = ~0u;

// The interior material for `source`: a copy of the source material named `name` (its textures
// stay those of the source model), or, when `name` is empty or not found, a plain rough
// dielectric whose colour is the average colour of the source's first material (factor times
// its base colour texture's average, when that texture is still decoded as RGBA8), darkened a
// little (broken stone or wood is darker and rougher than its weathered surface). `found` (optional)
// says whether `name` named a material.
ModelMaterial fracture_interior_material(const ModelData& source, std::string_view name, bool* found = nullptr);

// Builds the ModelData of a fractured model from the source model's CPU data and the chunk
// meshes (consumed). Materials: the source's, then the interior one (fracture_interior_material).
// Textures: none; out.texture_model = `source_handle` (the renderer shares the source's GPU
// textures; AssetManager::add_generated_model checks it). One primitive per (chunk, part) with its
// own vertex range; tangents generated where needed (see GeneratedMesh::vertices). LODs are not
// made here (add_generated_model does). False + `error` for empty input, indices out of range or
// a part with a bad material index. `warning` (optional): set when `interior_material` names no
// material of the source (the plain interior is used).
bool build_fracture_model(const ModelData& source, ModelHandle source_handle, std::string_view interior_material,
                          std::vector<GeneratedMesh>&& chunks, ModelData& out, std::string& error,
                          std::string* warning = nullptr);

// Builds a generated model from meshes and materials directly (no source model): `materials`
// may not reference textures (`out.textures` stays empty) unless `texture_model` is set, then
// their texture indices index that model's textures. Same rules as build_fracture_model.
bool build_generated_model(std::vector<GeneratedMesh>&& meshes, std::vector<ModelMaterial> materials,
                           ModelHandle texture_model, ModelData& out, std::string& error);

// What the asset pipeline does to a generated model before the renderer sees it (on a worker;
// AssetManager::add_generated_model): checks the tables (primitive ranges, materials, meshes,
// texture indices), computes primitive and model bounds and the geometry hash, then the LODs
// and vertex order (assets/MeshLod.h) when `generate_lods`. False + `error` if the data is not
// drawable.
bool finish_generated_model(
    ModelData& model, bool generate_lods,
    const std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)>& parallel_for,
    std::string& error);

}  // namespace engine
