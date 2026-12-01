#pragma once

// A small handcrafted skinned glTF for the animation tests: written by the test into a
// game folder (rig.gltf + rig.bin), no external assets.
//
//   node 0 "armature"  translation (0, 0, 0)          children [1]   (not a joint: an ancestor)
//   node 1 "hip"       translation (0, 1, 0)          children [2]   joint 0
//   node 2 "head"      translation (0, 1, 0)                         joint 1
//   node 3 "body"      mesh 0, skin 0, translation (5, 0, 0) (ignored: the mesh is skinned)
//   scene: [0, 3]
//   skin 0: joints [1, 2], inverse bind matrices translate(0, -1, 0), translate(0, -2, 0)
//   mesh 0: one triangle (0,1,0) (1,1,0) (0,2,0), no normals (flat normals are generated),
//           JOINTS_0 as unsigned bytes [0], [0, 1], [1]; WEIGHTS_0 [1], [0.5, 0.5], [1]
//   animations:
//     "Bend"  hip rotation, LINEAR, t = 0, 1: identity -> 90 degrees about +Z
//     "Step"  head translation, STEP, t = 0, 0.5, 1: (0,1,0) (0,2,0) (0,3,0)
//     "Cubic" hip translation, CUBICSPLINE, t = 0, 1: (0,1,0) -> (0,3,0), zero tangents

#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "TempGameFolder.h"

namespace engine::test {

class GltfBuffer {
public:
    // Appends `count` elements and returns the new accessor's index.
    template <typename T>
    std::uint32_t add(const std::vector<T>& data, std::uint32_t count, int component_type, const char* type,
                      const std::string& extra = {}) {
        while (bin_.size() % 4 != 0) bin_.push_back(0);
        const std::size_t offset = bin_.size();
        const std::size_t bytes = data.size() * sizeof(T);
        bin_.resize(offset + bytes);
        std::memcpy(bin_.data() + offset, data.data(), bytes);
        const auto index = static_cast<std::uint32_t>(accessors_.size());
        views_.push_back(std::format(R"({{ "buffer": 0, "byteOffset": {}, "byteLength": {} }})", offset, bytes));
        accessors_.push_back(std::format(R"({{ "bufferView": {}, "componentType": {}, "count": {}, "type": "{}"{} }})",
                                         index, component_type, count, type, extra));
        return index;
    }

    std::string json_tail(const std::string& bin_name) const {
        std::string views, accessors;
        for (const std::string& v : views_) views += (views.empty() ? "" : ", ") + v;
        for (const std::string& a : accessors_) accessors += (accessors.empty() ? "" : ", ") + a;
        return std::format(R"("buffers": [{{ "uri": "{}", "byteLength": {} }}], "bufferViews": [{}], "accessors": [{}])",
                           bin_name, bin_.size(), views, accessors);
    }
    const std::vector<std::uint8_t>& bin() const { return bin_; }

private:
    std::vector<std::uint8_t> bin_;
    std::vector<std::string> views_;
    std::vector<std::string> accessors_;
};

inline constexpr int kFloat = 5126, kUnsignedByte = 5121, kUnsignedShort = 5123;

// Writes `<dir>/rig.gltf` and `<dir>/rig.bin` into `game`.
inline void write_test_rig(const TempGameFolder& game, const std::string& dir = "assets") {
    GltfBuffer b;
    const std::uint32_t positions = b.add(std::vector<float>{0, 1, 0, 1, 1, 0, 0, 2, 0}, 3, kFloat, "VEC3",
                                          R"(, "min": [0, 1, 0], "max": [1, 2, 0])");
    const std::uint32_t joints = b.add(std::vector<std::uint8_t>{0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0}, 3, kUnsignedByte, "VEC4");
    const std::uint32_t weights =
        b.add(std::vector<float>{1, 0, 0, 0, 0.5f, 0.5f, 0, 0, 1, 0, 0, 0}, 3, kFloat, "VEC4");
    const std::uint32_t indices = b.add(std::vector<std::uint16_t>{0, 1, 2, 0}, 3, kUnsignedShort, "SCALAR");
    const std::uint32_t ibm = b.add(std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1,  //
                                                       1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -2, 0, 1},
                                    2, kFloat, "MAT4");
    const float s = std::sqrt(0.5f);
    const std::uint32_t t01 = b.add(std::vector<float>{0, 1}, 2, kFloat, "SCALAR", R"(, "min": [0], "max": [1])");
    const std::uint32_t bend = b.add(std::vector<float>{0, 0, 0, 1, 0, 0, s, s}, 2, kFloat, "VEC4");
    const std::uint32_t t3 = b.add(std::vector<float>{0, 0.5f, 1}, 3, kFloat, "SCALAR", R"(, "min": [0], "max": [1])");
    const std::uint32_t step = b.add(std::vector<float>{0, 1, 0, 0, 2, 0, 0, 3, 0}, 3, kFloat, "VEC3");
    const std::uint32_t cubic =
        b.add(std::vector<float>{0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0}, 6, kFloat, "VEC3");

    const std::string text = std::format(R"({{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [{{ "nodes": [0, 3] }}],
  "nodes": [
    {{ "name": "armature", "children": [1] }},
    {{ "name": "hip", "translation": [0, 1, 0], "children": [2] }},
    {{ "name": "head", "translation": [0, 1, 0] }},
    {{ "name": "body", "mesh": 0, "skin": 0, "translation": [5, 0, 0] }}
  ],
  "skins": [{{ "joints": [1, 2], "inverseBindMatrices": {} }}],
  "meshes": [{{ "name": "body", "primitives": [{{ "attributes": {{ "POSITION": {}, "JOINTS_0": {}, "WEIGHTS_0": {} }},
                                                 "indices": {} }}] }}],
  "animations": [
    {{ "name": "Bend", "channels": [{{ "sampler": 0, "target": {{ "node": 1, "path": "rotation" }} }}],
      "samplers": [{{ "input": {}, "output": {}, "interpolation": "LINEAR" }}] }},
    {{ "name": "Step", "channels": [{{ "sampler": 0, "target": {{ "node": 2, "path": "translation" }} }}],
      "samplers": [{{ "input": {}, "output": {}, "interpolation": "STEP" }}] }},
    {{ "name": "Cubic", "channels": [{{ "sampler": 0, "target": {{ "node": 1, "path": "translation" }} }}],
      "samplers": [{{ "input": {}, "output": {}, "interpolation": "CUBICSPLINE" }}] }}
  ],
  {}
}})",
                                         ibm, positions, joints, weights, indices, t01, bend, t3, step, t01, cubic,
                                         b.json_tail("rig.bin"));
    game.write(dir + "/rig.gltf", text);
    game.write(dir + "/rig.bin", std::string(reinterpret_cast<const char*>(b.bin().data()), b.bin().size()));
}

}  // namespace engine::test
