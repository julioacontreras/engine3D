#include "rendering/vulkan/SpirvReflection.h"

#include <algorithm>
#include <format>
#include <string_view>
#include <unordered_map>

namespace engine::rhi::spirv {
namespace {

// Opcodes and enumerants used here (SPIR-V 1.6 unified specification).
constexpr std::uint32_t kMagic = 0x07230203;
constexpr std::uint16_t OpCapability = 17;
constexpr std::uint16_t OpEntryPoint = 15;
constexpr std::uint16_t OpExecutionMode = 16;
constexpr std::uint16_t OpTypeInt = 21;
constexpr std::uint16_t OpTypeFloat = 22;
constexpr std::uint16_t OpTypeVector = 23;
constexpr std::uint16_t OpTypeImage = 25;
constexpr std::uint16_t OpTypeSampler = 26;
constexpr std::uint16_t OpTypeSampledImage = 27;
constexpr std::uint16_t OpTypeArray = 28;
constexpr std::uint16_t OpTypeRuntimeArray = 29;
constexpr std::uint16_t OpTypeStruct = 30;
constexpr std::uint16_t OpTypePointer = 32;
constexpr std::uint16_t OpConstant = 43;
constexpr std::uint16_t OpVariable = 59;
constexpr std::uint16_t OpDecorate = 71;
constexpr std::uint16_t OpTypeAccelerationStructureKHR = 5341;

constexpr std::uint32_t DecorationBlock = 2;
constexpr std::uint32_t DecorationBufferBlock = 3;
constexpr std::uint32_t DecorationBinding = 33;
constexpr std::uint32_t DecorationDescriptorSet = 34;

constexpr std::uint32_t StorageUniform = 2;
constexpr std::uint32_t StorageStorageBuffer = 12;

constexpr std::uint32_t ExecutionModeLocalSize = 17;

struct TypeInfo {
    std::uint16_t op = 0;
    std::vector<std::uint32_t> operands;  // words after the result id
};

std::string read_string(std::span<const std::uint32_t> words, std::size_t& index) {
    std::string s;
    while (index < words.size()) {
        const std::uint32_t w = words[index++];
        for (int b = 0; b < 4; ++b) {
            const char c = static_cast<char>((w >> (8 * b)) & 0xFF);
            if (c == '\0') return s;
            s.push_back(c);
        }
    }
    return s;
}

Stage to_stage(std::uint32_t model) {
    switch (model) {
        case 0: return Stage::Vertex;
        case 4: return Stage::Fragment;
        case 5: return Stage::Compute;
        default: return Stage::Other;
    }
}

std::string_view capability_name(std::uint32_t cap) {
    switch (cap) {
        case 9: return "Float16";
        case 22: return "Int16";
        case 11: return "Int64";
        case 50: return "ImageQuery";
        case 55: return "StorageImageReadWithoutFormat";
        case 56: return "StorageImageWriteWithoutFormat";
        case 4427: return "DrawParameters";
        case 4472: return "RayQueryKHR";
        case 5345: return "RayTracingKHR";
        default: return {};
    }
}

}  // namespace

bool reflect(std::span<const std::uint32_t> words, Module& out, std::string& error) {
    out = {};
    if (words.size() < 5 || words[0] != kMagic) {
        error = "not a SPIR-V module (bad magic number)";
        return false;
    }
    struct RawEntry {
        std::uint32_t id;
        EntryPoint ep;
        std::vector<std::uint32_t> interface;
    };
    std::vector<RawEntry> entries;
    std::unordered_map<std::uint32_t, TypeInfo> types;
    std::unordered_map<std::uint32_t, std::uint32_t> constants;  // id -> 32-bit value
    struct Var {
        std::uint32_t pointer_type = 0;
        std::uint32_t storage = 0;
    };
    std::unordered_map<std::uint32_t, Var> variables;
    std::unordered_map<std::uint32_t, std::uint32_t> binding_of, set_of;
    std::unordered_map<std::uint32_t, std::uint32_t> block_kind;  // struct id -> Block / BufferBlock

    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t first = words[i];
        const std::uint16_t op = static_cast<std::uint16_t>(first & 0xFFFF);
        const std::uint16_t count = static_cast<std::uint16_t>(first >> 16);
        if (count == 0 || i + count > words.size()) {
            error = std::format("malformed instruction at word {}", i);
            return false;
        }
        const std::span<const std::uint32_t> ins = words.subspan(i, count);
        switch (op) {
            case OpCapability:
                if (count >= 2) {
                    if (const std::string_view n = capability_name(ins[1]); !n.empty()) out.capabilities.emplace_back(n);
                }
                break;
            case OpEntryPoint: {
                if (count < 4) break;
                RawEntry e;
                e.ep.stage = to_stage(ins[1]);
                e.id = ins[2];
                std::size_t k = 3;
                e.ep.name = read_string(ins, k);
                for (; k < ins.size(); ++k) e.interface.push_back(ins[k]);
                entries.push_back(std::move(e));
                break;
            }
            case OpExecutionMode:
                if (count >= 6 && ins[2] == ExecutionModeLocalSize) {
                    for (RawEntry& e : entries) {
                        if (e.id == ins[1]) e.ep.local_size = {ins[3], ins[4], ins[5]};
                    }
                }
                break;
            case OpDecorate:
                if (count >= 3) {
                    const std::uint32_t target = ins[1], deco = ins[2];
                    if (deco == DecorationBinding && count >= 4) binding_of[target] = ins[3];
                    if (deco == DecorationDescriptorSet && count >= 4) set_of[target] = ins[3];
                    if (deco == DecorationBlock || deco == DecorationBufferBlock) block_kind[target] = deco;
                }
                break;
            case OpConstant:
                if (count >= 4) constants[ins[2]] = ins[3];
                break;
            case OpVariable:
                if (count >= 4) variables[ins[2]] = Var{ins[1], ins[3]};
                break;
            case OpTypeInt:
            case OpTypeFloat:
            case OpTypeVector:
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
            case OpTypeArray:
            case OpTypeRuntimeArray:
            case OpTypeStruct:
            case OpTypeAccelerationStructureKHR:
                if (count >= 2) {
                    TypeInfo t;
                    t.op = op;
                    t.operands.assign(ins.begin() + 2, ins.end());
                    types[ins[1]] = std::move(t);
                }
                break;
            case OpTypePointer:
                if (count >= 4) {
                    TypeInfo t;
                    t.op = op;
                    t.operands = {ins[2], ins[3]};  // storage class, pointee
                    types[ins[1]] = std::move(t);
                }
                break;
            default: break;
        }
        i += count;
    }

    auto scalar_of = [&](std::uint32_t type_id) {
        auto it = types.find(type_id);
        while (it != types.end() && it->second.op == OpTypeVector && !it->second.operands.empty()) {
            it = types.find(it->second.operands[0]);
        }
        if (it == types.end()) return ScalarKind::Float;
        if (it->second.op == OpTypeInt) {
            return it->second.operands.size() >= 2 && it->second.operands[1] != 0 ? ScalarKind::Int : ScalarKind::Uint;
        }
        return ScalarKind::Float;
    };

    for (RawEntry& e : entries) {
        for (std::uint32_t var_id : e.interface) {
            const auto v = variables.find(var_id);
            if (v == variables.end()) continue;
            const auto b = binding_of.find(var_id);
            if (b == binding_of.end()) continue;  // stage inputs/outputs, builtins
            Binding binding;
            binding.binding = b->second;
            if (const auto s = set_of.find(var_id); s != set_of.end()) binding.set = s->second;
            const auto ptr = types.find(v->second.pointer_type);
            if (ptr == types.end() || ptr->second.op != OpTypePointer) {
                error = std::format("entry point '{}': binding {} has no pointer type", e.ep.name, binding.binding);
                return false;
            }
            std::uint32_t type_id = ptr->second.operands[1];
            auto t = types.find(type_id);
            // Arrays of descriptors.
            while (t != types.end() && (t->second.op == OpTypeArray || t->second.op == OpTypeRuntimeArray)) {
                if (t->second.op == OpTypeArray && t->second.operands.size() >= 2) {
                    const auto c = constants.find(t->second.operands[1]);
                    binding.count *= c != constants.end() ? c->second : 1;
                }
                type_id = t->second.operands[0];
                t = types.find(type_id);
            }
            if (t == types.end()) {
                error = std::format("entry point '{}': binding {} has an unknown type", e.ep.name, binding.binding);
                return false;
            }
            const std::uint32_t storage = v->second.storage;
            switch (t->second.op) {
                case OpTypeStruct:
                    if (storage == StorageStorageBuffer) {
                        binding.kind = DescriptorKind::StorageBuffer;
                    } else if (storage == StorageUniform) {
                        const auto bk = block_kind.find(type_id);
                        binding.kind = bk != block_kind.end() && bk->second == DecorationBufferBlock
                                           ? DescriptorKind::StorageBuffer
                                           : DescriptorKind::UniformBuffer;
                    } else {
                        error = std::format("entry point '{}': binding {}: struct in storage class {}", e.ep.name,
                                            binding.binding, storage);
                        return false;
                    }
                    break;
                case OpTypeImage: {
                    // Operands: sampled type, Dim, Depth, Arrayed, MS, Sampled, Format.
                    const auto& o = t->second.operands;
                    if (o.size() < 7) {
                        error = "malformed OpTypeImage";
                        return false;
                    }
                    binding.kind = o[5] == 2 ? DescriptorKind::StorageImage : DescriptorKind::SampledImage;
                    switch (o[1]) {
                        case 0: binding.dim = ImageDim::Dim1D; break;
                        case 1: binding.dim = ImageDim::Dim2D; break;
                        case 2: binding.dim = ImageDim::Dim3D; break;
                        case 3: binding.dim = ImageDim::Cube; break;
                        default: binding.dim = ImageDim::Other; break;
                    }
                    binding.arrayed = o[3] != 0;
                    binding.scalar = scalar_of(o[0]);
                    break;
                }
                case OpTypeSampler: binding.kind = DescriptorKind::Sampler; break;
                case OpTypeAccelerationStructureKHR: binding.kind = DescriptorKind::AccelerationStructure; break;
                case OpTypeSampledImage:
                    error = std::format("entry point '{}': binding {} is a combined image sampler (not used by "
                                        "the RHI's binding model)",
                                        e.ep.name, binding.binding);
                    return false;
                default:
                    error = std::format("entry point '{}': binding {} has an unsupported type (opcode {})", e.ep.name,
                                        binding.binding, t->second.op);
                    return false;
            }
            e.ep.bindings.push_back(binding);
        }
        std::sort(e.ep.bindings.begin(), e.ep.bindings.end(), [](const Binding& a, const Binding& b) {
            return a.set != b.set ? a.set < b.set : a.binding < b.binding;
        });
        out.entry_points.push_back(std::move(e.ep));
    }
    return true;
}

bool merge_bindings(std::vector<Binding>& into, const std::vector<Binding>& add, std::string& error) {
    for (const Binding& b : add) {
        auto it = std::find_if(into.begin(), into.end(),
                               [&](const Binding& x) { return x.set == b.set && x.binding == b.binding; });
        if (it == into.end()) {
            into.push_back(b);
            continue;
        }
        if (it->kind != b.kind || it->count != b.count) {
            error = std::format("binding {} is declared with different types in two stages", b.binding);
            return false;
        }
    }
    std::sort(into.begin(), into.end(), [](const Binding& a, const Binding& b) {
        return a.set != b.set ? a.set < b.set : a.binding < b.binding;
    });
    return true;
}

}  // namespace engine::rhi::spirv
