// SPIR-V reflection of the Vulkan backend (engine/rendering/vulkan/SpirvReflection.h): portable
// code, tested on the build's compiled shaders without a GPU.

#if defined(ENGINE_HAS_VULKAN)

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "rendering/rhi/Types.h"
#include "rendering/vulkan/SpirvReflection.h"

namespace spirv = engine::rhi::spirv;

namespace {

std::vector<std::uint32_t> read_spv(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto bytes = static_cast<std::size_t>(in.tellg());
    std::vector<std::uint32_t> words(bytes / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
    return words;
}

const std::filesystem::path kShaderDir = ENGINE_SHADER_DIR;

}  // namespace

TEST_CASE("SPIR-V reflection: a compute shader's bindings, kinds and group size", "[rendering][vulkan]") {
    const std::vector<std::uint32_t> words = read_spv(kShaderDir / "ssao_blur.spv");
    REQUIRE_FALSE(words.empty());
    spirv::Module module;
    std::string error;
    REQUIRE(spirv::reflect(words, module, error));
    // -fvk-use-entrypoint-name: the entry point keeps its Slang name.
    const spirv::EntryPoint* e = module.find("computeMain");
    REQUIRE(e != nullptr);
    CHECK(e->stage == spirv::Stage::Compute);
    CHECK(e->local_size == std::array<std::uint32_t, 3>{8, 8, 1});
    // b0 params, t0 / t1 (bindings 16, 17), u2 (binding 50), sorted by binding.
    REQUIRE(e->bindings.size() == 4);
    CHECK(e->bindings[0].binding == 0);
    CHECK(e->bindings[0].kind == spirv::DescriptorKind::UniformBuffer);
    CHECK(e->bindings[1].binding == engine::rhi::kVulkanTextureBindingOffset + 0);
    CHECK(e->bindings[1].kind == spirv::DescriptorKind::SampledImage);
    CHECK(e->bindings[1].dim == spirv::ImageDim::Dim2D);
    CHECK(e->bindings[2].binding == engine::rhi::kVulkanTextureBindingOffset + 1);
    CHECK(e->bindings[3].binding == engine::rhi::kVulkanStorageTextureBindingOffset + 2);
    CHECK(e->bindings[3].kind == spirv::DescriptorKind::StorageImage);
}

TEST_CASE("SPIR-V reflection: every compiled shader reflects into the RHI binding map", "[rendering][vulkan]") {
    REQUIRE(std::filesystem::is_directory(kShaderDir));
    int modules = 0;
    for (const auto& entry : std::filesystem::directory_iterator(kShaderDir)) {
        if (entry.path().extension() != ".spv") continue;
        INFO(entry.path().filename().string());
        spirv::Module module;
        std::string error;
        REQUIRE(spirv::reflect(read_spv(entry.path()), module, error));
        CHECK(error.empty());
        REQUIRE_FALSE(module.entry_points.empty());
        for (const spirv::EntryPoint& e : module.entry_points) {
            INFO(e.name);
            CHECK(e.name != "main");  // names survive (-fvk-use-entrypoint-name)
            if (e.stage == spirv::Stage::Compute) {
                CHECK(e.local_size[0] * e.local_size[1] * e.local_size[2] >= 1);
            }
            for (const spirv::Binding& b : e.bindings) {
                INFO("binding " << b.binding);
                CHECK(b.set == 0);
                using enum spirv::DescriptorKind;
                const std::uint32_t n = b.binding;
                switch (b.kind) {
                    case UniformBuffer: CHECK(n < engine::rhi::kVulkanTextureBindingOffset); break;
                    case SampledImage:
                        CHECK(((n >= 16 && n < 32) || (n >= engine::rhi::kVulkanHighTextureBindingOffset)));
                        break;
                    case Sampler: CHECK((n >= 32 && n < 48)); break;
                    case StorageImage: CHECK((n >= 48 && n < 64)); break;
                    case StorageBuffer:
                    case AccelerationStructure: CHECK((n >= 64 && n < 80)); break;
                }
            }
        }
        ++modules;
    }
    CHECK(modules > 30);
}

TEST_CASE("SPIR-V reflection: malformed modules and binding conflicts are reported", "[rendering][vulkan]") {
    spirv::Module module;
    std::string error;
    const std::vector<std::uint32_t> junk{1, 2, 3, 4, 5, 6};
    CHECK_FALSE(spirv::reflect(junk, module, error));
    CHECK_FALSE(error.empty());

    std::vector<spirv::Binding> into{{0, 16, spirv::DescriptorKind::SampledImage}};
    error.clear();
    CHECK(spirv::merge_bindings(into, {{0, 0, spirv::DescriptorKind::UniformBuffer}}, error));
    REQUIRE(into.size() == 2);
    CHECK(into[0].binding == 0);  // stays sorted
    CHECK_FALSE(spirv::merge_bindings(into, {{0, 16, spirv::DescriptorKind::StorageImage}}, error));
    CHECK_FALSE(error.empty());
}

#endif  // ENGINE_HAS_VULKAN
