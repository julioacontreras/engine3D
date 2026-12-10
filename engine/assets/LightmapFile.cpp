#include "assets/LightmapFile.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>

#include <ktx.h>

#include "assets/Bc6h.h"
#include "core/JsonUtil.h"
#include "core/Log.h"

namespace engine::lightmap {
namespace {

constexpr std::uint32_t kVkRgb9e5 = 123;     // VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
constexpr std::uint32_t kVkRgba8 = 37;       // VK_FORMAT_R8G8B8A8_UNORM
constexpr std::uint32_t kVkRgba16f = 97;     // VK_FORMAT_R16G16B16A16_SFLOAT
constexpr std::uint32_t kVkBc6h = 143;       // VK_FORMAT_BC6H_UFLOAT_BLOCK

std::atomic<bool> g_bc6h_supported{true};

bool force_bc6h_decode() {
    const char* v = std::getenv("ENGINE_LIGHTMAP_BC6H_DECODE");
    return v != nullptr && v[0] == '1';
}

bool write_ktx2(const std::filesystem::path& file, std::uint32_t vk_format, std::uint32_t width, std::uint32_t height,
                std::uint32_t layers, const void* data, std::size_t layer_bytes, std::string& error) {
    ktxTextureCreateInfo ci{};
    ci.vkFormat = vk_format;
    ci.baseWidth = width;
    ci.baseHeight = height;
    ci.baseDepth = 1;
    ci.numDimensions = 2;
    ci.numLevels = 1;
    ci.numLayers = layers;
    ci.numFaces = 1;
    ci.isArray = layers > 1 ? KTX_TRUE : KTX_FALSE;
    ci.generateMipmaps = KTX_FALSE;
    ktxTexture2* tex = nullptr;
    KTX_error_code rc = ktxTexture2_Create(&ci, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex);
    if (rc != KTX_SUCCESS) {
        error = std::format("{}: {}", file.filename().string(), ktxErrorString(rc));
        return false;
    }
    for (std::uint32_t l = 0; l < layers && rc == KTX_SUCCESS; ++l) {
        rc = ktxTexture_SetImageFromMemory(ktxTexture(tex), 0, l, 0,
                                           static_cast<const ktx_uint8_t*>(data) + layer_bytes * l, layer_bytes);
    }
    if (rc == KTX_SUCCESS) rc = ktxTexture2_DeflateZstd(tex, 10);
    if (rc == KTX_SUCCESS) rc = ktxTexture_WriteToNamedFile(ktxTexture(tex), file.string().c_str());
    ktxTexture_Destroy(ktxTexture(tex));
    if (rc != KTX_SUCCESS) {
        error = std::format("{}: {}", file.filename().string(), ktxErrorString(rc));
        return false;
    }
    return true;
}

// Reads a 2D (array) texture of one level into `out` (layers x width x height texels).
template <typename T>
bool read_ktx2(const std::filesystem::path& file, std::uint32_t vk_format, std::uint32_t& width, std::uint32_t& height,
               std::uint32_t& layers, std::vector<T>& out, std::string& error, std::size_t per_texel = 1,
               bool bc6h_blocks = false) {
    ktxTexture2* tex = nullptr;
    KTX_error_code rc = ktxTexture2_CreateFromNamedFile(file.string().c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT,
                                                        &tex);
    if (rc != KTX_SUCCESS) {
        error = std::format("{}: {}", file.filename().string(), ktxErrorString(rc));
        return false;
    }
    bool ok = tex->vkFormat == vk_format && tex->numFaces == 1 && tex->baseDepth == 1;
    if (ok) {
        width = tex->baseWidth;
        height = tex->baseHeight;
        layers = std::max(tex->numLayers, 1u);
        const std::size_t layer_texels =
            bc6h_blocks ? bc6h::encoded_size(width, height) / sizeof(T) : std::size_t{width} * height * per_texel;
        out.resize(layer_texels * layers);
        for (std::uint32_t l = 0; l < layers && ok; ++l) {
            ktx_size_t offset = 0;
            ok = ktxTexture_GetImageOffset(ktxTexture(tex), 0, l, 0, &offset) == KTX_SUCCESS &&
                 offset + layer_texels * sizeof(T) <= ktxTexture_GetDataSize(ktxTexture(tex));
            if (ok) std::memcpy(out.data() + layer_texels * l, ktxTexture_GetData(ktxTexture(tex)) + offset, layer_texels * sizeof(T));
        }
    }
    ktxTexture_Destroy(ktxTexture(tex));
    if (!ok) error = std::format("{}: not the expected format or size", file.filename().string());
    return ok;
}

// The reflection probes' cubes: a cube array (numFaces 6, numLayers = probes) with every mip.
std::size_t reflection_offset(const BakedReflections& r, std::uint32_t mip, std::uint32_t probe, std::uint32_t face) {
    std::size_t offset = 0;
    const auto count = static_cast<std::uint32_t>(r.probes.size());
    for (std::uint32_t m = 0; m < mip; ++m) {
        const std::size_t w = std::max(1u, r.size >> m);
        offset += w * w * 4 * 6 * count;
    }
    const std::size_t w = std::max(1u, r.size >> mip);
    return offset + (std::size_t{probe} * 6 + face) * w * w * 4;
}

std::size_t reflection_texels(const BakedReflections& r) {
    return reflection_offset(r, r.mips, 0, 0);
}

bool write_reflections(const std::filesystem::path& file, const BakedReflections& r, std::string& error) {
    ktxTextureCreateInfo ci{};
    ci.vkFormat = 97;  // VK_FORMAT_R16G16B16A16_SFLOAT
    ci.baseWidth = ci.baseHeight = r.size;
    ci.baseDepth = 1;
    ci.numDimensions = 2;
    ci.numLevels = r.mips;
    ci.numLayers = static_cast<ktx_uint32_t>(r.probes.size());
    ci.numFaces = 6;
    ci.isArray = KTX_TRUE;
    ci.generateMipmaps = KTX_FALSE;
    ktxTexture2* tex = nullptr;
    KTX_error_code rc = ktxTexture2_Create(&ci, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex);
    for (std::uint32_t m = 0; m < r.mips && rc == KTX_SUCCESS; ++m) {
        const std::size_t w = std::max(1u, r.size >> m);
        for (std::uint32_t p = 0; p < r.probes.size() && rc == KTX_SUCCESS; ++p) {
            for (std::uint32_t f = 0; f < 6 && rc == KTX_SUCCESS; ++f) {
                rc = ktxTexture_SetImageFromMemory(
                    ktxTexture(tex), m, p, f, reinterpret_cast<const ktx_uint8_t*>(r.texels.data() + reflection_offset(r, m, p, f)),
                    w * w * 8);
            }
        }
    }
    if (rc == KTX_SUCCESS) rc = ktxTexture2_DeflateZstd(tex, 10);
    if (rc == KTX_SUCCESS) rc = ktxTexture_WriteToNamedFile(ktxTexture(tex), file.string().c_str());
    if (tex != nullptr) ktxTexture_Destroy(ktxTexture(tex));
    if (rc != KTX_SUCCESS) error = std::format("{}: {}", file.filename().string(), ktxErrorString(rc));
    return rc == KTX_SUCCESS;
}

bool read_reflections(const std::filesystem::path& file, BakedReflections& r, std::string& error) {
    ktxTexture2* tex = nullptr;
    KTX_error_code rc = ktxTexture2_CreateFromNamedFile(file.string().c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT,
                                                        &tex);
    if (rc != KTX_SUCCESS) {
        error = std::format("{}: {}", file.filename().string(), ktxErrorString(rc));
        return false;
    }
    bool ok = tex->vkFormat == 97 && tex->numFaces == 6 && tex->baseWidth == r.size && tex->baseHeight == r.size &&
              tex->numLevels == r.mips && tex->numLayers == r.probes.size();
    if (ok) {
        r.texels.resize(reflection_texels(r));
        for (std::uint32_t m = 0; m < r.mips && ok; ++m) {
            const std::size_t bytes = std::size_t{std::max(1u, r.size >> m)} * std::max(1u, r.size >> m) * 8;
            for (std::uint32_t p = 0; p < r.probes.size() && ok; ++p) {
                for (std::uint32_t f = 0; f < 6 && ok; ++f) {
                    ktx_size_t offset = 0;
                    ok = ktxTexture_GetImageOffset(ktxTexture(tex), m, p, f, &offset) == KTX_SUCCESS &&
                         offset + bytes <= ktxTexture_GetDataSize(ktxTexture(tex));
                    if (ok) {
                        std::memcpy(r.texels.data() + reflection_offset(r, m, p, f), ktxTexture_GetData(ktxTexture(tex)) + offset,
                                    bytes);
                    }
                }
            }
        }
    }
    ktxTexture_Destroy(ktxTexture(tex));
    if (!ok) error = std::format("{}: not the expected format or size", file.filename().string());
    return ok;
}

json::Value vec_json(const float* v, int n) {
    json::Value a = json::Value::array();
    for (int i = 0; i < n; ++i) a.push_back(v[i]);
    return a;
}

bool read_floats(const json::Value& v, float* out, std::size_t n) {
    if (!v.is_array() || v.size() != n) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!v[i].is_number()) return false;
        out[i] = v[i].get<float>();
    }
    return true;
}

}  // namespace

std::uint32_t pack_rgb9e5(glm::vec3 rgb) {
    constexpr int kN = 9, kB = 15;
    constexpr float kMax = 65408.0f;  // (2^9 - 1) / 2^9 x 2^(31 - 15)
    auto clampc = [&](float c) { return c > 0.0f ? std::min(c, kMax) : 0.0f; };  // NaN -> 0
    const float r = clampc(rgb.r), g = clampc(rgb.g), b = clampc(rgb.b);
    const float maxc = std::max({r, g, b});
    if (maxc <= 0.0f) return 0u;
    int exp_shared = std::max(-kB - 1, static_cast<int>(std::floor(std::log2(maxc)))) + 1 + kB;
    float denom = std::exp2(static_cast<float>(exp_shared - kB - kN));
    if (static_cast<int>(std::floor(maxc / denom + 0.5f)) == (1 << kN)) {
        denom *= 2.0f;
        ++exp_shared;
    }
    const auto m = [&](float c) { return std::min(static_cast<std::uint32_t>(std::floor(c / denom + 0.5f)), 511u); };
    return m(r) | (m(g) << 9) | (m(b) << 18) | (static_cast<std::uint32_t>(exp_shared) << 27);
}

glm::vec3 unpack_rgb9e5(std::uint32_t v) {
    const float scale = std::exp2(static_cast<float>(static_cast<int>(v >> 27) - 15 - 9));
    return glm::vec3(static_cast<float>(v & 511u), static_cast<float>((v >> 9) & 511u),
                     static_cast<float>((v >> 18) & 511u)) * scale;
}

void set_bc6h_supported(bool supported) { g_bc6h_supported.store(supported, std::memory_order_relaxed); }
bool bc6h_supported() { return g_bc6h_supported.load(std::memory_order_relaxed) && !force_bc6h_decode(); }

bool write_bundle(const std::filesystem::path& folder, const LightmapBundle& b, const BakeInfo& info,
                  std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    const std::size_t texels = std::size_t{b.size} * b.size * b.layers;
    const std::size_t page_texels = std::size_t{b.size} * b.size;
    const std::size_t page_blocks = bc6h::encoded_size(b.size, b.size);
    const bool irradiance_ok = b.bc6h ? b.irradiance_bc6h.size() == page_blocks * b.layers : b.irradiance.size() == texels;
    if (b.size == 0 || b.layers == 0 || !irradiance_ok || b.direction.size() != texels) {
        error = "the bake has no pages";
        return false;
    }
    const bool irr_written =
        b.bc6h ? write_ktx2(folder / "irradiance.ktx2", kVkBc6h, b.size, b.size, b.layers, b.irradiance_bc6h.data(),
                            page_blocks, error)
               : write_ktx2(folder / "irradiance.ktx2", kVkRgb9e5, b.size, b.size, b.layers, b.irradiance.data(),
                            page_texels * 4, error);
    if (!irr_written ||
        !write_ktx2(folder / "direction.ktx2", kVkRgba8, b.size, b.size, b.layers, b.direction.data(), page_texels * 4,
                    error)) {
        return false;
    }
    json::Value m = json::Value::object();
    m["format_version"] = kBundleFormatVersion;
    m["mode"] = mode_name(b.mode);
    m["size"] = b.size;
    m["layers"] = b.layers;
    m["irradiance"] = "irradiance.ktx2";
    m["irradiance_format"] = b.bc6h ? "bc6h" : "rgb9e5";
    m["direction"] = "direction.ktx2";
    json::Value bake = json::Value::object();
    bake["quality"] = info.quality;
    bake["texels_per_unit"] = info.settings.texels_per_unit;
    bake["samples"] = info.settings.samples;
    bake["bounces"] = info.settings.bounces;
    bake["max_size"] = info.settings.max_size;
    m["bake"] = std::move(bake);
    json::Value list = json::Value::array();
    for (const InstanceRecord& r : b.instances) {
        json::Value j = json::Value::object();
        j["entity"] = r.entity;
        j["model"] = r.model;
        j["geometry_hash"] = std::format("{:016x}", r.geometry_hash);
        j["layer"] = r.layer;
        j["scale_offset"] = vec_json(&r.scale_offset.x, 4);
        j["world"] = vec_json(&r.world[0][0], 16);
        if (r.mesh_index >= 0) j["mesh_index"] = r.mesh_index;
        if (!r.mesh_name.empty()) j["mesh_name"] = r.mesh_name;
        list.push_back(std::move(j));
    }
    m["instances"] = std::move(list);
    if (!b.terrains.empty()) {
        json::Value terrains = json::Value::array();
        for (const TerrainRecord& t : b.terrains) {
            json::Value j = json::Value::object();
            j["entity"] = t.entity;
            j["origin"] = vec_json(&t.origin.x, 3);
            j["size"] = t.size;
            j["samples"] = t.samples;
            j["signature"] = std::format("{:016x}", t.signature);
            j["layer"] = t.layer;
            j["scale_offset"] = vec_json(&t.scale_offset.x, 4);
            terrains.push_back(std::move(j));
        }
        m["terrains"] = std::move(terrains);
    }
    if (b.probes.valid) {
        if (!write_ktx2(folder / "probes.ktx2", kVkRgba16f, b.probes.width, b.probes.height, 1, b.probes.texels.data(),
                        std::size_t{b.probes.width} * b.probes.height * 8, error)) {
            return false;
        }
        json::Value p = json::Value::object();
        p["file"] = "probes.ktx2";
        const glm::vec3 counts(b.probes.counts);
        p["counts"] = vec_json(&counts.x, 3);
        p["origin"] = vec_json(&b.probes.origin.x, 3);
        p["spacing"] = vec_json(&b.probes.spacing.x, 3);
        if (!b.probes.more.empty()) {
            json::Value list = json::Value::array();
            for (const BakedProbes::Grid& g : b.probes.more) {
                json::Value v = json::Value::object();
                const glm::vec3 c(g.counts);
                v["counts"] = vec_json(&c.x, 3);
                v["origin"] = vec_json(&g.origin.x, 3);
                v["spacing"] = vec_json(&g.spacing.x, 3);
                list.push_back(std::move(v));
            }
            p["more_volumes"] = std::move(list);
        }
        m["probes"] = std::move(p);
    } else {
        std::filesystem::remove(folder / "probes.ktx2", ec);
    }
    const BakedReflections& rf = b.reflections;
    if (rf.valid && !rf.probes.empty() && rf.texels.size() == reflection_texels(rf)) {
        if (!write_reflections(folder / "reflections.ktx2", rf, error)) return false;
        json::Value r = json::Value::object();
        r["file"] = "reflections.ktx2";
        r["size"] = rf.size;
        r["mips"] = rf.mips;
        json::Value list = json::Value::array();
        for (const BakedReflections::Probe& p : rf.probes) {
            json::Value j = json::Value::object();
            j["position"] = vec_json(&p.position.x, 3);
            j["size"] = vec_json(&p.size.x, 3);
            list.push_back(std::move(j));
        }
        r["probes"] = std::move(list);
        m["reflections"] = std::move(r);
    } else {
        std::filesystem::remove(folder / "reflections.ktx2", ec);
    }
    std::ofstream f(folder / "lightmap.json", std::ios::trunc);
    f << m.dump(2) << "\n";
    if (!f) {
        error = std::format("cannot write {}", (folder / "lightmap.json").string());
        return false;
    }
    return true;
}

bool read_bundle(const std::filesystem::path& folder, LightmapBundle& out, std::string& error) {
    out = LightmapBundle{};
    std::ifstream f(folder / "lightmap.json");
    if (!f) {
        error = "no lightmap.json (bake the lighting: engine <game> --bake-lighting)";
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value m = json::Value::parse(ss.str(), nullptr, false);
    if (m.is_discarded() || !m.is_object()) {
        error = "lightmap.json is not valid JSON";
        return false;
    }
    if (m.value("format_version", 0u) != kBundleFormatVersion) {
        error = "lightmap.json is from another engine version: bake the lighting again";
        return false;
    }
    out.mode = m.value("mode", std::string("indirect")) == "full" ? Mode::Full : Mode::Indirect;
    std::uint32_t w = 0, h = 0, layers = 0, w2 = 0, h2 = 0, layers2 = 0;
    const std::filesystem::path irr_file = folder / m.value("irradiance", std::string("irradiance.ktx2"));
    out.bc6h = m.value("irradiance_format", std::string("rgb9e5")) == "bc6h";
    const bool irr_read = out.bc6h ? read_ktx2(irr_file, kVkBc6h, w, h, layers, out.irradiance_bc6h, error, 1, true)
                                   : read_ktx2(irr_file, kVkRgb9e5, w, h, layers, out.irradiance, error);
    if (!irr_read || !read_ktx2(folder / m.value("direction", std::string("direction.ktx2")), kVkRgba8, w2, h2, layers2,
                                out.direction, error)) {
        return false;
    }
    if (out.bc6h && !bc6h_supported()) {
        // The uncompressed fallback: this GPU has no BC6H (or ENGINE_LIGHTMAP_BC6H_DECODE=1).
        const std::size_t page_texels = std::size_t{w} * h;
        const std::size_t page_blocks = bc6h::encoded_size(w, h);
        std::vector<glm::vec3> rgb(page_texels);
        out.irradiance.resize(page_texels * layers);
        for (std::uint32_t l = 0; l < layers; ++l) {
            bc6h::decode_image(std::span(out.irradiance_bc6h).subspan(page_blocks * l, page_blocks), w, h, rgb);
            for (std::size_t t = 0; t < page_texels; ++t) out.irradiance[page_texels * l + t] = pack_rgb9e5(rgb[t]);
        }
        out.bc6h = false;
        out.irradiance_bc6h = {};
        ENGINE_LOG_INFO("Lightmaps {}: BC6H pages decoded to RGB9E5 (no BC6H on this GPU{})", folder.string(),
                        force_bc6h_decode() ? ", or ENGINE_LIGHTMAP_BC6H_DECODE=1" : "");
    }
    if (w != h || w != w2 || h != h2 || layers != layers2) {
        error = "the lightmap textures do not match";
        return false;
    }
    out.size = w;
    out.layers = layers;
    if (const auto it = m.find("instances"); it != m.end() && it->is_array()) {
        for (const json::Value& j : *it) {
            InstanceRecord r;
            r.entity = j.value("entity", std::string());
            r.model = j.value("model", std::string());
            r.geometry_hash = std::strtoull(j.value("geometry_hash", std::string("0")).c_str(), nullptr, 16);
            r.layer = j.value("layer", 0u);
            r.mesh_index = j.value("mesh_index", -1);
            r.mesh_name = j.value("mesh_name", std::string());
            if (!j.contains("scale_offset") || !read_floats(j["scale_offset"], &r.scale_offset.x, 4) ||
                !j.contains("world") || !read_floats(j["world"], &r.world[0][0], 16) || r.layer >= layers) {
                error = std::format("instance '{}' in lightmap.json is incomplete", r.entity);
                return false;
            }
            out.instances.push_back(std::move(r));
        }
    }
    if (const auto it = m.find("terrains"); it != m.end() && it->is_array()) {
        for (const json::Value& j : *it) {
            TerrainRecord t;
            t.entity = j.value("entity", std::string());
            t.size = j.value("size", 0.0f);
            t.samples = j.value("samples", 0u);
            t.signature = std::strtoull(j.value("signature", std::string("0")).c_str(), nullptr, 16);
            t.layer = j.value("layer", 0u);
            if (!j.contains("origin") || !read_floats(j["origin"], &t.origin.x, 3) || !j.contains("scale_offset") ||
                !read_floats(j["scale_offset"], &t.scale_offset.x, 4) || t.layer >= layers || t.size <= 0.0f) {
                error = std::format("terrain '{}' in lightmap.json is incomplete", t.entity);
                return false;
            }
            out.terrains.push_back(std::move(t));
        }
    }
    if (const auto it = m.find("probes"); it != m.end() && it->is_object()) {
        BakedProbes& p = out.probes;
        glm::vec3 counts(0.0f);
        std::uint32_t layers_p = 0;
        if (read_floats((*it)["counts"], &counts.x, 3) && read_floats((*it)["origin"], &p.origin.x, 3) &&
            read_floats((*it)["spacing"], &p.spacing.x, 3) &&
            read_ktx2(folder / it->value("file", std::string("probes.ktx2")), kVkRgba16f, p.width, p.height, layers_p,
                      p.texels, error, 4)) {
            p.counts = glm::uvec3(counts);
            p.valid = layers_p == 1;
            if (const auto mv = it->find("more_volumes"); mv != it->end() && mv->is_array()) {
                for (const json::Value& j : *mv) {
                    BakedProbes::Grid g;
                    glm::vec3 c(0.0f);
                    if (!read_floats(j["counts"], &c.x, 3) || !read_floats(j["origin"], &g.origin.x, 3) ||
                        !read_floats(j["spacing"], &g.spacing.x, 3)) {
                        p.valid = false;
                        break;
                    }
                    g.counts = glm::uvec3(c);
                    p.more.push_back(g);
                }
            }
        } else {
            ENGINE_LOG_WARN("Lightmaps {}: the baked probes are not usable ({}); the volume updates as usual",
                            folder.string(), error);
            p = BakedProbes{};
            error.clear();
        }
    }
    if (const auto it = m.find("reflections"); it != m.end() && it->is_object()) {
        BakedReflections& r = out.reflections;
        r.size = it->value("size", 0u);
        r.mips = it->value("mips", 0u);
        bool ok = r.size > 0 && r.mips > 0 && it->contains("probes") && (*it)["probes"].is_array();
        if (ok) {
            for (const json::Value& j : (*it)["probes"]) {
                BakedReflections::Probe p;
                ok = ok && j.contains("position") && j.contains("size") && read_floats(j["position"], &p.position.x, 3) &&
                     read_floats(j["size"], &p.size.x, 3);
                r.probes.push_back(p);
            }
        }
        ok = ok && read_reflections(folder / it->value("file", std::string("reflections.ktx2")), r, error);
        r.valid = ok;
        if (!ok) {
            ENGINE_LOG_WARN("Lightmaps {}: the baked reflection probes are not usable ({})", folder.string(), error);
            r = BakedReflections{};
            error.clear();
        }
    }
    return true;
}

}  // namespace engine::lightmap
