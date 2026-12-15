# Third-Party Notices

The engine's own code is MIT licensed (see `LICENSE`). It uses the libraries below.
Versions are those pinned in `conanfile.py`. Verify exact terms before each release.
Transitive dependencies pulled in by Conan (for example fmt, zlib, or SDL3's platform
dependencies) are not yet audited; this is tracked by the SBOM/license-check work in
`docs/plan.md` section 6.

| Library | Version | License | Use |
|---|---|---|---|
| SDL3 | 3.4.16 | zlib | Window and input (Phase 1) |
| spdlog | 1.17.0 | MIT | Logging backend |
| Catch2 | 3.16.1 | BSL-1.0 | Unit tests only; not linked into the shipped runtime |
| GLM | 1.0.3 | MIT (Happy Bunny modified) | Math (Phase 2) |
| fastgltf | 1.0.1 | MIT | glTF 2.0 loading (Phase 2). Pulls in simdjson (Apache-2.0) and simdutf (MIT / Apache-2.0) via Conan |
| stb (stb_image) | cci.20261021 | MIT or public domain (choose either) | PNG/JPEG decoding for textures (Phase 2) |
| Dear ImGui (docking branch) | 1.93.0-docking | MIT | Debug UI; the SDL3 and Metal backends (`imgui_impl_sdl3.cpp`, `imgui_impl_metal.mm`) are compiled from the Conan package's `res/bindings` |
| Tracy (client) | 0.14.1 | BSD-3-Clause | Profiler client; linked only when `ENGINE_ENABLE_TRACY=ON` (on in debug and release presets, off in the `ci` preset). The Tracy profiler GUI is a separate tool and is not shipped |
| Slang | 2026.23 | Apache-2.0 with LLVM exception | Shader compiler. Not on Conan: official release archive pinned by version and SHA256 in `cmake/EngineSlang.cmake`, unpacked into `third_party/slang/` (gitignored). Used at build time (`slangc`); the shipped binary does not include it yet (runtime hot reload comes in Phase 3) |
| KTX-Software (libktx) | 4.4.2 | Apache-2.0 | KTX2 texture loading and Basis Universal transcoding to ASTC/BC7 (Phase 3). Bundles the Basis Universal transcoder (Apache-2.0) and dfdutils (Apache-2.0). Built without the `ktx` command-line tools (`ktx/*:tools=False`). **Note:** the Conan `libktx.a` also contains `lib/etcdec.cxx`, which is *not* open source (Ericsson ETCSLA: use only in products for OpenGL / OpenGL ES / WebGL). It is only referenced by libktx's OpenGL upload path, which the engine does not call, so the static linker leaves it out; verified with `nm build/*/engine/engine` (no `decompressBlockETC*` or `_ktxUnpackETC` symbols). Keep it that way: do not call `ktxTexture_GLUpload`. CI enforces this: the "Check that no Ericsson ETC decoder code is linked" step in `.github/workflows/ci.yml` fails the build if `nm` finds `decompressBlockETC*`, `_ktxUnpackETC`, `readCompressParams` or `setupAlphaTable*` in the engine binary |
| Zstandard (zstd) | 1.6.0 (via ktx) | BSD-3-Clause (dual BSD / GPLv2; used under BSD) | KTX2 supercompression; transitive dependency of libktx |
| MikkTSpace | cci.20200325 | zlib | Tangent generation for glTF meshes without tangents (Phase 3) |
| EnTT | 4.0.0 | MIT | Entity component system registry (Phase 4); header-only, used in `engine/ecs/` and `engine/scene/` |
| nlohmann/json | 3.12.0 | MIT | main.json and scene files (Phase 4); header-only, used only in `.cpp` files and the internal `core/JsonUtil.h` |
| Lua | 5.4.8 | MIT | Gameplay scripting runtime (Phase 4); built from source by Conan as a static C library. `sol2/3.5.0` pins Lua 5.4.6; `conanfile.py` forces 5.4.8 (same 5.4 API, bug fixes) |
| sol2 | 3.5.0 | MIT | C++ binding for Lua (Phase 4); header-only, used only inside `engine/scripting/` |
| Jolt Physics | 5.6.0 | MIT | Rigid bodies, collision, raycasts and characters (Phase 7); static library built by Conan without RTTI and exceptions, used only inside `engine/physics/` (no Jolt type in any other folder) |
| meshoptimizer | 1.3 | MIT (Copyright (c) 2016-2026 Arseny Kapoulkine) | Level-of-detail simplification and vertex cache / vertex fetch optimization at asset load (Phase 6b); static library built by Conan, used only in `engine/assets/MeshLod.cpp`. Chosen because it is the de facto standard mesh simplifier (attribute-aware, border locking, error metric we use for screen-space LOD selection), is small, has no dependencies, and is MIT |
| meshoptimizer clusterlod | 1.3 (`demo/clusterlod.h` of the v1.3 tag) | MIT (Copyright (c) 2016-2026 Arseny Kapoulkine) | The cluster level-of-detail DAG of the virtual geometry (README "Virtual geometry"). Not in the Conan package (a demo file of the repository): vendored in `third_party/meshoptimizer_clusterlod/` (`clusterlod.h` unmodified, SHA256 71f95c1f...; license text in `LICENSE.md` next to it), header-only, implemented and used only in `engine/assets/ClusterLod.cpp`, built without the engine's warning flags |
| xatlas | master f700c77 (2022-07-25) | MIT (Copyright (c) 2018-2020 Jonathan Young) | Lightmap UV generation at bake time (Phase 10b). Not on ConanCenter: vendored in `third_party/xatlas/` (`xatlas.cpp`, `xatlas.h` unmodified, SHA256 0ed0283a... and e7675335...; full license text in `third_party/xatlas/LICENSE`), built as its own static library without the engine's warning flags and with `XA_MULTITHREADED=0` (deterministic bakes); used only in `engine/assets/LightmapUv.cpp` |
| Vulkan Memory Allocator (VMA) | 3.3.0 | MIT (Copyright (c) 2017-2025 Advanced Micro Devices, Inc.) | GPU memory allocation of the Vulkan backend (`ENGINE_ENABLE_VULKAN`). Vendored as the single header `third_party/vma/vk_mem_alloc.h` (unmodified, SHA256 90ce12fc...; license in `third_party/vma/LICENSE.txt`), implemented in `engine/rendering/vulkan/VulkanMemory.cpp` |
| Vulkan headers and loader, MoltenVK | system packages | Apache-2.0 (headers, loader, MoltenVK) | Vulkan backend only; not vendored or redistributed: found with CMake FindVulkan (Homebrew on macOS, `libvulkan-dev` on Linux, the LunarG SDK on Windows) and loaded from the system at run time |
| miniaudio | 0.11.25 | MIT-0 or public domain (Unlicense), choose either (Copyright 2026 David Reid) | Audio mixing, decoding (WAV, MP3, FLAC) and the CoreAudio output (plan 3.9); header-only, compiled once in `engine/audio/MiniaudioImpl.cpp` as the `miniaudio_impl` static library and used only inside `engine/audio/`. Built with `MA_NO_RESOURCE_MANAGER` and `MA_NO_ENCODING` (the engine's job system loads clips). Chosen because it is a single dependency-free library with a mixer, 3D spatialization, every format the engine reads and every platform backend, under a license with no attribution requirement |
| stb_vorbis (via miniaudio) | 1.22 (the copy in miniaudio 0.11.25's `extras/`) | MIT or public domain (choose either), by Sean Barrett | Ogg Vorbis decoding for miniaudio; compiled in `engine/audio/MiniaudioImpl.cpp` |
| stable-diffusion.cpp | commit 999f489 (2026-12-14) | MIT (Copyright (c) 2023 leejet) | The editor's built-in image generator (`engine-imagegen`, `tools/imagegen/`): FLUX.2 Klein image edit for the Sketch window. Not on Conan: GitHub source archive pinned by commit and SHA256 in `cmake/EngineImageGen.cmake`, unpacked into `third_party/stable-diffusion.cpp/` (gitignored) and built as a separate Release program (`ENGINE_IMAGEGEN`, on by default on macOS); not linked into the engine or the editor, which run it as a child process. Built without its CLI, server, WebP, WebM and TLS. Its in-tree `thirdparty/` code that is compiled: nlohmann/json (MIT), stb_image / stb_image_write (MIT or public domain), the kuba--/zip library with miniz (terms in its upstream `LICENSE.txt`; not yet audited), darts-clone (BSD, `LICENSE.darts_clone.txt`), Oniguruma (BSD-2-Clause) and utf8proc (MIT and the Unicode data license) |
| ggml (leejet's fork) | commit 5db9ef6 (the stable-diffusion.cpp submodule) | MIT (Copyright (c) 2023-2026 The ggml authors) | Tensor library and Metal backend under stable-diffusion.cpp; source archive pinned by commit and SHA256 in `cmake/EngineImageGen.cmake` |
| Inter (fonts) | 4.1 | SIL Open Font License 1.1 (Copyright (c) 2016 The Inter Project Authors) | The editor's UI typeface (`Inter-Regular.ttf`, `Inter-SemiBold.ttf` in `engine/editor/fonts/`, license text in `Inter-LICENSE.txt` next to them), loaded by the `--editor` UI only; copied next to the executable at build time. Fonts are data files, not linked code |

Each library's full license text and copyright notice is available from its upstream
repository and in the Conan package metadata (`conan inspect` / the package's `licenses` folder).

## Assets

Sample assets under `examples/` are licensed separately from the engine code.

| Asset | Source | License | Notes |
|---|---|---|---|
| `examples/hello/assets/WaterBottle/WaterBottle.glb` | [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/WaterBottle), commit e124e8d, by Microsoft | CC0 1.0 Universal | Textured PBR model used by the Phase 2 renderer demo. Attribution is not required. Details in `LICENSE.txt` next to the asset. SHA256 b337e526fd6a162013c2984aeec163f5fbb4f717252724dfc3f3458bd51df94b. DamagedHelmet was considered and rejected: its upstream README also credits an earlier non-commercial (CC BY-NC) model |

### Downloaded test assets

`tools/fetch_test_assets.py` downloads further test assets into gitignored folders. They are not stored in or distributed with the repository; the script's header lists each source and license, and each file is pinned by SHA256.

| Asset | Source | License | Notes |
|---|---|---|---|
| AnimatedMorphCube (`examples/sponza/assets/AnimatedMorphCube/`, copied to `examples/animation/assets/`) | [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/AnimatedMorphCube), commit 4995a63 | Model files: CC0 1.0 Universal; `LICENSE.md` and `README.md`: CC-BY 4.0 | Morph target test model for Phase 8: two targets with position, normal and tangent deltas, and a weights clip. The upstream `LICENSE.md` is downloaded next to the model |
