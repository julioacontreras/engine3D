from conan import ConanFile
from conan.tools.cmake import cmake_layout


class EngineConan(ConanFile):
    name = "engine"
    settings = "os", "compiler", "build_type", "arch"
    generators = "CMakeDeps", "CMakeToolchain"
    # Tracy only collects data while a profiler is connected, so it does not
    # buffer profile data in memory during normal runs. Must match TRACY_ON_DEMAND
    # in engine/CMakeLists.txt.
    # ktx: only the library is needed at runtime (KTX2 loading + Basis Universal
    # transcoding); its command-line tools require C++17 and are not built here.
    default_options = {"tracy/*:on_demand": True, "ktx/*:tools": False}

    # Dependencies by phase (see docs/plan.md section 7). Slang is not on ConanCenter;
    # it is downloaded and pinned by cmake/EngineSlang.cmake.
    def requirements(self):
        self.requires("sdl/3.4.16")      # zlib
        self.requires("spdlog/1.17.0")   # MIT
        self.requires("catch2/3.16.1")   # BSL-1.0
        # Phase 2: RHI and Metal renderer
        self.requires("glm/1.0.3")             # MIT
        self.requires("fastgltf/1.0.1")        # MIT
        self.requires("stb/cci.20261021")      # MIT / public domain (stb_image)
        self.requires("imgui/1.93.0-docking")  # MIT (docking branch)
        self.requires("tracy/0.14.1")          # BSD-3-Clause
        # Phase 3: rendering foundation
        self.requires("ktx/4.4.2")                 # Apache-2.0 (KTX-Software; bundles Basis Universal, Apache-2.0)
        self.requires("mikktspace/cci.20200325")   # zlib (tangent generation for glTF meshes without tangents)
        # Phase 4: ECS, scene format and scripting
        self.requires("entt/4.0.0")            # MIT (ECS registry; engine/ecs and engine/scene only)
        self.requires("nlohmann_json/3.12.0")  # MIT (game.json and scene files)
        self.requires("sol2/3.5.0")            # MIT (Lua binding; engine/scripting only)
        # sol2/3.5.0 pins lua/5.4.6; force the newest 5.4 release (same API, bug fixes).
        self.requires("lua/5.4.8", force=True)  # MIT
        # Phase 7: physics
        # Debug engine builds: install it optimized, -s "joltphysics/*:build_type=Release" (README.md).
        self.requires("joltphysics/5.6.0")     # MIT (engine/physics only)
        # Phase 6b: level of detail
        self.requires("meshoptimizer/1.3")     # MIT (LOD simplification, vertex cache/fetch optimization; engine/assets only)
        # Audio (plan 3.9)
        self.requires("miniaudio/0.11.25")     # MIT-0 / public domain (engine/audio only)

    def layout(self):
        # Produces build/<BuildType>/ with generators in build/<BuildType>/generators.
        cmake_layout(self, build_folder="build")
