from conan import ConanFile
from conan.tools.cmake import cmake_layout


class EngineConan(ConanFile):
    name = "engine"
    settings = "os", "compiler", "build_type", "arch"
    generators = "CMakeDeps", "CMakeToolchain"

    # Phase 1 dependencies only. Later phases add theirs here (see docs/plan.md section 7).
    def requirements(self):
        self.requires("sdl/3.4.16")      # zlib
        self.requires("spdlog/1.17.0")   # MIT
        self.requires("catch2/3.16.1")   # BSL-1.0

    def layout(self):
        # Produces build/<BuildType>/ with generators in build/<BuildType>/generators.
        cmake_layout(self, build_folder="build")
