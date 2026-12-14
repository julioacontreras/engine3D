# third_party

Reserved for dependencies that cannot come from Conan (vendored or patched sources).

- `slang/` (gitignored): the pinned Slang release, downloaded by `cmake/EngineSlang.cmake`
  on first configure. Version and SHA256 are in that file. Delete the folder to force a
  re-download. Use `-DENGINE_SLANG_ROOT=<dir>` to point the build at your own install.
- `stable-diffusion.cpp/` (gitignored): the pinned stable-diffusion.cpp source with its ggml,
  downloaded by `cmake/EngineImageGen.cmake` on first configure (commits and SHA256 in that file)
  and built into `engine-imagegen` (`tools/imagegen/`), the editor's built-in image generator.
  Delete the folder to force a re-download; `-DENGINE_SD_SOURCE=<dir>` uses your own checkout,
  `-DENGINE_IMAGEGEN=OFF` skips it.
- `xatlas/`: xatlas (MIT, `LICENSE` next to it), lightmap UV charts and packing (Phase 10b).
  Upstream https://github.com/jpcy/xatlas, commit f700c7790aaa030e794b52ba7791a05c085faf0c,
  `source/xatlas/xatlas.{h,cpp}` unmodified.

Anything vendored here must also be listed in `THIRD_PARTY_NOTICES.md`.
