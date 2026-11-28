# third_party

Reserved for dependencies that cannot come from Conan (vendored or patched sources).

- `slang/` (gitignored): the pinned Slang release, downloaded by `cmake/EngineSlang.cmake`
  on first configure. Version and SHA256 are in that file. Delete the folder to force a
  re-download. Use `-DENGINE_SLANG_ROOT=<dir>` to point the build at your own install.

Anything vendored here must also be listed in `THIRD_PARTY_NOTICES.md`.
