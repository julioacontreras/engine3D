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

Each library's full license text and copyright notice is available from its upstream
repository and in the Conan package metadata (`conan inspect` / the package's `licenses` folder).
