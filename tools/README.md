# tools

Developer scripts and offline tools (asset processing, license checks, SBOM generation).

- `fetch_test_assets.py`: downloads (SHA256-pinned) and generates the example simulations' test assets
  into their gitignored `assets/` folders; see its header for sources and licenses.
- `generate_sounds.py`: synthesizes the examples' sound effects and music as WAV files (standard
  library only, nothing downloaded, deterministic). `fetch_test_assets.py` runs it.
