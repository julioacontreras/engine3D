# examples

Sample game folders that the engine opens, for example `engine examples/hello/`.
A game folder holds `game.json`, `scenes/`, `scripts/` and `assets/` and contains no C++
(see "Game Project Structure" in `docs/plan.md`).

- `hello/`: a `game.json` with a name, window settings, the WaterBottle preview model and
  a studio environment map. Renders the bottle with PBR and image-based lighting.
- `hello/assets/WaterBottle/`: CC0 textured glTF (Khronos sample asset, by Microsoft), kept
  in the repository.
- `sponza/`: the rendering reference scene (Phase 3): Sponza with a sky HDRI, sun shadows
  and KTX2 textures. Only `game.json` is in the repository.

## Test assets (not in the repository)

Test assets are for local testing only. They are not stored in the repository and not
distributed with the engine; their folders are gitignored (`sponza/assets/`,
`hello/assets/environment/`). Download them, with SHA256 checks, with:

    python3 -I tools/fetch_test_assets.py                 # about 60 MB
    python3 -I tools/fetch_test_assets.py --ktx PATH/ktx  # also build the KTX2 Sponza

`--ktx` encodes Sponza's textures to KTX2 / Basis Universal (UASTC) with the KTX-Software
`ktx` CLI and writes `sponza/assets/Sponza/Sponza_ktx2.gltf`, which `sponza/game.json` uses.
Without it, point `preview_model` at `assets/Sponza/Sponza.gltf` (PNG/JPEG textures). The
script's header lists each asset's source URL and license and how to get the `ktx` CLI.

Without the downloads the examples still run: a missing environment map falls back to the
built-in sky (with a warning), and a missing model falls back to the test triangle.

## Temporary game.json keys (Phase 2-3)

Until Phase 4 brings scenes, the renderer reads these keys (see `engine/core/GameConfig.h`):

- `preview_model`: glTF file to show, relative to the game folder.
- `environment`: equirectangular Radiance `.hdr` for lighting and background.
- `environment_rotation`: degrees about +Y, to place the environment's sun.
- `camera`: `{ "position": [x, y, z], "target": [x, y, z], "exposure": EV }`, the initial
  orbit camera and an exposure offset in stops.
