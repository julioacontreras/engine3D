# animation

Skeletal animation (Phase 8). The user-facing description (component, state machine files, bone
attachments) is `docs/animation.md`; the Lua API is in `engine/scripting/README.md`.

| File | What |
|---|---|
| `AnimationData.h` | Engine-owned data: `Skeleton`, `AnimationClip` (channels, keys, step / linear / cubic-spline), `AnimationSet` (skeleton + palette of all skins' joints + inverse bind matrices + per-entry bind-space bounds + clips). Filled by `assets/GltfLoader.cpp`; no fastgltf type leaves the loader. |
| `Pose.h/.cpp` | Pure, allocation-free math: clip sampling, slerp / nlerp, two-pose and weighted N-pose blending, local -> model matrices, skinning palette, posed-mesh bounds. |
| `AnimationGraph.h` | State machine definitions (parameters, states with a clip or a 1D blend, transitions with conditions, exit time and cross-fade duration). |
| `AnimationGraphFile.h`, `AnimationGraphJson.h/.cpp` | JSON -> `AnimationGraph` (files on worker threads through the AssetManager; inline definitions from the scene loader). `AnimationGraphJson.h` is internal (nlohmann). |
| `AnimationInstance.h/.cpp` | Runtime of one animated entity: playbacks and cross-fades, the state machine, parameters, pose buffers, current and previous palette, events. Only `bind()` allocates. |
| `SceneAnimation.h/.cpp` | The scene system: binds `Animator` components to their model's `AnimationSet` and state machine, rebinds on hot reload, evaluates all animators (job system `parallel_for` from 8 animators), drives `BoneAttachment`s, fills the renderer's `SkinningFrame`. |
| `SkinningFrame.h` | The renderer boundary: per drawn mesh instance, the range of this frame's and last frame's skinning matrices and the posed bounds. |

Ownership: `AnimationSet` and `AnimationGraph` are immutable and shared (`shared_ptr<const>`): the
AssetManager slot keeps the model's `AnimationSet` after the mesh data was uploaded and released
(`AssetSlot::animation`). Each `Animator` component owns its `AnimationInstance`. The
`GameSession` owns the `SceneAnimation` and the `SkinningFrame`.

Threading: `SceneAnimation` and every control function of `AnimationInstance` are main-thread
only. `AnimationInstance::update` runs on workers; each instance is updated by exactly one job and
touches only its own buffers and the shared immutable data.
