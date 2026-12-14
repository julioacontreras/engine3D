# engine/audio

Sound for simulations (plan 3.9): music, ambience and 3D sound effects. This module is the only place
where miniaudio is visible. Its headers expose engine types only (`ClipHandle`, `VoiceHandle`,
`AudioSourceDesc`).

How simulation makers use it: `docs/making-a-simulation.md` ("Sound"), `docs/scene-format.md`
(`audio_source`, `audio_listener`, `preload_sounds`), and the Lua API in
`engine/scripting/README.md` ("Audio").

## Files

| File | What it does |
|---|---|
| `AudioTypes.h/.cpp` | Buses, `AudioSettings` (main.json `audio`), attenuation models and `attenuation_gain()`, `AudioSourceDesc`, handles. No miniaudio. |
| `AudioEngine.h/.cpp` | The mixer: clip cache, voice pool, streams, buses, listener. Pimpl; miniaudio is only in the .cpp. |
| `MiniaudioImpl.cpp` | The one miniaudio implementation unit, with stb_vorbis for Ogg Vorbis. Built as the `miniaudio_impl` library with warnings off. |
| `SceneAudio.h/.cpp` | The ECS bridge: `audio_source` and `audio_listener` components, the listener, autoplay, positions and doppler velocities, the clips a scene holds, and helpers for scripts. |
| `AudioJson.h/.cpp` | Scene-file reading and writing for the two components, and `preload_sounds` path checks. |

## Design

- **Buses.** Master, then music, sfx and ambient under it. main.json sets their volumes
  (`"audio": { "master": 1, "music": 0.7, "sfx": 1, "ambient": 1, "voices": 64 }`). Lua can
  change them at run time.
- **Clip cache.** A clip is keyed by its normalized simulation-relative path and reference counted.
  Clips are shared across scenes: a clip the next scene also uses is not reloaded. Decoding to
  32-bit float at the mixer rate runs on the job system at Background priority. A scene becomes
  active only once its clips are settled (ready or failed), so `autoplay` never starts late.
  A clip with no references is freed at once.
- **Streams.** `stream: true` (music) does not decode the whole file. It takes one of 4 stream
  slots, each with a preallocated 0.75 s stereo ring buffer and a decoder. Opening, refilling
  and closing are jobs at Normal priority, at most one in flight per slot. A refill starts when
  less than 0.5 s is buffered. An underrun outputs silence and is counted.
- **Voice pool.** A fixed number of voices (`audio.voices`, 64 by default, range 8 to 256) is
  created at init: 3/4 mono (spatial) and 1/4 stereo. Each voice is an `ma_sound` fed by an
  engine data source that reads the decoded clip or the stream ring. Starting, stopping and
  reusing voices never allocates; a test checks this with an `operator new` counter and
  miniaudio's allocation callbacks. When every voice is busy the sound is dropped and a warning
  is logged. A spatial one-shot that would be quieter than -60 dB at the listener is culled and
  never takes a voice. A stopped voice fades out over 5 ms. With a device open, a voice goes
  back to the pool two mix passes after its release, so the audio thread is no longer reading it.
- **Spatial audio.** miniaudio's spatializer: inverse, linear or exponential attenuation (or
  none) between `min_distance` and `max_distance`, plus stereo panning and optional doppler.
  `attenuation_gain()` mirrors miniaudio's curves; it is used for culling, and the tests check
  that it matches what the mixer outputs. The listener is the first active `audio_listener` (in
  scene order), else the active camera. `SceneAudio::update` runs after `update_transforms`, so
  sources and the listener are heard where they are drawn. Velocities for doppler come from the
  change in position per frame, clamped to 100 m/s so teleports do not chirp.
- **Run modes.** The output device opens only for interactive and `--foreground` runs. Headless
  runs, `--frames` runs without `--foreground`, `--bake-lighting` and `--mute` use miniaudio's null backend.
  Everything still works there (clips, voices, scripts), and `update(dt)` mixes dt worth of
  audio, so sounds end at the right time and tests can read the output with `mix()`.
- **Scenes.** A scene switch stops every voice of the old scene with a fade and releases the
  old scene's clips after the new scene has taken its own references. Clips both scenes use
  stay loaded. Sounds that scripts play by path are held until the scene ends.
- **Hot reload.** A changed .wav, .ogg, .mp3 or .flac file is decoded again. Playing one-shots
  keep the old data until they end. Looping `audio_source` components restart with the new
  clip. A file that fails to decode keeps the previous version and logs an error.

## Costs (Apple M4 Pro, Debug build)

- Main thread with an output device: about 14 µs per frame for `SceneAudio::update` plus
  `AudioEngine::update` (collector: 27 entities, music, wind and pickups). The mixing runs on
  miniaudio's device thread.
- Null backend (headless): `AudioEngine::update` also mixes on the main thread, about 75 to
  140 µs per frame in Debug.
- Memory: about 1.1 MB of stream ring buffers (4 slots), plus 4 bytes per sample per channel
  for each decoded clip (collector: about 3.3 MB for pickup, win and the 16 s wind loop).
- Opening the CoreAudio device takes 70 to 450 ms at startup (the slower figure is a cold
  start). It happens once, before the start scene loads.

## Not done yet

- Music does not continue across a scene switch. A scene that wants music has its own music
  source, which starts from the beginning.
- If the output device is lost (headphones unplugged), sound is not recovered: voices wait for
  mix passes that never come, so new sounds are dropped once the pool is full.
- `min_distance`, `max_distance`, rolloff and the attenuation model apply from the next start
  of a sound, not to a sound that is already playing.
- `audio.pause_all()` cuts sound off with no fade.
- No reverb, occlusion or HRTF.
