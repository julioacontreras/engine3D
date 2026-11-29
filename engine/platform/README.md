# engine/platform

The platform layer: the only code that includes SDL3. Nothing outside this folder sees an
SDL type.

- `Platform.h`: SDL session (init/shutdown), the event pump that turns OS events into
  engine events, gamepad slots, `sleep_precise`.
- `Window.h`: RAII window, high-DPI and (on macOS) Metal-capable; `native_handle()` gives
  graphics backends the OS window (NSWindow*, HWND, ...). `WindowDesc::hidden` creates it
  hidden and `show()` reveals it: the application shows the window only when the first scene
  can be drawn, because showing a window and the event pump after it cost 30-50 ms on macOS
  (Cocoa activation, measured in Phase 5), which used to land in frames 2-3.
- `Input.h`, `InputTypes.h`: polled keyboard, mouse and gamepad state with engine-level
  enums. Input contains no SDL code and is fed with the structs from `Events.h`, so tests
  can drive it with synthetic events.
- `Events.h`: the engine events the platform publishes on `core/EventDispatcher.h`.
- `FileSystem.h`: path resolution and whole-file reads (blocking; not for the frame loop).
