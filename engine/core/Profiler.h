#pragma once

// Thin wrapper over the Tracy profiler. This is the only engine header that may include a
// Tracy header. When ENGINE_ENABLE_TRACY is OFF every macro compiles to nothing.
//
//   ENGINE_PROFILE_FRAME();              once per frame, at the frame boundary
//   ENGINE_PROFILE_SCOPE("name");        times the enclosing scope; name must be a string literal
//   ENGINE_PROFILE_FUNCTION();           times the enclosing function
//   ENGINE_PROFILE_PLOT("name", value);  plots a number over time
//   ENGINE_PROFILE_MESSAGE("text");      timeline message (string literal)
//   ENGINE_PROFILE_THREAD_NAME(name);    names the calling thread in the profiler (const char*)

#ifdef ENGINE_TRACY_ENABLED
#include <tracy/Tracy.hpp>

#define ENGINE_PROFILE_FRAME() FrameMark
#define ENGINE_PROFILE_SCOPE(name) ZoneScopedN(name)
#define ENGINE_PROFILE_FUNCTION() ZoneScoped
#define ENGINE_PROFILE_PLOT(name, value) TracyPlot(name, value)
#define ENGINE_PROFILE_MESSAGE(text) TracyMessageL(text)
#define ENGINE_PROFILE_THREAD_NAME(name) tracy::SetThreadName(name)
#else
#define ENGINE_PROFILE_FRAME() ((void)0)
#define ENGINE_PROFILE_SCOPE(name) ((void)0)
#define ENGINE_PROFILE_FUNCTION() ((void)0)
#define ENGINE_PROFILE_PLOT(name, value) ((void)0)
#define ENGINE_PROFILE_MESSAGE(text) ((void)0)
#define ENGINE_PROFILE_THREAD_NAME(name) ((void)(name))
#endif
