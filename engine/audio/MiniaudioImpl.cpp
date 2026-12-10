// The miniaudio implementation (MIT-0 / public domain), compiled once, without the engine's
// warning flags (third-party code). Ogg Vorbis decoding comes from the stb_vorbis copy that ships
// with miniaudio (public domain / MIT). Only engine/audio/*.cpp include <miniaudio.h>.
#define MINIAUDIO_IMPLEMENTATION
#define STB_VORBIS_HEADER_ONLY
#include <extras/stb_vorbis.c>
#include <miniaudio.h>
#undef STB_VORBIS_HEADER_ONLY
#include <extras/stb_vorbis.c>
