#pragma once

// Writes small 16-bit PCM WAV files for the audio tests.

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "TempGameFolder.h"

namespace engine::test {

// `samples`: interleaved floats in [-1, 1].
inline std::string wav_bytes(const std::vector<float>& samples, std::uint32_t channels, std::uint32_t rate) {
    std::string out;
    auto u32 = [&](std::uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
    };
    auto u16 = [&](std::uint16_t v) {
        out.push_back(static_cast<char>(v & 0xFF));
        out.push_back(static_cast<char>(v >> 8));
    };
    const auto data_bytes = static_cast<std::uint32_t>(samples.size() * 2);
    out += "RIFF";
    u32(36 + data_bytes);
    out += "WAVEfmt ";
    u32(16);
    u16(1);  // PCM
    u16(static_cast<std::uint16_t>(channels));
    u32(rate);
    u32(rate * channels * 2);
    u16(static_cast<std::uint16_t>(channels * 2));
    u16(16);
    out += "data";
    u32(data_bytes);
    for (float s : samples) {
        const auto v = static_cast<std::int16_t>(std::lround(std::fmax(-1.0f, std::fmin(1.0f, s)) * 32767.0f));
        u16(static_cast<std::uint16_t>(v));
    }
    return out;
}

// A constant (DC) mono or stereo clip: easy to measure after mixing.
inline void write_constant_wav(const TempGameFolder& game, const std::string& path, float seconds, float value,
                               std::uint32_t channels = 1, std::uint32_t rate = 48000) {
    std::vector<float> s(static_cast<std::size_t>(seconds * static_cast<float>(rate)) * channels, value);
    game.write(path, wav_bytes(s, channels, rate));
}

// A sine tone.
inline void write_tone_wav(const TempGameFolder& game, const std::string& path, float seconds, float hz,
                           std::uint32_t channels = 1, std::uint32_t rate = 44100) {
    const auto frames = static_cast<std::size_t>(seconds * static_cast<float>(rate));
    std::vector<float> s(frames * channels);
    for (std::size_t i = 0; i < frames; ++i) {
        const float v = 0.5f * std::sin(6.2831853f * hz * static_cast<float>(i) / static_cast<float>(rate));
        for (std::uint32_t c = 0; c < channels; ++c) s[i * channels + c] = v;
    }
    game.write(path, wav_bytes(s, channels, rate));
}

}  // namespace engine::test
