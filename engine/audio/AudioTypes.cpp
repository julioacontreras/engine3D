#include "audio/AudioTypes.h"

#include <algorithm>
#include <cmath>

namespace engine::audio {

bool bus_from_name(std::string_view name, Bus& out) {
    for (std::size_t i = 0; i < kBusNames.size(); ++i) {
        if (kBusNames[i] == name) {
            out = static_cast<Bus>(i);
            return true;
        }
    }
    return false;
}

bool attenuation_from_name(std::string_view name, Attenuation& out) {
    for (std::size_t i = 0; i < kAttenuationNames.size(); ++i) {
        if (kAttenuationNames[i] == name) {
            out = static_cast<Attenuation>(i);
            return true;
        }
    }
    return false;
}

float attenuation_gain(const AttenuationDesc& a, float distance) {
    // The same curves as miniaudio's spatializer (which applies them to playing voices), so
    // the engine's audibility decisions agree with what is heard.
    const float lo = a.min_distance;
    const float hi = a.max_distance;
    if (a.model == Attenuation::None || !(lo < hi) || !(lo > 0.0f)) return 1.0f;
    const float d = std::clamp(std::isfinite(distance) ? distance : hi, lo, hi);
    float g = 1.0f;
    switch (a.model) {
        case Attenuation::Inverse: g = lo / (lo + a.rolloff * (d - lo)); break;
        case Attenuation::Linear: g = 1.0f - a.rolloff * (d - lo) / (hi - lo); break;
        case Attenuation::Exponential: g = std::pow(d / lo, -a.rolloff); break;
        case Attenuation::None: break;
    }
    return std::clamp(g, 0.0f, 1.0f);
}

}  // namespace engine::audio
