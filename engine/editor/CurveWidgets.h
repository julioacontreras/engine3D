#pragma once

#include "rendering/ParticleEffect.h"

// ImGui editors for the particle editor's over-lifetime curves and color gradients
// (docs/particles-editor.md 3.4). The key operations are in ParticleEditing.h.
namespace engine::editor {

// A graph of the curve over the particle's age (0 = birth, 1 = death): drag a key to move it,
// double-click to add one, right-click a key to remove it; the selected key's exact values
// are editable below the graph. Values are kept in [lo, hi]; the graph shows [view_lo, view_hi],
// widened to fit the keys. Draws the baked samples (what the GPU sees). True when changed.
bool curve_editor(const char* id, fx::Curve& curve, float lo, float hi, float view_lo, float view_hi, const char* unit = "");

// A bar of the gradient (linear colors, shown in sRGB) with a marker per key: drag a marker to
// move it, double-click the bar to add one, right-click a marker to remove it; the selected
// key's color (HDR, linear) and position are editable below. True when changed.
bool gradient_editor(const char* id, fx::Gradient& gradient);

}  // namespace engine::editor
