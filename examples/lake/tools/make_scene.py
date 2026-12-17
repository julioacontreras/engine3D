#!/usr/bin/env python3
"""Writes scenes/main.json, scenes/spillway.json and scripts/valley.lua from the key coordinates that
make_valley.py found (assets/terrain/valley.json). Run make_valley.py and make_props.py first:

    python3 -I examples/lake/tools/make_scene.py

The scenes are committed; run this only when the valley changes.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.normpath(os.path.join(HERE, ".."))
V = json.load(open(os.path.join(GAME, "assets", "terrain", "valley.json")))

LEVEL = V["level"]
SP = V["spillway"]
DRAIN_RATE = int(round(V["lake"]["volume_m3"] / 75.0, -3))   # the lake drains in about 75 s
RIM_H = 29.2   # rim height above the origin of props/spillway.glb (make_props.py)
GLB = "assets/props/%s.glb"


def pos(x, y, z):
    return [round(x, 2), round(y, 2), round(z, 2)]


def prop(id_, model, p, yaw=0.0, name=None, scale=1.0, extra=None):
    e = {"id": id_, "transform": {"position": pos(*p), "rotation": [0, yaw, 0]},
         "mesh_renderer": {"model": GLB % model if "/" not in model else model}}
    if scale != 1.0:
        e["transform"]["scale"] = scale
    if name:
        e["name"] = name
    if extra:
        e.update(extra)
    return e


def terrain_entity(with_vegetation):
    t = {
        "id": "land", "name": "Valley",
        "terrain": {
            "size": V["terrain"]["size"], "resolution": V["terrain"]["resolution"], "height": V["terrain"]["height"],
            "heightmap": V["terrain"]["heightmap"],
            "material": {"snow_height": 0.88, "snow_blend": 0.05, "beach_height": LEVEL + 1.0, "rock_slope": 36, "rock_blend": 9, "dirt_amount": 0.3,
                         "grass_tint": [0.8, 1.0, 0.7], "dirt_tint": [0.7, 0.58, 0.45], "rock_tint": [0.95, 0.95, 1.0]},
        },
    }
    if with_vegetation:
        t["vegetation"] = {
            "seed": 4,
            "trunks": {"pool": True, "budget": 64, "distance": 40},
            "grass": {"density": 60, "height": 0.3, "width": 0.022, "distance": 60, "height_range": [LEVEL + 1.5, 230],
                      "max_slope": 30, "water_margin": 1.0},
            "layers": [
                {"name": "pines", "model": "assets/trees/pine.gltf", "density": 0.0045, "scale": [0.8, 1.5],
                 "slope": [0, 36], "height": [141, 235], "on": ["grass", "dirt"], "water_margin": 2.0,
                 "cluster": 0.85, "cluster_size": 160, "collider": {"radius": 0.3, "height": 6}},
                {"name": "boulders", "model": "assets/rocks/boulder_01/boulder_01_1k.gltf", "density": 0.0007,
                 "scale": [0.8, 3.2], "slope": [6, 60], "on": ["rock", "dirt", "grass"], "cluster": 0.5,
                 "align": 0.6, "sink": 0.35, "sway": 0, "impostor": {"distance": 70},
                 "collider": {"radius": 0.55, "height": 1.1}},
            ],
        }
    return t


def sky_entities(state="clear"):
    return [
        {"id": "sky",
         "environment": {"sky": "atmosphere", "exposure": 0.7,
                         "fog": {"density": 0.00022, "anisotropy": 0.75, "height": 150, "height_falloff": 0.008,
                                 "range": 4000}},
         "clouds": {"coverage": 0.38, "type": 0.55, "bottom": 1500, "top": 3800},
         "weather": {"state": state, "thunder": "assets/sounds/thunder.wav"}},
        {"id": "sun", "name": "Sun", "transform": {"rotation": [-52, 130, 0]},
         "light": {"type": "directional", "color": [1, 0.96, 0.9], "intensity": 100000, "casts_shadows": True}},
        {"id": "wind", "wind": {"direction": 250, "speed": 5, "gusts": 0.5, "gust_size": 40, "turbulence": 0.3}},
    ]


def water_component(level, fill_from, drains, sources):
    return {
        "size": V["water"]["size"], "cell_size": V["water"]["cell_size"],
        "level": level, "fill_from": fill_from,
        "borders": {"-x": "closed", "+x": "open", "-z": "closed", "+z": "closed"},
        "damping": 0.04, "bed_drag": 0.1, "max_speed": 25, "wet_decay": 240,
        "sources": sources, "drains": drains,
        "rain_from_weather": True, "weather_rain": 60,
        "wind_speed": 5, "wind_direction": 250, "fetch": 2500, "wave_scale": 1.0, "choppiness": 0.8,
        "quality": "medium",
        "deep_color": [0.008, 0.04, 0.05], "shallow_color": [0.25, 0.55, 0.5], "clarity": 6,
        "foam_amount": 0.25, "shore_foam": 0.4, "flow_foam": 0.15, "subsurface": 1, "refraction": 1,
        "wakes": 1, "caustics": 1, "wetness": 1,
    }


def main():
    lake = V["lake"]
    cx, cz = -390.0, 10.0
    river = V["river"]["source"]
    tail = V["gorge"]["tailrace"]
    d = V["dam"]
    vil = V["village"]
    br = V["bridge"]
    jt = V["jetty"]
    ents = sky_entities()
    ents.append(terrain_entity(True))
    ents.append({
        "id": "lake", "name": "Reservoir", "transform": {"position": [V["water"]["centre"][0], 0, V["water"]["centre"][1]]},
        "water": water_component(
            LEVEL, [cx, cz],
            [{"id": "spillway", "position": [SP["x"], SP["z"]], "radius": 6, "rate": DRAIN_RATE, "reach": 600,
              "enabled": False, "swirl": 90, "core_radius": 3.5, "max_funnel": 6}],
            [{"id": "river", "position": river, "radius": 8, "rate": 45, "enabled": True},
             {"id": "tailrace", "position": tail, "radius": 5, "rate": 4, "enabled": True}]),
    })
    # concrete: the dam (profile also baked in the heightmap) and the spillway
    ents.append(prop("dam", "dam", (d["x_upstream_face"], d["base_y"], d["z"]), 90, "Dam", extra={
        "rigid_body": {"type": "static"}, "collider": {"shape": "convex_hull", "mesh": True}}))
    ents.append(prop("spillway_ring", "spillway", (SP["x"], SP["rim_y"] - RIM_H, SP["z"]), 0, "Spillway"))
    # the drowned village on the terrace
    y = vil["terrace_y"] - 0.15
    north = [("house_a", -535, 99), ("house_b", -497, 98), ("house_c", -457, 99), ("house_d", -412, 98), ("house_a", -372, 99)]
    south = [("house_b", -535, 142), ("house_a", -495, 143), ("house_c", -452, 141), ("house_d", -410, 144)]
    for k, (m, x, z) in enumerate(north):
        ents.append(prop("house_n%d" % k, m, (x, y, z), 180, "House", scale=1.3))
    for k, (m, x, z) in enumerate(south):
        ents.append(prop("house_s%d" % k, m, (x, y, z), 0, "House", scale=1.3))
    ents.append(prop("church", "church", (-366, y, 146), 0, "Church"))
    ents.append(prop("bridge", "bridge", (br["x"], br["floor_y"] - 0.4, br["z"]), 90, "Old bridge"))
    ents.append(prop("old_road", "assets/terrain/road.gltf", (0, 0, 0), 0, "Old road"))
    # jetty, boats
    jy = LEVEL + 0.8
    ents.append(prop("jetty", "jetty", (jt["x"], jy, jt["z"] - 3.0), -90, "Jetty"))
    ents.append(prop("motorboat", "motorboat", (jt["x"] + 3.6, LEVEL + 0.25, jt["z"] + 14.0), 180, "Motorboat", extra={
        "rigid_body": {"type": "dynamic", "mass": 900, "linear_damping": 0.25, "angular_damping": 2.5},
        "buoyancy": {"volume": 2.4, "drag": 1.2, "angular_drag": 2.0, "samples": 4},
        "collider": {"shape": "box", "size": [2.0, 1.0, 5.8], "offset": [0, 0.05, 0]},
        "audio_source": {"clip": "assets/sounds/engine_loop.wav", "volume": 0.0, "loop": True, "autoplay": True,
                         "spatial": True, "min_distance": 6, "max_distance": 300, "bus": "sfx"},
        "script": {"path": "scripts/motorboat.lua", "properties": {"thrust": 5200, "steer": 2600, "max_speed": 16}}}))
    ents.append(prop("kayak", "kayak", (jt["x"] - 3.8, LEVEL + 0.2, jt["z"] + 12.0), 180, "Kayak", extra={
        "rigid_body": {"type": "dynamic", "mass": 110, "linear_damping": 0.3, "angular_damping": 3.0},
        "buoyancy": {"volume": 0.3, "drag": 1.0, "angular_drag": 2.0, "samples": 4},
        "collider": {"shape": "box", "size": [0.6, 0.36, 4.4], "offset": [0, 0.02, 0]},
        "script": {"path": "scripts/kayak.lua", "properties": {"thrust": 420, "steer": 180, "max_speed": 5}}}))
    # the paper boat model is preloaded by a hidden entity so scripts can spawn it
    ents.append({"id": "paper_boat_model", "transform": {"position": [0, 400, 0]},
                 "mesh_renderer": {"model": GLB % "paper_boat", "visible": False}})
    # sound
    ents += [
        {"id": "snd_wind", "audio_source": {"clip": "assets/sounds/wind_loop.wav", "volume": 0.22, "loop": True,
                                            "autoplay": True, "spatial": False, "bus": "ambient"}},
        {"id": "snd_river", "transform": {"position": [-640, 121, river[1] + 0]},
         "audio_source": {"clip": "assets/sounds/river_loop.wav", "volume": 0.7, "loop": True, "autoplay": True,
                          "spatial": True, "min_distance": 25, "max_distance": 500, "bus": "ambient"}},
        {"id": "snd_tailrace", "transform": {"position": [tail[0] + 5, 90, tail[1]]},
         "audio_source": {"clip": "assets/sounds/river_loop.wav", "volume": 0.2, "pitch": 0.75, "loop": True,
                          "autoplay": True, "spatial": True, "min_distance": 25, "max_distance": 600, "bus": "ambient"}},
        {"id": "snd_spillway", "transform": {"position": [SP["x"], LEVEL, SP["z"]]},
         "audio_source": {"clip": "assets/sounds/drain_roar.wav", "volume": 0.0, "loop": True, "autoplay": True,
                          "spatial": True, "min_distance": 40, "max_distance": 900, "bus": "ambient"}},
    ]
    # camera and scripts
    ents.append({"id": "camera", "name": "Camera", "transform": {"position": [-120, 190, -330], "rotation": [-22, 190, 0]},
                 "camera": {"fov": 62, "near": 0.3, "far": 6000},
                 "script": {"path": "scripts/camera.lua", "properties": {"speed": 40, "look_speed": 0.2}}})
    ents.append({"id": "sky_control", "script": {"path": "scripts/sky.lua", "properties": {"preset": "midday"}}})
    ents.append({"id": "race", "script": {"path": "scripts/race.lua", "properties": {"count": 1000}}})
    ents.append({"id": "director", "script": {"path": "scripts/director.lua", "properties": {
        "demo": False, "drain_rate": DRAIN_RATE, "fill_rate": int(DRAIN_RATE * 1.1), "tailrace_cap": 450}}})
    ents.append({"id": "panel", "script": {"path": "scripts/panel.lua"}})
    scene = {"format_version": 1, "name": "Embalse",
             "preload_sounds": ["assets/sounds/splash.wav", "assets/sounds/thunder.wav"],
             "entities": ents}
    out = os.path.join(GAME, "scenes", "main.json")
    with open(out, "w") as f:
        json.dump(scene, f, indent=1)
    print("wrote", out, "(%d entities)" % len(ents))

    # --- the whirlpool close-up: the same valley, a lake held at a low level with the spillway running
    s = sky_entities()
    s[1]["transform"]["rotation"] = [-30, 100, 0]
    s.append(terrain_entity(False))
    s.append({"id": "lake", "transform": {"position": [0, 0, 0]},
              "water": water_component(
                  119.4, [cx, cz],
                  [{"id": "spillway", "position": [SP["x"], SP["z"]], "radius": 6, "rate": 2600, "reach": 90,
                    "enabled": True, "swirl": 90, "core_radius": 3.5, "max_funnel": 6}],
                  [{"id": "feed", "position": [-140, 0], "radius": 30, "rate": 2600, "enabled": True},
                   {"id": "tailrace", "position": tail, "radius": 5, "rate": 200, "enabled": True}])})
    s.append(prop("dam", "dam", (d["x_upstream_face"], d["base_y"], d["z"]), 90, "Dam",
                  extra={"rigid_body": {"type": "static"}, "collider": {"shape": "convex_hull", "mesh": True}}))
    s.append(prop("spillway_ring", "spillway", (SP["x"], SP["rim_y"] - RIM_H, SP["z"]), 0, "Spillway"))
    s.append({"id": "snd_spillway", "transform": {"position": [SP["x"], LEVEL, SP["z"]]},
              "audio_source": {"clip": "assets/sounds/drain_roar.wav", "volume": 0.8, "loop": True, "autoplay": True,
                               "spatial": True, "min_distance": 30, "max_distance": 600, "bus": "ambient"}})
    s.append({"id": "camera", "name": "Camera", "transform": {"position": [-30, 128, -40], "rotation": [-25, 150, 0]},
              "camera": {"fov": 55, "near": 0.3, "far": 6000},
              "script": {"path": "scripts/camera.lua", "properties": {
                  "mode": "orbit", "orbit": {"x": SP["x"], "y": 118, "z": SP["z"], "radius": 42, "height": 16,
                                              "speed": 8, "look_height": 0}}}})
    s.append({"id": "back", "script": {"path": "scripts/back.lua"}})
    scene2 = {"format_version": 1, "name": "Spillway", "entities": s}
    out = os.path.join(GAME, "scenes", "spillway.json")
    with open(out, "w") as f:
        json.dump(scene2, f, indent=1)
    print("wrote", out)

    # --- constants for the scripts
    path = ", ".join("{%d, %.1f}" % (p[0], p[1]) for p in V["river_path"])
    lua = f"""-- Generated by tools/make_scene.py from assets/terrain/valley.json. Do not edit by hand.
return {{
  level = {LEVEL},
  spillway = {{ x = {SP['x']}, z = {SP['z']}, rim_y = {SP['rim_y']}, floor_y = {SP['floor_y']} }},
  basin_volume = {lake['volume_m3']},
  drain_rate = {DRAIN_RATE},
  lake_centre = {{ x = {cx}, z = {cz} }},
  lake_x = {{ {lake['x_range'][0]}, {lake['x_range'][1]} }},
  lake_z = {{ {lake['z_range'][0]}, {lake['z_range'][1]} }},
  river_source = {{ x = {river[0]}, z = {river[1]} }},
  river_mouth = {{ x = {V['river']['mouth'][0]}, z = {V['river']['mouth'][1]} }},
  tailrace = {{ x = {tail[0]}, z = {tail[1]} }},
  dam = {{ x = {d['x_upstream_face']}, crest_y = {d['crest_y']} }},
  village = {{ x = {vil['centre'][0]}, z = {vil['centre'][1]}, y = {vil['terrace_y']} }},
  bridge = {{ x = {br['x']}, z = {br['z']} }},
  jetty = {{ x = {jt['x']}, z = {jt['z']} }},
  river_path = {{ {path} }},   -- {{x, z}} of the river's centre line, upstream to the lake
}}
"""
    out = os.path.join(GAME, "scripts", "valley.lua")
    with open(out, "w") as f:
        f.write(lua)
    print("wrote", out, "- drain rate", DRAIN_RATE, "m3/s")


if __name__ == "__main__":
    main()
