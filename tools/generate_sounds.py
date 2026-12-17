#!/usr/bin/env python3
"""Synthesizes the example games' sound effects and music as WAV files (Python standard library only).

Every sound is generated here from sine waves and filtered noise: nothing is downloaded or sampled,
so there are no licensing questions (CC0, like the other generated assets). The output is
deterministic (fixed random seeds). Like the other generated test assets, the files go into the
gitignored assets/ folders of the example games that exist:

    examples/collector/assets/sounds/    pickup.wav, win.wav, wind_loop.wav, music_loop.wav
    examples/destruction/assets/sounds/  impact.wav, debris.wav, wind_loop.wav
    examples/vegetation/assets/sounds/   thunder.wav
    examples/lake/assets/sounds/         wind_loop.wav, thunder.wav, river_loop.wav, drain_roar.wav, splash.wav,
                                         engine_loop.wav

    python3 -I tools/generate_sounds.py          (also run by tools/fetch_test_assets.py)

pickup: a bright two-note chime (0.6 s). win: a rising arpeggio with a held chord (2 s).
impact: a low thud with a noise crack (0.5 s). debris: a clatter of small stone hits (0.9 s).
wind_loop: filtered noise with slow gusts, stereo, loops seamlessly (8 s). music_loop: a calm
four-chord progression (pad, bass, plucked arpeggio), stereo, loops seamlessly (10 s at 96 BPM).
thunder: a crack, then a long rolling rumble of low-passed noise with random swells (7 s); the
engine plays it later and lower for distant flashes (weather.thunder).
"""
import array
import math
import pathlib
import random
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
RATE = 44100


def write_wav(path, channels, samples):
    """samples: floats in [-1, 1], interleaved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", (int(max(-1.0, min(1.0, s)) * 32767.0) for s in samples))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def normalize(samples, peak=0.9):
    m = max(1e-9, max(abs(s) for s in samples))
    return [s * peak / m for s in samples]


def one_pole_lowpass(samples, cutoff):
    a = math.exp(-2.0 * math.pi * cutoff / RATE)
    out, y = [], 0.0
    for x in samples:
        y = (1.0 - a) * x + a * y
        out.append(y)
    return out


def bandpass(samples, freq, q):
    """RBJ biquad band-pass (constant peak gain)."""
    w0 = 2.0 * math.pi * freq / RATE
    alpha = math.sin(w0) / (2.0 * q)
    b0, b1, b2 = alpha, 0.0, -alpha
    a0, a1, a2 = 1.0 + alpha, -2.0 * math.cos(w0), 1.0 - alpha
    b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
    out, x1, x2, y1, y2 = [], 0.0, 0.0, 0.0, 0.0
    for x in samples:
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, x, y1, y
        out.append(y)
    return out


def crossfade_loop(samples, channels, fade_frames):
    """The last fade_frames frames fade into the first ones, so the result loops without a click."""
    frames = len(samples) // channels - fade_frames
    out = samples[: frames * channels]
    for i in range(fade_frames):
        t = i / fade_frames
        g_in, g_out = math.sin(t * math.pi / 2.0), math.cos(t * math.pi / 2.0)
        for c in range(channels):
            out[i * channels + c] = samples[i * channels + c] * g_in + samples[(frames + i) * channels + c] * g_out
    return out


def pickup():
    n = int(0.6 * RATE)
    out = []
    for i in range(n):
        t = i / RATE
        s = 0.0
        for start, f in ((0.0, 1318.5), (0.08, 1975.5)):  # E6 then B6
            if t >= start:
                u = t - start
                env = min(1.0, u / 0.004) * math.exp(-u * 7.0)
                s += env * (math.sin(2 * math.pi * f * u) + 0.3 * math.sin(2 * math.pi * 2.0 * f * u))
        out.append(s)
    return normalize(out, 0.8)


def win():
    n = int(2.0 * RATE)
    notes = [523.25, 659.25, 783.99, 1046.5]  # C5 E5 G5 C6
    out = []
    for i in range(n):
        t = i / RATE
        s = 0.0
        for k, f in enumerate(notes):
            start = k * 0.12
            if t >= start:
                u = t - start
                env = min(1.0, u / 0.01) * math.exp(-u * (1.2 if k == 3 else 2.5))
                s += env * (math.sin(2 * math.pi * f * u) + 0.25 * math.sin(2 * math.pi * 3.0 * f * u))
        out.append(s)
    return normalize(out, 0.8)


def impact():
    rng = random.Random(7)
    n = int(0.5 * RATE)
    noise = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    crack = one_pole_lowpass(noise, 2500.0)
    out, phase = [], 0.0
    for i in range(n):
        t = i / RATE
        f = 40.0 + 90.0 * math.exp(-t * 18.0)  # pitch drops from 130 to 40 Hz
        phase += 2 * math.pi * f / RATE
        body = math.sin(phase) * min(1.0, t / 0.002) * math.exp(-t * 9.0)
        out.append(body + 0.5 * crack[i] * math.exp(-t * 40.0))
    return normalize(out, 0.9)


def debris():
    rng = random.Random(11)
    n = int(0.9 * RATE)
    out = [0.0] * n
    t0 = 0.0
    for k in range(14):  # small hits, sparser and quieter as they settle
        start = int(t0 * RATE)
        length = int(rng.uniform(0.03, 0.08) * RATE)
        burst = bandpass([rng.uniform(-1.0, 1.0) for _ in range(length)], rng.uniform(900.0, 3200.0), 4.0)
        gain = 0.9 * math.exp(-k * 0.18) * rng.uniform(0.5, 1.0)
        for i in range(length):
            if start + i < n:
                out[start + i] += gain * burst[i] * math.exp(-i / RATE * 60.0)
        t0 += rng.uniform(0.02, 0.09)
    return normalize(out, 0.8)


def wind_loop():
    seconds, fade = 8.0, 1.0
    n = int((seconds + fade) * RATE)
    channels = []
    for seed in (3, 4):  # decorrelated left and right
        rng = random.Random(seed)
        noise = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        low = one_pole_lowpass(one_pole_lowpass(noise, 500.0), 900.0)
        whistle = bandpass(noise, 700.0, 6.0)
        ch = []
        for i in range(n):
            t = i / RATE
            gust = 0.55 + 0.3 * math.sin(2 * math.pi * t / 4.0 + seed) + 0.15 * math.sin(2 * math.pi * t / 1.7)
            ch.append(gust * (low[i] * 3.0 + 0.25 * whistle[i] * gust))
        channels.append(ch)
    inter = [channels[i % 2][i // 2] for i in range(2 * n)]
    return normalize(crossfade_loop(inter, 2, int(fade * RATE)), 0.6)


def music_loop():
    bpm = 96.0
    beat = 60.0 / bpm
    bars = 4
    seconds = bars * 4 * beat  # 10 s
    n = int(seconds * RATE)
    # I - vi - IV - V in C major, one chord per bar
    chords = [(261.63, 329.63, 392.00), (220.00, 261.63, 329.63), (174.61, 220.00, 261.63), (196.00, 246.94, 293.66)]
    left = [0.0] * n
    right = [0.0] * n
    for bar, chord in enumerate(chords):
        bar_start = bar * 4 * beat
        # Pad: the chord held for the bar, soft attack and release.
        for f in chord:
            for i in range(int(bar_start * RATE), int((bar_start + 4 * beat) * RATE)):
                u = i / RATE - bar_start
                env = min(1.0, u / 0.4) * min(1.0, (4 * beat - u) / 0.4)
                s = 0.12 * env * (math.sin(2 * math.pi * f * u) + 0.2 * math.sin(2 * math.pi * 2.0 * f * u + 0.5))
                left[i] += s
                right[i] += s * 0.9
        # Bass: the root an octave down on beats 1 and 3.
        for b in (0, 2):
            start = bar_start + b * beat
            f = chord[0] / 2.0
            for i in range(int(start * RATE), min(n, int((start + 1.5 * beat) * RATE))):
                u = i / RATE - start
                s = 0.3 * min(1.0, u / 0.01) * math.exp(-u * 2.0) * math.sin(2 * math.pi * f * u)
                left[i] += s
                right[i] += s
        # Arpeggio: eighth notes up and down the chord, panned left and right.
        pattern = [0, 1, 2, 1, 0, 1, 2, 1]
        for k, idx in enumerate(pattern):
            start = bar_start + k * beat / 2.0
            f = chord[idx] * 2.0
            pan = 0.3 if k % 2 == 0 else 0.7
            for i in range(int(start * RATE), min(n, int((start + beat) * RATE))):
                u = i / RATE - start
                s = 0.16 * min(1.0, u / 0.003) * math.exp(-u * 6.0) * (
                    math.sin(2 * math.pi * f * u) + 0.15 * math.sin(2 * math.pi * 3.0 * f * u))
                left[i] += s * (1.0 - pan)
                right[i] += s * pan
    # The loop restarts on the first chord: the release of the last bar is short, no crossfade needed.
    inter = [0.0] * (2 * n)
    inter[0::2] = left
    inter[1::2] = right
    return normalize(inter, 0.7)


def thunder():
    rng = random.Random(23)
    seconds = 7.0
    n = int(seconds * RATE)
    noise = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    # The crack: bright noise, a few ms attack, gone in a quarter second.
    crack = one_pole_lowpass(noise, 3500.0)
    # The rumble: noise low-passed twice (the deep roll) plus a little mid band for texture.
    deep = one_pole_lowpass(one_pole_lowpass(noise, 120.0), 180.0)
    mid = bandpass(noise, 350.0, 1.2)
    # Rolling swells: a sum of smooth bumps at random times (echoes off clouds and hills).
    swells = []
    t = 0.15
    while t < seconds - 1.0:
        swells.append((t, rng.uniform(0.35, 1.0) * math.exp(-t * 0.35), rng.uniform(0.25, 0.7)))
        t += rng.uniform(0.25, 0.8)
    out = []
    for i in range(n):
        u = i / RATE
        env = min(1.0, u / 0.05) * math.exp(-u * 0.45) * min(1.0, (seconds - u) / 1.0)
        roll = 0.25
        for (t0, gain, width) in swells:
            d = (u - t0) / width
            if -3.0 < d < 3.0:
                roll += gain * math.exp(-d * d)
        c = crack[i] * min(1.0, u / 0.004) * math.exp(-u * 14.0)
        out.append(1.2 * c + env * roll * (deep[i] * 14.0 + 0.6 * mid[i]))
    return normalize(out, 0.9)


def river_loop():
    """Running water: band-limited noise with fast bubbling swells, stereo, loops (6 s)."""
    seconds, fade = 6.0, 1.0
    n = int((seconds + fade) * RATE)
    channels = []
    for seed in (31, 32):
        rng = random.Random(seed)
        noise = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        body = bandpass(noise, 900.0, 0.7)
        hiss = one_pole_lowpass(noise, 6000.0)
        rush = one_pole_lowpass(noise, 300.0)
        ch = []
        for i in range(n):
            t = i / RATE
            swell = 0.7 + 0.2 * math.sin(2 * math.pi * t * 2.3 + seed) + 0.1 * math.sin(2 * math.pi * t * 5.7)
            ch.append(swell * (0.9 * body[i] + 0.35 * hiss[i] + 2.2 * rush[i]))
        channels.append(ch)
    inter = [channels[i % 2][i // 2] for i in range(2 * n)]
    return normalize(crossfade_loop(inter, 2, int(fade * RATE)), 0.6)


def drain_roar():
    """A big drain: a deep rumble with a slow swirling gurgle, stereo, loops (8 s)."""
    seconds, fade = 8.0, 1.0
    n = int((seconds + fade) * RATE)
    channels = []
    for seed in (41, 42):
        rng = random.Random(seed)
        noise = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        deep = one_pole_lowpass(one_pole_lowpass(noise, 160.0), 240.0)
        mid = bandpass(noise, 420.0, 1.1)
        ch = []
        for i in range(n):
            t = i / RATE
            swirl = 0.65 + 0.35 * math.sin(2 * math.pi * t / 2.0 + seed)
            gurgle = 0.5 + 0.5 * math.sin(2 * math.pi * (3.0 + 1.5 * math.sin(2 * math.pi * t / 4.0)) * t)
            ch.append(deep[i] * 14.0 * swirl + mid[i] * 0.9 * gurgle * swirl)
        channels.append(ch)
    inter = [channels[i % 2][i // 2] for i in range(2 * n)]
    return normalize(crossfade_loop(inter, 2, int(fade * RATE)), 0.85)


def splash():
    """A short water splash (0.7 s): a bright burst that falls into a bubbly tail."""
    rng = random.Random(51)
    n = int(0.7 * RATE)
    noise = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    bright = bandpass(noise, 2400.0, 0.8)
    low = one_pole_lowpass(noise, 500.0)
    out = []
    for i in range(n):
        u = i / RATE
        env = min(1.0, u / 0.006) * math.exp(-u * 7.0)
        bubble = math.sin(2 * math.pi * (500.0 + 900.0 * u) * u) * math.exp(-u * 11.0) * 0.4
        out.append(env * (bright[i] * 1.2 + low[i] * 1.5) + bubble)
    return normalize(out, 0.8)


def engine_loop():
    """An outboard motor idling: a 38 Hz pulse train with harmonics and noise, loops (2 s, 50 firings)."""
    seconds = 2.0
    n = int(seconds * RATE)
    rng = random.Random(61)
    noise = one_pole_lowpass([rng.uniform(-1.0, 1.0) for _ in range(n)], 900.0)
    out = []
    for i in range(n):
        t = i / RATE
        ph = (t * 25.0) % 1.0
        pulse = math.exp(-ph * 9.0)
        tone = sum(math.sin(2 * math.pi * 50.0 * k * t) / k for k in (1, 2, 3, 4))
        out.append(0.5 * pulse * tone + 0.25 * noise[i] * (0.5 + pulse))
    return normalize(out, 0.7)


GAMES = {
    "collector": {"pickup.wav": (1, pickup), "win.wav": (1, win), "wind_loop.wav": (2, wind_loop),
                  "music_loop.wav": (2, music_loop)},
    "destruction": {"impact.wav": (1, impact), "debris.wav": (1, debris), "wind_loop.wav": (2, wind_loop)},
    "vegetation": {"thunder.wav": (1, thunder)},
    "lake": {"wind_loop.wav": (2, wind_loop), "thunder.wav": (1, thunder), "river_loop.wav": (2, river_loop),
             "drain_roar.wav": (2, drain_roar), "splash.wav": (1, splash), "engine_loop.wav": (1, engine_loop)},
}


def main():
    cache = {}
    for game, sounds in GAMES.items():
        folder = ROOT / "examples" / game
        if not folder.is_dir():
            continue
        dest = folder / "assets" / "sounds"
        for name, (channels, fn) in sounds.items():
            if name not in cache:
                cache[name] = fn()
            write_wav(dest / name, channels, cache[name])
        print(f"placed examples/{game}/assets/sounds/ ({', '.join(sounds)}; synthesized)")


if __name__ == "__main__":
    main()
