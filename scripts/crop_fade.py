"""Cut long takes to 30 s with a short fade-out, so the music plays to the end.

ACE-Step plans a whole song into whatever duration it is given, so a 30 s request
often ends early (outro, then silence). Generating 40 s and keeping the first 30 s
avoids that. The fade is the same 3 s for every clip.

Usage: python crop_fade.py <in_dir> <out_dir> [--len 30] [--fade 1.5]
"""
import argparse, os

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("in_dir"); ap.add_argument("out_dir")
ap.add_argument("--len", type=float, default=30.0)
ap.add_argument("--fade", type=float, default=3.0)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
for fn in sorted(f for f in os.listdir(a.in_dir) if f.endswith(".wav")):
    y, sr = sf.read(os.path.join(a.in_dir, fn), dtype="float32", always_2d=True)
    n, f = int(a.len * sr), int(a.fade * sr)
    y = y[:n].copy()
    # fade that falls evenly in dB (0 to -60 dB), which the ear hears as a smooth fade-out,
    # then a last 50 ms to true silence; a 1.5 s squared fade sounded like a cut at the end
    t = np.linspace(0.0, 1.0, f, dtype=np.float32)
    g = 10 ** (-60 * t / 20)
    tail = int(0.05 * sr)
    g[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)
    y[-f:] *= g[:, None]
    sf.write(os.path.join(a.out_dir, fn), y, sr, subtype="PCM_16")
    print("cut", fn, f"{len(y) / sr:.1f}s")
