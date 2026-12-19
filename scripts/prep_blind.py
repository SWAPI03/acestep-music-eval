"""Prepare the blind A/B listening set.

For each prompt: the Magic Hour clip and our chosen clip are loudness-matched to -14 LUFS
(integrated), kept below -1 dBFS peak, and exported as MP3 (192 kbps) under opaque random
names, so neither the file name nor the loudness gives the system away.

Usage: python3 -I prep_blind.py picks.json prompts.json OUT_DIR
  picks.json = {"01": {"mh": "path/to/mh.wav", "ace": "path/to/ace.wav"}, ...}
Writes OUT_DIR/audio/*.mp3, OUT_DIR/pairs.json (shown to the page: prompt text and the two
opaque file names) and OUT_DIR/key.json (which file is which: kept private, never published).
"""
import json, os, secrets, subprocess, sys, tempfile

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

TARGET, PEAK = -14.0, 10 ** (-1.0 / 20)


def level(src, dst_mp3):
    y, sr = sf.read(src, dtype="float64", always_2d=True)
    lufs = pyln.Meter(sr).integrated_loudness(y)
    y = y * 10 ** ((TARGET - lufs) / 20)
    pk = np.abs(y).max()
    if pk > PEAK:  # simple soft knee: compress only the samples above the ceiling
        a = np.abs(y)
        over = a > PEAK * 0.9
        knee = PEAK * 0.9
        y[over] = np.sign(y[over]) * (knee + (PEAK - knee) * np.tanh((a[over] - knee) / (PEAK - knee)))
    with tempfile.TemporaryDirectory() as t:
        w = os.path.join(t, "x.wav")
        sf.write(w, y.astype(np.float32), sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", w, "-c:a", "libmp3lame", "-b:a", "192k",
                        dst_mp3], check=True)
    out = sf.read(dst_mp3, dtype="float64", always_2d=True)
    return round(lufs, 1), round(pyln.Meter(out[1]).integrated_loudness(out[0]), 1)


def main():
    picks = json.load(open(sys.argv[1]))
    prompts = {p["id"]: p for p in json.load(open(sys.argv[2], encoding="utf-8"))}
    out = sys.argv[3]
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    pairs, key = [], {}
    for pid in sorted(picks):
        p = prompts[pid]
        names = {}
        for side in ("mh", "ace"):
            nm = secrets.token_hex(4) + ".mp3"
            before, after = level(picks[pid][side], os.path.join(out, "audio", nm))
            names[side] = nm
            key[nm] = {"id": pid, "side": side, "src": picks[pid][side], "lufs_in": before, "lufs_out": after}
            print(pid, side, nm, before, "->", after)
        files = [names["mh"], names["ace"]]
        files.sort()  # order by random name, not by system
        pairs.append({"id": pid, "brief": p["caption"], "instrumental": bool(p["instrumental"]),
                      "lyrics": None if p["instrumental"] else p["lyrics"], "files": files})
    json.dump(pairs, open(os.path.join(out, "pairs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(key, open(os.path.join(out, "key.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
