"""Measure a folder of clips: loudness, ending, tone balance, stereo, tempo/key match, Audiobox Aesthetics.

Usage: python3 -I measure_batch.py <clip_dir> <prompts.json> <out_csv> [--plots DIR]
Clip files must start with '<prefix>_<id>_' (e.g. mh_01_lofi.wav) so they can be matched to prompts.
"""
import argparse
import csv
import json
import os
import re
import sys

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_clip import estimate_key  # noqa: E402
import audiobox_aesthetics.infer as aes_infer  # noqa: E402

NOTE_EQUIV = {"Bb": "A#", "Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#"}
KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def relative_pair(key):
    """Return {key, its relative major/minor} so F major and D minor count as the same notes."""
    root, mode = key.split()
    root = NOTE_EQUIV.get(root, root)
    i = KEYS.index(root)
    if mode == "minor":
        return {f"{root} minor", f"{KEYS[(i + 3) % 12]} major"}
    return {f"{root} major", f"{KEYS[(i - 3) % 12]} minor"}


def _read_wav(meta):
    data, sr = sf.read(meta["path"], always_2d=True, dtype="float32")
    wav = torch.from_numpy(data.T.copy())
    return (wav.mean(0, keepdim=True) if wav.shape[0] > 1 else wav), sr


aes_infer.read_wav = _read_wav


def measure(path, prompt, plot_dir=None):
    data, sr = sf.read(path, always_2d=True)
    mono = data.mean(axis=1)
    r = {"file": os.path.basename(path), "duration_s": round(len(mono) / sr, 2)}
    r["lufs"] = round(float(pyln.Meter(sr).integrated_loudness(data)), 1)
    r["peak_dbfs"] = round(float(20 * np.log10(np.max(np.abs(data)) + 1e-12)), 1)
    r["clipped"] = int(np.sum(np.abs(data) >= 0.999))

    sec = [20 * np.log10(np.sqrt(np.mean(mono[i:i + sr] ** 2)) + 1e-12) for i in range(0, len(mono) - sr + 1, sr)]
    body = float(np.median(sec))
    loud = [i for i, v in enumerate(sec) if v >= body - 12]
    last_music = (max(loud) + 1) if loud else 0
    r["music_ends_s"] = last_music
    r["dead_tail_s"] = round(r["duration_s"] - last_music, 1)
    r["gaps_inside_s"] = sum(1 for i, v in enumerate(sec[:last_music]) if v < body - 12)

    S = np.abs(librosa.stft(mono.astype(np.float32), n_fft=4096, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=4096)
    tot = S.sum()
    r["pct_below_250"] = round(float(S[f < 250].sum() / tot * 100), 1)
    r["pct_250_2k"] = round(float(S[(f >= 250) & (f < 2000)].sum() / tot * 100), 1)
    r["pct_above_2k"] = round(float(S[f >= 2000].sum() / tot * 100), 2)
    if data.shape[1] == 2:
        r["lr_corr"] = round(float(np.corrcoef(data[:, 0], data[:, 1])[0, 1]), 2)

    y22 = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=22050)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y22, sr=22050)[0])[0])
    want = prompt.get("bpm")
    best = min([tempo, tempo / 2, tempo * 2], key=lambda t: abs(t - want)) if want else tempo
    r["bpm_req"], r["bpm_detected"] = want, round(best, 1)
    r["bpm_err_pct"] = round(abs(best - want) / want * 100, 1) if want else None
    top = estimate_key(y22, 22050)
    r["key_req"], r["key_top"] = prompt.get("key"), top[0][0]
    r["key_match"] = (top[0][0] in relative_pair(prompt["key"])) if prompt.get("key") else None

    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        fig, ax = plt.subplots(2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [3, 1]})
        librosa.display.specshow(librosa.amplitude_to_db(np.sqrt(S), ref=np.max), sr=sr, hop_length=1024,
                                 x_axis="time", y_axis="log", ax=ax[0], cmap="magma")
        ax[0].set_title(r["file"])
        ax[1].plot(np.arange(len(sec)) + 0.5, sec, marker="o")
        ax[1].axhline(body - 12, ls="--", c="gray")
        ax[1].set_xlim(0, r["duration_s"])
        ax[1].set_ylabel("RMS dB")
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, os.path.splitext(r["file"])[0] + ".png"), dpi=80)
        plt.close(fig)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir")
    ap.add_argument("prompts")
    ap.add_argument("out_csv")
    ap.add_argument("--plots", default=None)
    a = ap.parse_args()
    prompts = {p["id"]: p for p in json.load(open(a.prompts, encoding="utf-8"))}
    files = sorted(f for f in os.listdir(a.clip_dir) if f.endswith(".wav"))
    rows = []
    for fn in files:
        pid = re.match(r"[a-z]+_(\d\d)_", fn).group(1)
        r = measure(os.path.join(a.clip_dir, fn), prompts[pid], a.plots)
        r["id"] = pid
        rows.append(r)
        print("measured", fn, flush=True)
    pred = aes_infer.initialize_predictor()
    for r in rows:  # one clip at a time keeps memory low
        with torch.no_grad():
            s = pred.forward([{"path": os.path.join(a.clip_dir, r["file"])}])[0]
        for k in ("CE", "CU", "PC", "PQ"):
            r[f"aes_{k}"] = round(float(s[k]), 2)
        print("scored", r["file"], flush=True)
    keys = list(rows[0].keys())
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
