"""Objective checks on a generated music clip.

Usage: python3 analyze_clip.py <wav> <out_dir> [--bpm 80] [--key "D minor"]
Prints a JSON report and writes a spectrogram + loudness plot.
"""
import argparse
import json
import os

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    scores = []
    for i in range(12):
        for name, prof in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(chroma, np.roll(prof, i))[0, 1]
            scores.append((r, f"{KEYS[i]} {name}"))
    scores.sort(reverse=True)
    return [(k, round(float(r), 3)) for r, k in scores[:3]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("out_dir")
    ap.add_argument("--bpm", type=float, default=None)
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    data, sr = sf.read(a.wav, always_2d=True)  # [samples, channels]
    mono = data.mean(axis=1)
    rep = {"file": os.path.basename(a.wav), "duration_s": round(len(mono) / sr, 2),
           "sample_rate": sr, "channels": data.shape[1]}

    # Loudness and peaks
    meter = pyln.Meter(sr)
    rep["integrated_lufs"] = round(float(meter.integrated_loudness(data)), 1)
    peak = float(np.max(np.abs(data)))
    rep["peak_dbfs"] = round(20 * np.log10(peak + 1e-12), 2)
    rep["clipped_samples"] = int(np.sum(np.abs(data) >= 0.999))
    rms = float(np.sqrt(np.mean(mono ** 2)))
    rep["crest_factor_db"] = round(20 * np.log10(peak / (rms + 1e-12)), 1)

    # Loudness over time (1 s windows) to find dropouts and the ending
    win = sr
    sec_db = [round(20 * np.log10(np.sqrt(np.mean(mono[i:i + win] ** 2)) + 1e-12), 1)
              for i in range(0, len(mono) - win + 1, win)]
    rep["rms_db_per_second"] = sec_db
    body = np.median(sec_db[:-5]) if len(sec_db) > 6 else np.median(sec_db)
    quiet = [i for i, v in enumerate(sec_db) if v < body - 12]
    rep["seconds_12db_below_body"] = quiet

    # Stereo image
    if data.shape[1] == 2:
        L, R = data[:, 0], data[:, 1]
        rep["lr_correlation"] = round(float(np.corrcoef(L, R)[0, 1]), 3)
        mid, side = (L + R) / 2, (L - R) / 2
        rep["side_to_mid_db"] = round(20 * np.log10(np.sqrt(np.mean(side ** 2)) /
                                                    (np.sqrt(np.mean(mid ** 2)) + 1e-12) + 1e-12), 1)

    # Tempo and beat steadiness
    y22 = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=22050)
    tempo, beats = librosa.beat.beat_track(y=y22, sr=22050)
    tempo = float(np.atleast_1d(tempo)[0])
    bt = librosa.frames_to_time(beats, sr=22050)
    ibi = np.diff(bt)
    rep["tempo_bpm_detected"] = round(tempo, 1)
    rep["beat_interval_cv_pct"] = round(float(np.std(ibi) / np.mean(ibi) * 100), 1) if len(ibi) > 2 else None
    if a.bpm:
        cands = [tempo, tempo / 2, tempo * 2]
        best = min(cands, key=lambda t: abs(t - a.bpm))
        rep["tempo_vs_requested"] = f"{round(best, 1)} vs {a.bpm} (octave-adjusted)"

    # Key
    rep["key_top3"] = estimate_key(y22, 22050)
    if a.key:
        rep["key_requested"] = a.key

    # Frequency balance (share of energy per band)
    S = np.abs(librosa.stft(mono.astype(np.float32), n_fft=4096, hop_length=1024)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    tot = S.sum()
    bands = {"sub <60": (0, 60), "bass 60-250": (60, 250), "low-mid 250-2k": (250, 2000),
             "high-mid 2k-6k": (2000, 6000), "high 6k-16k": (6000, 16000), "air >16k": (16000, sr / 2)}
    rep["energy_share_pct"] = {k: round(float(S[(freqs >= lo) & (freqs < hi)].sum() / tot * 100), 2)
                               for k, (lo, hi) in bands.items()}
    roll = librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=sr, roll_percent=0.99)[0]
    rep["bandwidth_hz_99pct_median"] = int(np.median(roll))
    flat = librosa.feature.spectral_flatness(S=np.sqrt(S))[0]
    rep["spectral_flatness_median"] = round(float(np.median(flat)), 4)

    # Plots: spectrogram + loudness curve
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 1]})
    Sdb = librosa.amplitude_to_db(np.sqrt(S), ref=np.max)
    librosa.display.specshow(Sdb, sr=sr, hop_length=1024, x_axis="time", y_axis="log", ax=ax[0], cmap="magma")
    ax[0].set_title(f"{rep['file']}  |  spectrogram (log frequency)")
    ax[1].plot(np.arange(len(sec_db)) + 0.5, sec_db, marker="o")
    ax[1].set_ylabel("RMS dB")
    ax[1].set_xlabel("seconds")
    ax[1].set_xlim(0, rep["duration_s"])
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    png = os.path.join(a.out_dir, os.path.splitext(rep["file"])[0] + "_analysis.png")
    fig.savefig(png, dpi=90)
    rep["plot"] = png
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
