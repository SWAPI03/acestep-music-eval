"""What does ACE-Step's decoder alone do to clean audio?

Compares each Magic Hour clip with the same clip after one pass through ACE-Step's VAE
(encode -> decode), decoded once with the official VAE and once with ScragVAE
(acestep_modal.py::roundtrip_main writes runs/roundtrip_mh/<name>_official.wav and _scragvae.wav).

Columns: hiss measures from noise_check2 for original / official / scragvae, and a per-band
signal-to-difference ratio (dB, after aligning and gain-matching): how faithfully each decoder
reproduces the waveform in that band. Waveform SNR is strict for high bands (a generative decoder
need not keep phase), so read it as "how much the decoder changes", not as audible noise.

Usage: python3 -I roundtrip_check.py BASELINE_DIR ROUNDTRIP_DIR OUT.csv
"""
import glob, os, sys
import numpy as np, pandas as pd, soundfile as sf, librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_check2 import measure  # noqa: E402

EDGES = [(20, 500), (500, 2000), (2000, 6000), (6000, 12000), (12000, 20000)]


def load(p):
    return sf.read(p, dtype="float32", always_2d=True)[0]


def snr_bands(ref, est):
    n = min(len(ref), len(est)); ref, est = ref[:n], est[:n]
    r, e = ref.mean(1), est.mean(1)
    c = np.correlate(r[48000:96000], e[48000 - 200:96000 + 200], "valid")
    lag = int(np.argmax(c)) - 200
    if lag > 0:
        est = np.vstack([est[lag:], np.zeros((lag, 2), np.float32)])
    elif lag < 0:
        est = np.vstack([np.zeros((-lag, 2), np.float32), est[:lag]])
    est = est * ((ref * est).sum() / (est * est).sum())
    R = np.abs(librosa.stft(ref.mean(1), n_fft=2048)) ** 2
    E = np.abs(librosa.stft((ref - est).mean(1), n_fft=2048)) ** 2
    f = librosa.fft_frequencies(sr=48000, n_fft=2048)
    return lag, [round(float(10 * np.log10(R[(f >= a) & (f < b)].sum() / E[(f >= a) & (f < b)].sum())), 1)
                 for a, b in EDGES]


if __name__ == "__main__":
    base, rt, out = sys.argv[1:4]
    rows = []
    for o in sorted(glob.glob(os.path.join(base, "mh_*.wav"))):
        stem = os.path.basename(o)[:-4]
        a, b = os.path.join(rt, f"{stem}_official.wav"), os.path.join(rt, f"{stem}_scragvae.wav")
        if not os.path.exists(a):
            continue
        row = {"clip": stem}
        for tag, p in (("orig", o), ("official", a), ("scragvae", b)):
            if os.path.exists(p):
                for k, v in measure(p).items():
                    row[f"{k}_{tag}"] = v
        for tag, p in (("official", a), ("scragvae", b)):
            if os.path.exists(p):
                lag, snr = snr_bands(load(o), load(p))
                row[f"lag_{tag}"] = lag
                for (lo, hi), v in zip(EDGES, snr):
                    row[f"snr_{tag}_{lo}_{hi}"] = v
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    cols = ["hf_floor_db_orig", "hf_floor_db_official", "hf_floor_db_scragvae"]
    print(d[["clip"] + cols].to_string(index=False))
    print("mean:", d[cols].mean().round(2).to_dict())
