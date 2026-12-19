"""Tonal balance of a clip: how much of the mix sits in each band (median over frames).

  pres_db : 2-6 kHz energy / total   (presence band: too much reads as harsh or grainy)
  air_db  : 6-16 kHz energy / total
  low_db  : 20-250 Hz energy / total
Only the first 27 s count, so the 3 s fade on our cut clips does not skew it.

Usage: python3 -I balance_check.py OUT.csv RUN_DIR [RUN_DIR ...]   (run name = folder name;
       a folder called baseline_mh is labelled baseline_mh)
"""
import glob, os, sys
import numpy as np, pandas as pd, soundfile as sf, librosa


def bands(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    m = y.mean(1)[: int(27 * sr)]
    S = np.abs(librosa.stft(m, n_fft=2048, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    tot = S.sum(0) + 1e-12
    r = lambda a, b: float(10 * np.log10(np.median(S[(f >= a) & (f < b)].sum(0) / tot) + 1e-12))
    return dict(pres_db=round(r(2000, 6000), 1), air_db=round(r(6000, 16000), 1), low_db=round(r(20, 250), 1))


if __name__ == "__main__":
    out, dirs = sys.argv[1], sys.argv[2:]
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.wav"))):
            x = bands(f)
            x.update(run=os.path.basename(os.path.normpath(d)), file=os.path.basename(f))
            rows.append(x)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} clips -> {out}")
