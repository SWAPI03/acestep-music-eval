"""Check repaints: is the kept part unchanged, and is there a jump at the seam?

kept_corr : correlation of repaint vs source over [0, start-1 s]   (1.0 = untouched)
seam_jump : loudness change across the seam (dB, 0.5 s windows either side)
"""
import json, os, re, sys

import numpy as np
import soundfile as sf

root = sys.argv[1]
log = json.load(open(os.path.join(root, "runs/repaint/log.json"), encoding="utf-8"))
rows = []
for c in log["clips"]:
    if "file" not in c:
        continue
    src, _ = sf.read(os.path.join(root, c["src"]), dtype="float32")
    rp, sr = sf.read(os.path.join(root, "runs/repaint", c["file"]), dtype="float32")
    src, rp = src.mean(1), rp.mean(1)
    k = int((c["start"] - 1) * sr)
    corr = float(np.corrcoef(src[:k], rp[:k])[0, 1])
    s = int(c["start"] * sr); w = sr // 2
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
    rows.append((c["file"], round(corr, 3), round(db(rp[s:s + w]) - db(rp[s - w:s]), 1)))
import csv
with open(os.path.join(root, "results_repaint_seam.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "kept_corr", "seam_jump_db"])
    w.writerows(rows)
for r in rows:
    print(*r, sep="\t")
