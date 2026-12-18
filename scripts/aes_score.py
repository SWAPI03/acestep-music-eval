"""Score WAV files with Meta Audiobox Aesthetics (PQ, PC, CE, CU), reading audio with soundfile.

Usage: python3 aes_score.py a.wav [b.wav ...] [--trim START END]
"""
import argparse
import json

import numpy as np
import soundfile as sf
import torch

import audiobox_aesthetics.infer as aes_infer


def _read_wav(meta):
    data, sr = sf.read(meta["path"], always_2d=True, dtype="float32")
    if "start_time" in meta:
        data = data[int(meta["start_time"] * sr):int(meta["end_time"] * sr)]
    wav = torch.from_numpy(data.T.copy())
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    return wav, sr


aes_infer.read_wav = _read_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--trim", nargs=2, type=float, default=None)
    a = ap.parse_args()
    pred = aes_infer.initialize_predictor()
    metas = []
    for w in a.wavs:
        m = {"path": w}
        if a.trim:
            m["start_time"], m["end_time"] = a.trim
        metas.append(m)
    out = pred.forward(metas)
    for w, o in zip(a.wavs, out):
        print(json.dumps({"file": w, "trim": a.trim, **{k: round(v, 2) for k, v in o.items()}}))


if __name__ == "__main__":
    main()
