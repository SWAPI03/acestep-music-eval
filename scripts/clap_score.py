"""Prompt-match score: cosine similarity between a clip and its caption using LAION CLAP (music checkpoint).

Usage: python3 -I clap_score.py prompts.json out.csv DIR [DIR ...]
Clip names must contain _NN_ (prompt id), e.g. ace_03_future_bass_vlog_s42.wav or mh_03_future_bass_vlog.wav.
"""
import csv, json, os, re, sys

import librosa
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

MODEL = "laion/clap-htsat-unfused"  # larger_clap_music loads with untrained weights here


def _emb(o):
    # transformers 5 returns a model output; the projected embedding is pooler_output
    return o if isinstance(o, torch.Tensor) else o.pooler_output


def main():
    prompts = {p["id"]: p for p in json.load(open(sys.argv[1], encoding="utf-8"))}
    out_csv, dirs = sys.argv[2], sys.argv[3:]
    torch.set_num_threads(os.cpu_count() or 2)
    model = ClapModel.from_pretrained(MODEL).eval()
    proc = ClapProcessor.from_pretrained(MODEL)

    ids = sorted(prompts)
    with torch.no_grad():
        t = proc(text=[prompts[i]["caption"] for i in ids], return_tensors="pt", padding=True)
        temb = _emb(model.get_text_features(**t))
        temb = torch.nn.functional.normalize(temb, dim=-1)
    text_by_id = {i: temb[k] for k, i in enumerate(ids)}

    rows = []
    for d in dirs:
        for fn in sorted(f for f in os.listdir(d) if f.endswith(".wav")):
            m = re.search(r"_(\d\d)_", fn)
            if not m:
                continue
            pid = m.group(1)
            y, _ = librosa.load(os.path.join(d, fn), sr=48000, mono=True)
            # CLAP sees 10 s windows; average three windows across the clip so the whole 30 s counts
            segs = [y[i * 48000 * 10:(i + 1) * 48000 * 10] for i in range(3)]
            segs = [s for s in segs if len(s) > 48000]
            with torch.no_grad():
                a = proc(audio=segs, sampling_rate=48000, return_tensors="pt")
                aemb = torch.nn.functional.normalize(_emb(model.get_audio_features(**a)), dim=-1).mean(0)
                aemb = torch.nn.functional.normalize(aemb, dim=-1)
                sims = {i: float(aemb @ text_by_id[i]) for i in ids}
            own = sims[pid]
            # rank of the right caption among all 10 captions (1 = the clip matches its own prompt best)
            rank = 1 + sum(1 for i in ids if sims[i] > own)
            rows.append({"run": os.path.basename(os.path.normpath(d)), "file": fn, "id": pid,
                         "clap": round(own, 4), "clap_rank": rank})
            print(rows[-1], flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
