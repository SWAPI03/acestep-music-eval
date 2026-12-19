"""Summarise two experiments on the XL turbo setup (plain prompts, 40 s cut to 30 s):

1. Sampler DCW: default 0.05 / 0.02 (runs f1 + g1, 24 takes per prompt) vs 0.02 / 0.06, the values
   ACE-Step's docs give for the planner's Think mode (run i1, 16 takes per prompt). Different songs
   in each arm (the planner is not seed-deterministic), so this compares distributions.
2. Decoder: official VAE vs ScragVAE on the SAME latents (i1, 40 pairs, seeds 30-33).

Inputs (from the repo root): results_balance.csv, results_noise2.csv, songeval_all_takes.csv
Usage: python3 -I scripts/summarize_dcw_decoder.py
"""
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

bal = pd.read_csv("results_balance.csv")
nz = pd.read_csv("results_noise2.csv")
se = pd.read_csv("songeval_all_takes.csv")

mh_bal = bal[bal.run == "baseline_mh"].assign(id=lambda d: d.file.str[3:5]).set_index("id")
d = bal.merge(nz, on=["run", "file"]).merge(se[["run", "file", "SongEval"]], on=["run", "file"], how="left")
t = d[d.run.isin(["f1_cut30", "g1_cut30", "i1_cut30"])].copy()
t["id"] = t.file.str[4:6]
t["dcw"] = np.where(t.run == "i1_cut30", "think_0.02_0.06", "default_0.05_0.02")
t["pres_vs_mh"] = t.pres_db - t.id.map(mh_bal.pres_db)

print("== 1. DCW, medians per prompt ==")
cols = ["pres_vs_mh", "hf_ratio_db", "hf_floor_db", "SongEval"]
print(t.groupby(["id", "dcw"])[cols].median().unstack("dcw").round(2).to_string())
print("\nall prompts, median:")
print(t.groupby("dcw")[cols].median().round(2).to_string())
for c in cols:
    rel = t[c] - t.groupby("id")[c].transform("median")
    a, b = rel[t.dcw.str.startswith("think")], rel[t.dcw.str.startswith("default")]
    print(f"{c}: think - default (within prompt) {a.median() - b.median():+.2f}, Mann-Whitney p={mannwhitneyu(a, b).pvalue:.3g}")

print("\n== 2. Decoder, same latents (i1 seeds 30-33) ==")
p = d[d.run.isin(["i1_cut30", "i1scr_cut30"])].pivot_table(index="file", columns="run",
                                                              values=["SongEval", "hf_floor_db", "hf_ratio_db", "flat_hf", "pres_db"]).dropna()
for m in ["SongEval", "hf_floor_db", "hf_ratio_db", "flat_hf", "pres_db"]:
    x = p[(m, "i1scr_cut30")] - p[(m, "i1_cut30")]
    print(f"{m}: scragvae - official mean {x.mean():+.3f}, median {x.median():+.3f}, scragvae higher on {(x > 0).sum()}/{len(x)}")
