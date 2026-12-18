"""Final score per finalist (Magic Hour vs our top two per prompt), out of 10.

Equal-weight average of the sub-scores that apply:
  Sound   = mean of Audiobox enjoyment, production quality, usefulness (each 1-10)
  Match   = 10 x CLAP / best CLAP among this prompt's finalists
  Lyrics  = 10 x lyric lines sung / most lines sung by any finalist (vocal prompts only;
            Whisper large-v3, IndicWhisper for Hindi)
  Clean   = 10 x (1 - unwanted silence / 30 s); unwanted = early ending of 3+ s on uncut
            takes, plus silent gaps inside
  SongEval = 2 x mean of SongEval coherence, musicality, memorability, clarity (each 1-5);
            vocal naturalness left out so instrumentals and songs are scored the same way.
            Optional: used when results_songeval/finalists.json exists.
"""
import json, os
import re, sys
import pandas as pd

root = sys.argv[1]
rd = lambda f: pd.read_csv(f"{root}/{f}", dtype={"id": str, "seed": str})
pool, picks = rd("picks_top2_pool.csv"), rd("picks_top2.csv")
mh = rd("results_mh_baseline.csv")
clap = rd("results_clap.csv"); mh = mh.merge(clap[clap.run == "baseline_mh"][["file", "clap"]], on="file")
ly = pd.concat([rd(f) for f in ["results_lyrics_final_lv3.csv"]])
ind = rd("results_lyrics_final_indic.csv")
FADED = {"c1_cut30", "c2_hindi"}

rows = []
for _, m in mh.iterrows():
    rows.append(dict(id=m.id, name=f"{m.id}_MH.wav", who="Magic Hour", CE=m.aes_CE, PQ=m.aes_PQ, CU=m.aes_CU,
                     clap=m.clap, tail=m.dead_tail_s, gaps=m.gaps_inside_s, faded=False))
extra = {"09": [("c1_cut30", "ace_09_hindi_ballad_s42.wav", "ace3"), ("run_b1", "ace_09_hindi_ballad_s42.wav", "ace4"),
                ("c2_hindi", "ace_09_hindi_ballad_s22.wav", "ace5"), ("c2_hindi", "ace_09_hindi_ballad_s11.wav", "ace6")]}
for pid, g in picks.groupby("id"):
    items = [(r.run, r.file, f"ace{k}") for k, (_, r) in enumerate(g.iterrows(), 1)] + extra.get(pid, [])
    for run, f, tag in items:
        x = pool[(pool.run == run) & (pool.file == f)].iloc[0]
        seed = re.search(r"_s(\d+)\.wav$", f).group(1)
        rows.append(dict(id=pid, name=f"{pid}_{tag}_{run}_s{seed}.wav", who=f"ACE-Step {tag}", CE=x.aes_CE, PQ=x.aes_PQ,
                         CU=x.aes_CU, clap=x.clap, tail=x.dead_tail_s, gaps=x.gaps_inside_s, faded=run in FADED))
df = pd.DataFrame(rows)
lines = ly.set_index("file").lines_covered.to_dict()
lines.update(ind.set_index("file").lines_covered.to_dict())  # Hindi: IndicWhisper
df["lines"] = df.name.map(lines)
df["Sound"] = df[["CE", "PQ", "CU"]].mean(axis=1)
df["Match"] = 10 * df.clap / df.groupby("id").clap.transform("max")
df["Lyrics"] = 10 * df.lines / df.groupby("id").lines.transform("max")
sil = df.gaps + df["tail"].where((df["tail"] >= 3) & ~df.faded, 0)
df["silence_s"] = sil
df["Clean"] = 10 * (1 - sil / 30)
parts = ["Sound", "Match", "Lyrics", "Clean"]
se_path = f"{root}/results_songeval/finalists.json"
if os.path.exists(se_path):
    se = json.load(open(se_path))
    key = df.name.str.replace(".wav", "", regex=False)
    for dim in ["Coherence", "Musicality", "Memorability", "Clarity", "Naturalness"]:
        df["se_" + dim] = key.map(lambda k: se.get(k, {}).get(dim))
    df["SongEval"] = 2 * df[["se_Coherence", "se_Musicality", "se_Memorability", "se_Clarity"]].mean(axis=1)
    parts.insert(1, "SongEval")
df["Final"] = df[parts].mean(axis=1, skipna=True)
df.round(2).to_csv(f"{root}/final_scores.csv", index=False)
pd.set_option("display.width", 200)
print(df[["name"] + parts + ["Final", "lines", "silence_s"]].round(2).to_string(index=False))
