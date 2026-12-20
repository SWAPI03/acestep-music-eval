"""One row per prompt: the locked ACE-Step pick against Magic Hour's clip, on every automatic measure.

usage: python scripts/final_lineup.py ROOT   (ROOT holds final_picks.json and the results files)
writes ROOT/final_lineup.csv

Sources
  ACE-Step takes: pool_with_songeval.csv (Audiobox, CLAP, endings, SongEval, presence, top-band floor)
  Magic Hour:     results_mh_baseline.csv, results_clap.csv, results_songeval/finalists.json,
                  results_balance.csv, results_noise2.csv
  Lyrics heard:   faster-whisper small, same script for both sides (results_lyrics.csv for Magic Hour,
                  results_lyrics_short*.csv for the picks). Hindi (09) is reported as lines sung,
                  from IndicWhisper (results_lyrics_final_indic.csv, results_lyrics_short_k_hi.csv).
"""
import glob, json, re, sys
import pandas as pd

root = sys.argv[1]
rd = lambda f: pd.read_csv(f"{root}/{f}", dtype={"id": str})
picks = json.load(open(f"{root}/final_picks.json"))
pool = rd("pool_with_songeval.csv")
mh = rd("results_mh_baseline.csv")
clap = rd("results_clap.csv")
se = json.load(open(f"{root}/results_songeval/finalists.json"))
bal, nz = rd("results_balance.csv"), rd("results_noise2.csv")
ly_mh = rd("results_lyrics.csv")
ly_ace = pd.concat([rd(f.split("/")[-1]) for f in sorted(glob.glob(f"{root}/results_lyrics_short*.csv"))
                    if not f.endswith("_hi.csv")])
indic = pd.concat([rd("results_lyrics_final_indic.csv"), rd("results_lyrics_short_k_hi.csv")])

DCW = {"f1_cut30": "API default (0.05/0.02)", "g1_cut30": "API default (0.05/0.02)",
       "i1_cut30": "Think-mode docs (0.02/0.06)", "k1_cut30": "Think-mode docs (0.02/0.06)",
       "j1_cut30": "sweep (0.02/0.09)"}
SE_DIMS = ["Coherence", "Musicality", "Memorability", "Clarity"]

rows = []
for pid, p in sorted(picks.items()):
    run, f = p["ace"].split("/")[1:]
    mf = p["mh"].split("/")[-1]
    a = pool[(pool.run == run) & (pool.file == f)].iloc[0]
    m = mh[mh.file == mf].iloc[0]
    m_bal = bal[(bal.run == "baseline_mh") & (bal.file == mf)].iloc[0]
    m_nz = nz[(nz.run == "baseline_mh") & (nz.file == mf)].iloc[0]
    row = dict(id=pid, prompt=re.sub(r"^mh_\d+_|\.wav$", "", mf), ace_take=f"{run.split('_')[0]} s{a.seed}",
               dcw=DCW.get(run, "?"),
               songeval_ace=a.SongEval, songeval_mh=2 * sum(se[f"{pid}_MH"][d] for d in SE_DIMS) / 4,
               CE_ace=a.aes_CE, CE_mh=m.aes_CE, PQ_ace=a.aes_PQ, PQ_mh=m.aes_PQ,
               clap_ace=a.clap, clap_mh=clap[(clap.run == "baseline_mh") & (clap.file == mf)].clap.iloc[0],
               presence_vs_mh_db=a.pres_db - m_bal.pres_db, top_floor_vs_mh_db=a.hf_floor_db - m_nz.hf_floor_db,
               mh_dead_tail_s=m.dead_tail_s, ace_gaps_s=a.gaps_inside_s)
    if pid == "09":
        tag = f"09_K{a.seed}"
        row["hindi_lines_ace"] = indic[indic.file == f"{tag}.wav"].lines_covered.iloc[0]
        row["hindi_lines_mh"] = indic[indic.file == "09_MH.wav"].lines_covered.iloc[0]
    else:
        h = ly_ace[ly_ace.file == f]
        if len(h):
            row["heard_ace"] = h.heard.iloc[0]
            row["heard_mh"] = ly_mh[(ly_mh.run == "baseline_mh") & (ly_mh.file == mf)].heard.iloc[0]
    rows.append(row)

df = pd.DataFrame(rows).round(2)
df.to_csv(f"{root}/final_lineup.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
