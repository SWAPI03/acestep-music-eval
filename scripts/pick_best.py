"""Best-of-N picker for ACE-Step clips vs the Magic Hour baseline.

Pools every candidate from the given runs, rejects broken clips, ranks the rest, and writes
the top K per prompt for a final listen.

Reject rules (any one rejects):
  dead_tail_s >= 3        music stops 3+ s before the end
  gaps_inside_s > 0       a silent hole in the middle
  clipped > 0             digital clipping
  clap < MH clap - 0.05   matches its prompt clearly worse than Magic Hour does
  vocal prompts: lyric 'heard' < MH heard - 0.15   (sung words are clearly less intelligible)
  repaints: loudness jumps more than 6 dB across the seam (the music audibly restarts)

For takes cut from 40 s with a 3 s fade (FADED runs), the fade itself reads as up to ~3 s of
"tail", so the early-ending rule there is dead_tail_s >= 5 (music really stops before the fade).

Rank: aes_CE (enjoyment) + 0.5 * aes_PQ (production quality) + 2 * clap (prompt match).

Usage: python3 -I pick_best.py <music-eval dir> <K> <out.csv>
"""
import glob, os, sys

import pandas as pd

RUNS = {  # run folder -> metrics csv  (Run A left out: the LM rewrote captions and drifted off-prompt)
    "run_b1": "results_run_b1.csv",
    "b2_shift1": "results_b2_shift1.csv",
    "b3_shift3": "results_b3_shift3.csv",
    "b4_lm4b": "results_b4_lm4b.csv",
    "repaint": "results_repaint.csv",  # best tail-only rejects with the ending regenerated
    "c1_cut30": "results_c1_cut30.csv",  # 40 s generations cut to 30 s with a 3 s fade
    "c2_hindi": "results_c2_hindi.csv",  # 09 only, vocal language forced to Hindi
    "d1_cut30": "results_d1_cut30.csv",  # 8 more seeds for the 8 prompts that were not clear wins
    "d2_cut30": "results_d2_cut30.csv",  # same 8 prompts at guidance (CFG) 5 instead of 7
    "e1_cut30": "results_e1_cut30.csv",  # ACE-formatted prompts (section tags, BPM/key only as settings), XL SFT
    "e2_cut30": "results_e2_cut30.csv",  # same prompts, XL turbo (8 steps)
    "f1_cut30": "results_f1_cut30.csv",  # original prompts, XL turbo (8 steps)
    "g1_cut30": "results_g1_cut30.csv",  # 16 more seeds of the f1 setup
    "i1_cut30": "results_i1_cut30.csv",  # f1 setup with DCW 0.02/0.06 (ACE-Step's Think-mode values)
    "j1_cut30": "results_j1_cut30.csv",  # DCW 0.02/0.09 (stronger high band: harsher again, not adopted)
    "k1_cut30": "results_k1_cut30.csv",  # DCW 0.02/0.06, 24 more takes for prompts 01 02 04 05 08 09
}
FADED = {"c1_cut30", "c2_hindi", "d1_cut30", "d2_cut30", "e1_cut30", "e2_cut30", "f1_cut30", "g1_cut30", "i1_cut30", "j1_cut30", "k1_cut30"}


def main():
    root, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rd = lambda f, **kw: pd.read_csv(os.path.join(root, f), dtype={"id": str}, **kw)
    cat = lambda pat: pd.concat([pd.read_csv(f, dtype={"id": str}) for f in sorted(glob.glob(os.path.join(root, pat)))],
                                ignore_index=True)
    clap = cat("results_clap*.csv")
    lyr = cat("results_lyrics*.csv") if glob.glob(os.path.join(root, "results_lyrics*.csv")) else None

    mh = rd("results_mh_baseline.csv").merge(clap[clap.run == "baseline_mh"][["file", "clap"]], on="file")
    if lyr is not None:
        mh = mh.merge(lyr[lyr.run == "baseline_mh"][["file", "heard"]], on="file", how="left")
    mh = mh.set_index("id")

    pool = []
    for run, f in RUNS.items():
        d = rd(f)
        d["run"] = run
        d = d.merge(clap[clap.run == run][["file", "clap"]], on="file")
        if lyr is not None:
            d = d.merge(lyr[lyr.run == run][["file", "heard", "transcript"]], on="file", how="left")
        pool.append(d)
    pool = pd.concat(pool, ignore_index=True)
    seam_f = os.path.join(root, "results_repaint_seam.csv")
    if os.path.exists(seam_f):
        pool = pool.merge(pd.read_csv(seam_f), on="file", how="left")
    pool["seed"] = pool.file.str.extract(r"_s(\d+)\.wav")[0]  # for repaints: the repaint seed

    why = []
    for _, r in pool.iterrows():
        m = mh.loc[r.id]
        w = []
        if r.dead_tail_s >= (5 if r.run in FADED else 3): w.append(f"dead tail {r.dead_tail_s:.0f}s")
        if r.gaps_inside_s > 0: w.append("gap inside")
        if r.clipped > 0: w.append("clipping")
        if r.clap < m.clap - 0.05: w.append("off-prompt")
        if pd.notna(r.get("seam_jump_db")) and abs(r.seam_jump_db) > 6: w.append("seam jump")
        if "heard" in r and pd.notna(r.get("heard")) and pd.notna(m.get("heard")) and r.heard < m.heard - 0.15:
            w.append("lyrics unclear")
        why.append("; ".join(w))
    pool["reject"] = why
    pool["score"] = pool.aes_CE + 0.5 * pool.aes_PQ + 2 * pool.clap
    mh["score"] = mh.aes_CE + 0.5 * mh.aes_PQ + 2 * mh.clap

    ok = pool[pool.reject == ""].sort_values("score", ascending=False)
    picks = ok.groupby("id").head(k).sort_values(["id", "score"], ascending=[True, False])
    cols = ["id", "run", "seed", "file", "aes_CE", "aes_PQ", "clap", "dead_tail_s", "score"]
    if "heard" in picks:
        cols.insert(7, "heard")
    picks[cols].to_csv(out, index=False)
    pool.to_csv(out.replace(".csv", "_pool.csv"), index=False)

    print(f"pool {len(pool)} clips, {len(ok)} pass the filters")
    print(pool[pool.reject != ""].reject.str.split("; ").explode().value_counts().to_string())
    print()
    for pid in sorted(mh.index):
        m = mh.loc[pid]
        p = picks[picks.id == pid]
        n_ok = (ok.id == pid).sum()
        line = f"{pid}  MH score {m.score:.2f} (CE {m.aes_CE:.2f}, clap {m.clap:.2f}, tail {m.dead_tail_s:.0f}s)  | {n_ok:2d} clean"
        if len(p):
            b = p.iloc[0]
            line += f" | best {b.run}/s{b.seed} score {b.score:.2f} (CE {b.aes_CE:.2f}, clap {b.clap:.2f}) {'AHEAD' if b.score > m.score else 'behind'}"
        else:
            line += " | NO clean candidate"
        print(line)


if __name__ == "__main__":
    main()
