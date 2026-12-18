# ACE-Step 1.5 music eval

**Status: work in progress.** The blind human listening test and the final audio samples are still to come. Every number below comes from automatic metrics; none of it is a human verdict yet.

## Question

Can the open-source diffusion music model **ACE-Step 1.5** make 30-second clips that listeners prefer over **Magic Hour's AI Music Generator** on the same prompts?

The target: listeners prefer ACE-Step on at least 6 of 10 prompts by majority vote, with ties reported. If it falls short, the write-up reports where each side wins.

## Setup

| | Magic Hour | ACE-Step 1.5 |
|---|---|---|
| Prompts | the 10 in `prompts.json` | same captions and lyrics |
| Length | 30 s | 30 s |
| Takes | first take only | 4 seeds × 3 configs + Run B1 (13 per prompt), then the picker |
| Lyrics | sent without `[Verse]`/`[Chorus]` labels (the box has no format guidance) | with labels |
| Model | Magic Hour web app | `acestep-v15-xl-sft` DiT, 50 steps, CFG 7, 5Hz LM planner (1.7B), caption rewrite off |
| Hardware | Magic Hour's | Modal L40S, about 6 to 7 s per clip |

Five prompts are instrumental (lo-fi, trailer, future bass, tech ad, jazz). Five have original lyrics (folk, synthpop, hip hop, Hindi ballad, rock).

How ACE-Step makes a clip: a text encoder (Qwen3-Embedding-0.6B) reads the caption and lyrics. A 5 Hz language model plans the song (BPM, key, structure, audio codes). A diffusion transformer, trained with flow matching, turns noise into a music latent over 50 steps. A VAE decodes that latent to 48 kHz stereo.

## What gets measured

| Check | Tool | Why |
|---|---|---|
| Enjoyment, usefulness, production quality, complexity | Meta Audiobox Aesthetics (CE, CU, PQ, PC; scale 1 to 10) | a learned proxy for how people rate audio |
| Prompt match | CLAP (`laion/clap-htsat-unfused`) cosine between clip and caption | does it sound like what was asked |
| Lyric intelligibility | faster-whisper `small`, in-order word match to the lyric sheet | can you hear the real words |
| Endings and gaps | RMS envelope | music that stops 3+ s early, or holes in the middle |
| Loudness, clipping, spectrum, stereo, tempo, key | pyloudnorm, librosa | basic engineering checks |

## Findings so far (automatic metrics)

1. **One ACE-Step take is roughly level with one Magic Hour take.** Average enjoyment is 7.46 vs 7.54, production quality 8.18 vs 8.19, usefulness 7.98 vs 7.94.
2. **Letting the planner rewrite the caption hurts.** In Run A it drifted off-brief (a jazz trio became a gentle romantic piano piece). Turning that off raised average enjoyment from 7.32 to 7.47.
3. **Shift (1 vs 3) and planner size (1.7B vs 4B) make no measurable difference.** Each came out better in exactly 20 of 40 matched pairs.
4. **Early endings are the main defect on both sides.** 48 of 130 ACE-Step takes go silent 3+ s before the end. Magic Hour does the same on 4 of 10.
5. **ACE-Step sings the given lyrics more clearly**, on all five vocal prompts:

   | Prompt | ACE-Step (mean of takes) | Magic Hour |
   |---|---|---|
   | 06 folk | 0.98 | 0.87 |
   | 07 synthpop | 0.97 | 0.92 |
   | 08 hip hop | 0.95 | 0.86 |
   | 09 Hindi ballad | 0.70 | 0.13 |
   | 10 rock | 0.95 | 0.74 |

   The value is the share of transcribed words that match the lyric sheet in order.
6. **Prompt match is about level:** CLAP 0.60 vs 0.58.
7. **Best-of-N picker:** 47 of 130 takes pass the filters. On the picker's score (enjoyment + 0.5 × production quality + 2 × CLAP), the best take is ahead on 7 of 10 prompts and behind on 01 and 09. Prompt 02 has no clean take yet.

## Fairness and limits

- ACE-Step gets best-of-13 with automatic filtering. Magic Hour gets one take. The claim being tested is *ACE-Step plus automatic QC and selection* against a single Magic Hour take, not one model against the other take for take.
- Audiobox, CLAP and Whisper are proxies. The blind A/B with listeners who don't work at Magic Hour decides.
- In the listening test, both sides will be loudness-matched to −14 LUFS and played in random, blind order.
- The same seed does not reproduce the same clip across runs, so the saved files are the record.
- 30-second clips only. The key detector is noisy, so key results are not used for any claim.

## Reproduce

```bash
pip install -r requirements-eval.txt
modal token new                                   # once

# generate (from this folder)
python -m modal run acestep_modal.py::main --run b2_shift1 --seeds 42,7,123,2026 --no-cot-caption
python -m modal run acestep_modal.py::repaint_main  # regenerate early endings listed in repaint_jobs.json

# measure and pick (CPU)
python scripts/measure_batch.py runs/b2_shift1 prompts.json results_b2_shift1.csv
python scripts/clap_score.py prompts.json results_clap.csv baseline_mh runs/run_b1 runs/b2_shift1 runs/b3_shift3 runs/b4_lm4b
python scripts/lyrics_check.py prompts.json results_lyrics.csv baseline_mh runs/run_b1 runs/b2_shift1 runs/b3_shift3 runs/b4_lm4b
python scripts/pick_best.py . 2 picks_top2.csv
```

Audio is not in git. Each run folder keeps its `log.json` (settings, seeds, timings, planner metadata). The final paired samples will be added as MP3s.

## Next

- [ ] Repaint the early endings of the strongest takes, then re-measure
- [ ] Final pick per prompt by ear from the top two
- [ ] Blind A/B with 5 to 8 listeners, results table here
- [ ] Paired MP3 samples (loudness-matched)
