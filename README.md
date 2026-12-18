# ACE-Step 1.5 music eval

**Status: work in progress.** The blind human listening test and the final audio samples are still to come. Every number below comes from automatic metrics; none of it is a human verdict yet.

## Question

Can the open-source diffusion music model **ACE-Step 1.5** make 30-second clips that listeners prefer over **Magic Hour's AI Music Generator** on the same prompts?

The target: listeners prefer ACE-Step on at least 6 of 10 prompts by majority vote, with ties reported. If it falls short, the write-up reports where each side wins.

## Setup

| | Magic Hour | ACE-Step 1.5 |
|---|---|---|
| Prompts | the 10 in `prompts.json` | same captions and lyrics |
| Length | 30 s, as generated | 30 s; final runs generated at 40 s and cut to 30 s with a 3 s fade |
| Takes | first take only | 17 to 25 per prompt across runs (30 s native, 40 s cut, repaints), then the picker |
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
| Coherence, musicality, memorability, structure | SongEval (ASLP lab, CC BY-NC-SA), finalists only | a second quality judge, trained on musicians' ratings of songs |
| Loudness, clipping, spectrum, stereo, tempo, key | pyloudnorm, librosa | basic engineering checks |

## Findings so far

Automatic metrics from four judges (Audiobox Aesthetics, SongEval, CLAP, Whisper/IndicWhisper), plus one listening check by the author (a Hindi speaker) on prompt 09.

1. **Early endings were the main defect, and they come from the plan, not the diffusion.** ACE-Step plans a whole song into the length it is given, so at 30 s, 48 of 130 takes went silent 3+ s early (Magic Hour: 4 of 10).
   - **Repaint did not fix it.** Regenerating the last ~6 s with latent inpainting kept the rest intact (0.97 to 0.997 correlation), but only 7 of 45 repaints then played to the end. The model wrote a new outro, because the region was still the end of a 30 s piece.
   - **Generating 40 s and cutting to 30 s did fix it.** 39 of 40 raw takes are still playing at the 30 s mark.
2. **With the 40 s cut, one ACE-Step take is about level with one Magic Hour take, slightly ahead on average:**

   | Measure | ACE-Step (mean of 40 takes) | Magic Hour (10 takes) |
   |---|---|---|
   | Enjoyment (CE) | 7.60 | 7.54 |
   | Production quality (PQ) | 8.26 | 8.19 |
   | Usefulness (CU) | 8.05 | 7.94 |
   | Prompt match (CLAP) | 0.61 | 0.58 |

   At 30 s native the same comparison was 7.46 vs 7.54 enjoyment.
3. **Letting the planner rewrite the caption hurts.** In Run A it drifted off-brief (a jazz trio became a gentle romantic piano piece). Turning that off raised average enjoyment from 7.32 to 7.47.
4. **Shift (1 vs 3) and planner size (1.7B vs 4B) make no measurable difference.** Each came out better in exactly 20 of 40 matched pairs.
5. **Lyrics: about level in English, ACE-Step clearly ahead in Hindi.** Second check on the finalists with Whisper large-v3 (and the Hindi-tuned IndicWhisper for 09), counting lyric lines sung correctly in the 30 s:

   | Prompt | Magic Hour | ACE-Step (our two finalists) |
   |---|---|---|
   | 06 folk | 3 | 4, 4 |
   | 07 synthpop | 8 | 7, 7 |
   | 08 hip hop | 7 | 8, 8 |
   | 09 Hindi ballad | 1 | 3, 3 (up to 5 across all takes) |
   | 10 rock | 6 | 4, 7 |

   A Hindi speaker confirmed the 09 counts by ear: Magic Hour sings the first line and repeats it. The earlier check with the small Whisper model exaggerated our English lead, so it is not used.
6. **Hindi (09) is split.** By ear, Magic Hour's take sounds better than the ACE-Step takes checked so far, but it ignores most of the lyrics. One likely cause on our side: the planner guessed the vocal language as "unknown" on every Hindi take, and by default its guess replaces the prompt's language. `--no-cot-language` fixes that (run c2); those takes are still to be judged by ear for sound.
7. **A second quality judge disagrees with the first.** SongEval (ASLP lab; trained on ratings from 16 professional musicians, scoring coherence, musicality, memorability and structure clarity) prefers Magic Hour's take on 8 of 10 prompts, including all 5 vocal ones (mean 7.06 vs 6.60 out of 10 for our finalists). Ours win only 02 trailer and 03 future bass. Audiobox, the first judge, favoured ours on sound. SongEval was trained on full-length English and Chinese songs, so 30 s clips, instrumentals and Hindi are outside its training data; it is still the judge closest to how musicians rate songs, and it agrees with the author's ear on 09.
8. **Final automatic score** (`final_scores.csv`, `scripts/final_score.py`): an equal-weight average of sound (Audiobox), song quality (SongEval), prompt match (CLAP, relative to the best finalist), lyric lines sung (vocal prompts) and clean audio (no early ending or silent gaps). Our best finalist still scores higher on all 10 prompts, but only because it follows the brief better: prompt match, lyrics, and music that runs the full 30 s. On the music itself the two quality judges split. The weights are our own choice, so this is a screening result; the blind human test decides.

**Where this points:** ACE-Step with automatic checks is better at doing what was asked (the right words, the right style, no dead air). Magic Hour's takes are rated more musical by the musician-trained judge. The blind test should show which of those listeners care about more.

## Fairness and limits

- ACE-Step gets best-of-N with automatic filtering and a final pick by ear. Magic Hour gets one take. The claim being tested is *ACE-Step plus automatic QC and selection* against a single Magic Hour take, not one model against the other take for take.
- Most final ACE-Step clips are cut from 40 s generations with a 3 s fade. Magic Hour clips are its own 30 s output, unedited.
- Audiobox, CLAP and Whisper are proxies. The blind A/B with listeners who don't work at Magic Hour decides.
- In the listening test, both sides will be loudness-matched to −14 LUFS and played in random, blind order.
- The same seed does not reproduce the same clip across runs, so the saved files are the record.
- 30-second clips only. The key detector is noisy, so key results are not used for any claim.

## Reproduce

```bash
pip install -r requirements-eval.txt
modal token new                                   # once

# generate (from this folder): 40 s takes, then cut to 30 s with a 3 s fade
python -m modal run acestep_modal.py::main --run c1_long40 --seeds 42,7,123,2026 --no-cot-caption --duration 40
python scripts/crop_fade.py runs/c1_long40 runs/c1_cut30
# other entry points used along the way
python -m modal run acestep_modal.py::main --run b2_shift1 --seeds 42,7,123,2026 --no-cot-caption   # 30 s native
python -m modal run acestep_modal.py::repaint_main                                               # repaint endings

# measure and pick (CPU)
python scripts/measure_batch.py runs/c1_cut30 prompts.json results_c1_cut30.csv
python scripts/clap_score.py prompts.json results_clap_c1.csv runs/c1_cut30
python scripts/lyrics_check.py prompts.json results_lyrics_c1.csv runs/c1_cut30
python scripts/pick_best.py . 2 picks_top2.csv   # reads every results_*.csv
```

Audio is not in git. Each run folder keeps its `log.json` (settings, seeds, timings, planner metadata). The final paired samples will be added as MP3s.

## Next

- [x] Fix early endings (repaint tried; 40 s cut adopted)
- [ ] Final pick per prompt by ear from the top two
- [ ] Blind A/B with 5 to 8 listeners, results table here
- [ ] Paired MP3 samples (loudness-matched)
