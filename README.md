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
| Takes | first take only | up to about 90 per prompt across runs (879 in all), filtered automatically, final pick by ear |
| Lyrics | sent without `[Verse]`/`[Chorus]` labels (the box has no format guidance) | with labels |
| Model | Magic Hour web app | final runs: `acestep-v15-xl-turbo` DiT, 8 steps, shift 3, no CFG; earlier runs: `acestep-v15-xl-sft`, 50 steps, CFG 7. 5Hz LM planner (1.7B) in Think mode, caption rewrite off |
| Hardware | Magic Hour's | Modal L40S, about 6 to 7 s per clip |

Five prompts are instrumental (lo-fi, trailer, future bass, tech ad, jazz). Five have original lyrics (folk, synthpop, hip hop, Hindi ballad, rock).

How ACE-Step makes a clip: a text encoder (Qwen3-Embedding-0.6B) reads the caption and lyrics. A 5 Hz language model plans the song (BPM, key, structure, audio codes). A diffusion transformer, trained with flow matching, turns noise into a music latent (8 steps for the turbo model, 50 for SFT). A VAE decodes that latent to 48 kHz stereo.

## What gets measured

| Check | Tool | Why |
|---|---|---|
| Enjoyment, usefulness, production quality, complexity | Meta Audiobox Aesthetics (CE, CU, PQ, PC; scale 1 to 10) | a learned proxy for how people rate audio |
| Prompt match | CLAP (`laion/clap-htsat-unfused`) cosine between clip and caption | does it sound like what was asked |
| Lyric intelligibility | faster-whisper `small`, in-order word match to the lyric sheet | can you hear the real words |
| Endings and gaps | RMS envelope | music that stops 3+ s early, or holes in the middle |
| Coherence, musicality, memorability, structure | SongEval (ASLP lab, CC BY-NC-SA) | a second quality judge, trained on musicians' ratings of songs |
| Hiss and tonal balance | `scripts/noise_check2.py`, `scripts/balance_check.py` (our own rough proxies) | the author heard ours as slightly less clear |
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

9. **The turbo model beats the 50-step SFT model.** With the same prompts, matched by prompt and seed (different songs, since the planner is not seed-deterministic), XL turbo (8 steps, no CFG) scored higher on SongEval in 63 of 80 pairs, by 0.42 on average. On turbo, plain prompts beat ACE-formatted ones (section tags, BPM and key only as settings): +0.22 SongEval in 58 of 80 pairs, and fewer takes with silent gaps (9 vs 22). CFG 5 vs 7 on SFT made no measurable difference.
10. **More takes found a winner for every prompt.** With 879 takes in the pool (505 pass the filters), the best clean take beats Magic Hour's on SongEval for all 10 prompts, including 05 jazz (7.15 vs 6.99), which no clean take among the first 559 managed. This is best-of-many against one take (see Fairness).
11. **The author heard ours as slightly less clear, and it measures.** Compared prompt by prompt, our turbo takes put a median 3.9 dB more of the mix into the 2 to 6 kHz presence band than Magic Hour's take (10 to 14 dB more on 01 lo-fi and 04 tech ad), and carry more top-band energy in quiet moments. Too much presence reads as harsh or grainy.
12. **The decoder is not the main cause.** Magic Hour's own clips, passed once through ACE-Step's VAE (encode, then decode), come out with a slightly higher hiss floor (-17.4 to -15.8 dB on our measure), but the author could not hear a difference on 04 and 08. So the excess comes from generation, not decoding (`scripts/roundtrip_check.py`, `results_roundtrip.csv`).
13. **ACE-Step's own recommended sampler setting for Think mode helps.** All our runs use the planner's Think mode, but with the API's default DCW values (the sampler's wavelet correction: 0.05 low band, 0.02 high band). ACE-Step's docs give 0.02 / 0.06 for Think mode. With those values (run i1, 160 takes) the presence excess fell from +3.9 to +1.2 dB (-2.4 dB within prompt, Mann-Whitney p < 1e-20) and the top-band floor fell 3.4 dB, while SongEval dropped by 0.06 (p = 0.04): a clear gain in balance for a small cost in judged musicality (`scripts/summarize_dcw_decoder.py`, `results_dcw_decoder.txt`).
14. **A community decoder (ScragVAE, MIT) is a mixed result.** Decoding the same 40 latents both ways, SongEval prefers ScragVAE in 31 of 40 pairs (+0.09), but ScragVAE also adds about 1.1 dB of presence in all 40 pairs. A blind ear test is pending.

**Where this points:** with the turbo model, ACE-Step's Think-mode DCW values and enough takes, every prompt has an ACE-Step take that SongEval rates above Magic Hour's, with a tonal balance close to Magic Hour's. ACE-Step still follows the brief better (lyrics, style, no dead air). The blind human test decides.

## Fairness and limits

- ACE-Step gets best-of-N (up to about 90 takes per prompt across runs) with automatic filtering and a final pick by ear. Magic Hour gets one take. The claim being tested is *ACE-Step plus automatic QC and selection* against a single Magic Hour take, not one model against the other take for take.
- Most final ACE-Step clips are cut from 40 s generations with a 3 s fade. Magic Hour clips are its own 30 s output, unedited.
- One sampler setting differs from ACE-Step's API defaults: DCW 0.02 / 0.06, the values ACE-Step's docs recommend with Think mode. ACE-formatted prompts were tried and lost; the final clips use the same captions and lyrics Magic Hour got.
- Audiobox, CLAP, Whisper and our hiss and balance measures are proxies. The blind A/B with listeners who don't work at Magic Hour decides.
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
# final setup: XL turbo, 8 steps, Think-mode DCW values; also decode every take with ScragVAE
python -m modal run acestep_modal.py::main --run i1_dcw --dit acestep-v15-xl-turbo --steps 8 --shift 3 \
    --seeds "30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45" --no-cot-caption --duration 40 \
    --dcw-scaler 0.02 --dcw-high-scaler 0.06 --vae2 scragvae
python -m modal run acestep_modal.py::roundtrip_main --vae2 scragvae   # Magic Hour clips through ACE-Step's VAE

# measure and pick (CPU)
python scripts/measure_batch.py runs/c1_cut30 prompts.json results_c1_cut30.csv
python scripts/clap_score.py prompts.json results_clap_c1.csv runs/c1_cut30
python scripts/lyrics_check.py prompts.json results_lyrics_c1.csv runs/c1_cut30
python scripts/pick_best.py . 2 picks_top2.csv   # reads every results_*.csv
python scripts/balance_check.py results_balance.csv runs/f1_cut30 runs/g1_cut30 runs/i1_cut30 baseline_mh
python scripts/roundtrip_check.py baseline_mh runs/roundtrip_mh results_roundtrip.csv
python scripts/summarize_dcw_decoder.py          # DCW and decoder comparisons
```

SongEval runs from its own repo (it needs transformers 4.x): `python eval.py -i <folder of clips> -o <out> --use_cpu True`; scores are collected in `songeval_all_takes.csv` (SongEval = 2 x mean of coherence, musicality, memorability, clarity).

Audio is not in git. Each run folder keeps its `log.json` (settings, seeds, timings, planner metadata). The final paired samples will be added as MP3s.

## Next

- [x] Fix early endings (repaint tried; 40 s cut adopted)
- [x] Clarity gap: Think-mode DCW values adopted (decoder choice by ear pending)
- [ ] Final pick per prompt by ear
- [ ] Blind A/B with 5 to 8 listeners, results table here
- [ ] Paired MP3 samples (loudness-matched)
