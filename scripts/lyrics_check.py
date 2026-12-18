"""Lyric intelligibility check for vocal prompts (06-10) using faster-whisper.

For each clip: transcribe, then align transcript words to the requested lyric words
(longest common subsequence, in order). Reports:
  heard       = matched words / transcript words  (how much of what is sung is the real lyric, not mumbling)
  coverage    = matched words / lyric words sung in the first 30 s (approx: first N lyric words)
  matched     = raw count of lyric words recognised in order

Usage: python3 -I lyrics_check.py prompts.json out.csv DIR [DIR ...]
"""
import csv, json, os, re, sys, unicodedata

import librosa
from faster_whisper import WhisperModel

VOCAL_IDS = {"06", "07", "08", "09", "10"}


def words(text, lang):
    text = re.sub(r"\[[^\]]*\]", " ", text)  # drop [Verse] / [Chorus]
    text = unicodedata.normalize("NFC", text.lower())
    text = text.replace("’", "'")
    if lang == "hi":
        text = text.replace("़", "")  # nukta: ख़ vs ख
        toks = re.findall(r"[\u0900-\u097F]+", text)
    else:
        toks = re.findall(r"[a-z']+", text)
        toks = [t.strip("'") for t in toks if t.strip("'")]
    return toks


def lcs(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[n][m]


def main():
    prompts = {p["id"]: p for p in json.load(open(sys.argv[1], encoding="utf-8"))}
    out_csv, dirs = sys.argv[2], sys.argv[3:]
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 2)
    rows = []
    for d in dirs:
        for fn in sorted(f for f in os.listdir(d) if f.endswith(".wav")):
            m = re.search(r"_(\d\d)_", fn)
            if not m or m.group(1) not in VOCAL_IDS:
                continue
            pid = m.group(1)
            lang = "hi" if pid == "09" else "en"
            lyr = words(prompts[pid]["lyrics"], lang)
            audio16, _ = librosa.load(os.path.join(d, fn), sr=16000, mono=True)  # PyAV path decode is broken here
            segs, _ = model.transcribe(audio16, language=lang, beam_size=5,
                                       vad_filter=False, condition_on_previous_text=False)
            text = " ".join(s.text for s in segs)
            hyp = words(text, lang)
            k = lcs(hyp, lyr)
            # a 30 s clip only reaches part of the lyric sheet; judge coverage against
            # the stretch of lyrics a clip that length could plausibly sing
            span = max(1, min(len(lyr), int(len(hyp) * 1.25) if hyp else 1))
            rows.append({
                "run": os.path.basename(os.path.normpath(d)), "file": fn, "id": pid,
                "hyp_words": len(hyp), "matched": k,
                "heard": round(k / len(hyp), 3) if hyp else 0.0,
                "coverage_first": round(lcs(hyp, lyr[:span]) / span, 3) if hyp else 0.0,
                "transcript": text.strip()[:300],
            })
            print({k2: v for k2, v in rows[-1].items() if k2 != "transcript"}, flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
