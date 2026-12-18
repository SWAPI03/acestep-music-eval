"""Second lyric check with stronger speech models, scored by lyric LINES covered.

Models (faster-whisper / CTranslate2):
  large-v3                              OpenAI Whisper large-v3, all vocal prompts
  cutvideogaps/indicwhisper-hindi-ct2   AI4Bharat IndicWhisper (Hindi-tuned), prompt 09 only

A lyric line counts as covered when at least 60% of its words appear, in order,
in the transcript. A clip that repeats one line over and over covers 1 line.

Usage: python3 -I lyrics_check2.py prompts.json out.csv DIR MODEL [IDS]
       MODEL: large-v3 or indicwhisper-hi (one at a time: both together run out of memory)
       IDS: optional comma list, e.g. 09,10
       (clip names must start with NN_, e.g. 09_MH.wav, 09_ace1_c1_cut30_s7.wav)
"""
import csv, json, os, re, sys, unicodedata

import librosa
from faster_whisper import WhisperModel

VOCAL = {"06", "07", "08", "09", "10"}


def norm_words(text, lang):
    text = unicodedata.normalize("NFC", text.lower()).replace("’", "'")
    if lang == "hi":
        text = text.replace("\u093c", "")  # nukta
        return re.findall(r"[\u0900-\u097F]+", text)
    return [t.strip("'") for t in re.findall(r"[a-z']+", text) if t.strip("'")]


def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]


def lyric_lines(lyrics, lang):
    out = []
    for ln in lyrics.splitlines():
        if ln.strip().startswith("[") or not ln.strip():
            continue
        w = norm_words(ln, lang)
        if w:
            out.append(w)
    return out


def main():
    prompts = {p["id"]: p for p in json.load(open(sys.argv[1], encoding="utf-8"))}
    out_csv, d, mname = sys.argv[2], sys.argv[3], sys.argv[4]
    ids = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else VOCAL
    if mname == "indicwhisper-hi":
        ids = ids & {"09"}
    files = sorted(f for f in os.listdir(d) if f.endswith(".wav") and f[:2] in VOCAL & ids)
    path = {"large-v3": "large-v3", "indicwhisper-hi": "cutvideogaps/indicwhisper-hindi-ct2"}[mname]
    models = {mname: WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 2)}
    rows = []
    for fn in files:
        pid = fn[:2]
        lang = prompts[pid].get("language", "en")
        lines = lyric_lines(prompts[pid]["lyrics"], lang)
        audio, _ = librosa.load(os.path.join(d, fn), sr=16000, mono=True)
        for mname, model in models.items():
            segs, _ = model.transcribe(audio, language=lang, beam_size=5, vad_filter=False,
                                       condition_on_previous_text=False)
            text = " ".join(s.text for s in segs).strip()
            hyp = norm_words(text, lang)
            covered = sum(1 for ln in lines if lcs_len(ln, hyp) >= 0.6 * len(ln))
            allw = [w for ln in lines for w in ln]
            k = lcs_len(hyp, allw)
            rows.append({"file": fn, "id": pid, "model": mname, "lines_total": len(lines),
                         "lines_covered": covered, "hyp_words": len(hyp),
                         "heard": round(k / len(hyp), 3) if hyp else 0.0, "transcript": text[:400]})
            print({k2: v for k2, v in rows[-1].items() if k2 != "transcript"}, flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
