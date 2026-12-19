"""Decode listeners' result codes and tally the blind test.

Usage: python3 -I tally_votes.py key.json codes.txt
  codes.txt: one MUSICTEST-... code per line (paste them as they arrive)
Prints per-prompt votes (Magic Hour / ACE-Step / no preference) for overall preference and,
for vocal prompts, lyric clarity; flags duplicate names.
"""
import base64, collections, json, sys

key = json.load(open(sys.argv[1]))
side = {k.replace(".mp3", ""): v["side"] for k, v in key.items()}
codes = [l.strip() for l in open(sys.argv[2]) if l.strip().startswith("MUSICTEST-")]
pref, lyr, names, comments = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), [], []
for c in codes:
    b = c[len("MUSICTEST-"):]
    d = json.loads(base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)).decode("utf-8"))
    names.append(d.get("n", ""))
    if d.get("c"): comments.append((d.get("n", ""), d["c"]))
    for pid, p, l in d["a"]:
        if p: pref[pid][side.get(p, "same")] += 1
        if l: lyr[pid][side.get(l, "same")] += 1
dups = [n for n, k in collections.Counter(names).items() if k > 1 and n]
print(f"{len(codes)} listeners", "| duplicate names: " + ", ".join(dups) if dups else "")
wins = collections.Counter()
for pid in sorted(pref):
    c = pref[pid]; w = "ACE-Step" if c["ace"] > c["mh"] else "Magic Hour" if c["mh"] > c["ace"] else "tie"
    wins[w] += 1
    line = f"{pid}  overall: ACE {c['ace']}  MH {c['mh']}  same {c['same']}  -> {w}"
    if pid in lyr:
        l = lyr[pid]; line += f"   | lyrics: ACE {l['ace']}  MH {l['mh']}  same {l['same']}"
    print(line)
print("prompts won:", dict(wins))
for n, c in comments: print(f"- {n}: {c}")
