#!/usr/bin/env python3
"""Pick Wikipedia sentences that add the most word pairs missing from the v0.2.3 training text, split between the two voices."""
import heapq, json, re, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v02_prepare_voice import collect_wiki_sentences
W = lambda t: re.findall(r"[^\W\d_]+", t.lower())
D = ROOT / "data/voxcpm_text"
excl = [D / "male1.jsonl", D / "female2.jsonl", D / "sutu_wiki_raw.jsonl"]
have = Counter(); trained = set()
for p in excl:
    for l in p.read_text(encoding="utf-8").splitlines():
        t = json.loads(l)["text"]; trained.add(t.lower()); ws = W(t); have.update(zip(ws, ws[1:]))
shards = [int(x) for x in sys.argv[1].split(",")]; per_voice = int(sys.argv[2])
pool = []
for s in shards:
    pool += [x for x in collect_wiki_sentences(120000, shard_idx=s, exclude_manifests=excl) if x.lower() not in trained]
pool = list(dict.fromkeys(pool)); print("candidates", len(pool), flush=True)
BOOST = ["huynh đệ", "hán tử", "tiêu đầu", "trường kỷ", "đại bàng", "sư tử"]
sents = [(s, W(s)) for s in pool]
def gain(ws, covered):
    new = {b for b in zip(ws, ws[1:]) if have[b] == 0 and b not in covered}
    return len(new), new
heap = []
for i, (s, ws) in enumerate(sents):
    g, _ = gain(ws, set()); b = 4 if any(x in s.lower() for x in BOOST) else 0
    heapq.heappush(heap, (-(g + b) / len(ws) ** 0.5, i))
covered, chosen = set(), []
while heap and len(chosen) < 2 * per_voice:
    _, i = heapq.heappop(heap); s, ws = sents[i]
    g, new = gain(ws, covered); b = 4 if any(x in s.lower() for x in BOOST) else 0
    score = -(g + b) / len(ws) ** 0.5
    if heap and score > heap[0][0]: heapq.heappush(heap, (score, i)); continue
    if g + b == 0: break
    chosen.append(s); covered |= new
print("chosen", len(chosen), "new word pairs covered", len(covered), "avg words", sum(len(W(c)) for c in chosen) / len(chosen))
for v, k in (("male1", 0), ("female2", 1)):
    with (D / f"cov_{v}.jsonl").open("w", encoding="utf-8") as f:
        for j, s in enumerate(chosen[k::2]): f.write(json.dumps({"id": f"cov_{v}_{j:06d}", "text": s}, ensure_ascii=False) + "\n")
