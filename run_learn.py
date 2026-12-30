"""Ordinary learning after initial learning.

Loads state/foundation.json, then each conversation turn carves meaning
links and tendency into the same network, traces reply candidates from
the carved links, and saves the updated state. Learning and replying
are the same cycle: hear -> carve -> trace -> reply -> carve result.
Usage:
  python3 run_learn.py
  python3 run_learn.py --once "hello !"
"""
import argparse, json
from pathlib import Path
from tokenize_keep_symbols import tokenize_en
from tetrahedron import relative_carve
from tendency import Tendency, TendencyMemory, Turn

def load_state(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    links = {}
    for (a, b), v in data["foundation"]["links"]:
        links[tuple(sorted((a, b)))] = v
    return data, links

def save_state(path, data, links):
    data["foundation"]["links"] = [[list(k), v] for k, v in sorted(links.items(), key=lambda kv: -kv[1])]
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def cycle(text, center, links, memory):
    tokens = tokenize_en(text)
    pairs = list(zip(tokens, tokens[1:])) + [(center, t) for t in tokens if t != center]
    relative_carve(links, pairs)
    memory.interact(Turn("other", text, Tendency(standpoint="other")), tokens)
    candidates = []
    for t in tokens:
        for (a, b), v in links.items():
            if a == t and b != center:
                candidates.append((b, v))
            elif b == t and a != center:
                candidates.append((a, v))
    candidates.sort(key=lambda kv: -kv[1])
    seen, reply = set(), []
    for w, v in candidates:
        if w not in seen and w not in tokens:
            seen.add(w); reply.append(w)
        if len(reply) >= 8:
            break
    if reply:
        relative_carve(links, list(zip(reply, reply[1:])))
        memory.interact(Turn(center, " ".join(reply), Tendency(standpoint=center)), reply)
    return reply

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", default="state/foundation.json")
    p.add_argument("--once", default=None)
    args = p.parse_args()
    data, links = load_state(args.state)
    center = data["foundation"]["center"]
    memory = TendencyMemory()
    print(f"ordinary learning: center={center} links={len(links)}")
    if args.once:
        print("reply candidates:", cycle(args.once, center, links, memory))
        save_state(args.state, data, links)
        return 0
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text or text in ("quit", "exit"):
            break
        print(" ".join(cycle(text, center, links, memory)) or "(no trace yet)")
        save_state(args.state, data, links)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
