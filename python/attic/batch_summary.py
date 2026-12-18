"""Summarize batch runs: wins per seat, errors, unfinished games, game length.

usage: python batch_summary.py <run-dir> [<run-dir> ...]
"""
import gzip, json, sys, glob, os, collections

def summarize(d):
    n = 0; wins = [0, 0]; draws = 0; errs = collections.Counter(); unfinished = 0
    turns = 0; decisions = 0; by_char = collections.Counter(); by_char_n = collections.Counter()
    for f in glob.glob(os.path.join(d, "part-*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip(): continue
                g = json.loads(line); n += 1
                turns += g["turns"]; decisions += len(g["decisions"])
                if "error" in g: errs[g["error"][:120]] += 1
                w = g["winner"]
                if w in (0, 1):
                    wins[w] += 1
                    for p in (0, 1):
                        c = g["players"][p]["character"]; by_char_n[c] += 1
                        if p == w: by_char[c] += 1
                elif w == 2: draws += 1          # double KO, or time-out (second reshuffle) on equal life
                elif "error" not in g: unfinished += 1
    print(f"{d}: {n} games, P0 {wins[0]} / P1 {wins[1]} ({wins[0]/max(1,wins[0]+wins[1]):.3f}), "
          f"draws {draws}, unfinished {unfinished}, errors {sum(errs.values())}, avg turns {turns/max(1,n):.1f}, avg decisions {decisions/max(1,n):.1f}")
    for e, k in errs.most_common(5): print(f"   {k} x {e}")
    return wins, n

if __name__ == "__main__":
    for d in sys.argv[1:]: summarize(d)
