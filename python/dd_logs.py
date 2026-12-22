"""One-way copy of league results to Datadog as structured logs (2026-12-22, Cale: logs instead of custom metrics; a trial of two dashboard views).

  python python/dd_logs.py          # print what would be sent
  python python/dd_logs.py --send   # one JSON line each to the local Datadog Agent's TCP log port (127.0.0.1:10518, scripts/datadog_logs_setup.ps1)

Every run sends the whole current state, so a rescored round is replaced by the next run; a dashboard looks at the time since the last run. Lines, by "kind":
  score    island, round, sealed (the newest panel generation's sealed score), net
  matchup  island, net, vs_D, vs_E, ... (the win rate of the island's newest net against each other island's newest, in percent): one row of the grid
yomi.db stays the authority; nothing is read back."""
import argparse, json, os, socket, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get("YOMI_DD_LOG_PORT", "10518"))


def score_rows(rows, letters, rnd):
    """rows: db.sealed_rows, oldest first; letters: {stage folder: island}; rnd: path -> round. One line per scored main of the newest generation, the newest score of a net."""
    top = max((int(r[5]) for r in rows), default=0); out = {}
    for _, _, _, path, s, g in rows:
        I = letters.get(os.path.dirname(os.path.dirname(path)))
        if int(g) == top and I and rnd(path) and path.endswith("-reader-main/best.pt"):
            out[path] = dict(kind="score", island=I, round=rnd(path), sealed=round(s, 4), net=f"{I}-r{rnd(path)}")
    return sorted(out.values(), key=lambda r: (r["island"], r["round"]))


def matchup_rows(nets, res):
    """nets: [(name, island, path)], one per island; res: tournament.results."""
    return [dict(kind="matchup", island=I, net=name, **{f"vs_{J}": round(100 * res[p, q], 1) for _, J, q in nets if (p, q) in res}) for name, I, p in nets]


def collect():
    import registry, tournament as T
    from yomi.db import connect, sealed_rows
    db = connect(); roster = T.roster(db); new = set(T.latest(roster))
    lines = score_rows(sealed_rows(db), {v["dir"]: k for k, v in registry.ISLANDS.items()}, registry.round_of) + matchup_rows([n for n in roster if n[0] in new], T.results(db))
    return [dict(r, message=f"yomi2 {r['kind']} {r['net']}", service="yomi-results", ddsource="yomi2") for r in lines]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--send", action="store_true"); a = ap.parse_args()
    lines = collect(); data = "".join(json.dumps(r) + "\n" for r in lines)
    if not a.send:
        print(data, end="")
    else:
        with socket.create_connection(("127.0.0.1", PORT), timeout=10) as s:
            s.sendall(data.encode())
    print(f"{len(lines)} lines, {len(data) / 1024:.0f} KB" + (" sent to the Agent" if a.send else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
