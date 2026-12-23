"""One-way copy of league results to Datadog as structured logs (2026-12-22, Cale: logs instead of custom metrics; a trial of two dashboard views).

  python python/dd_logs.py          # print what would be sent
  python python/dd_logs.py --send   # one JSON line each to the local Datadog Agent's TCP log port (127.0.0.1:10518, scripts/datadog_logs_setup.ps1)

  python python/dd_logs.py --send --service yomi-results-test --set D-r48.sealed=0.1 --set T-D.win_rate=10   # a test: changed values in the outgoing lines only

Every run sends the whole current state, so a rescored round is replaced by the next run: every line has "sent", the run's start in Unix seconds, and a dashboard shows the lines
with the highest one. --set (NET or ISLAND-OPPONENT.FIELD=VALUE) is refused for the real service. Lines, by "kind":
  score    island, round, sealed (the newest panel generation's sealed score), net
  pair     island, net, opponent, opponent_net, win_rate (percent, of the island's newest net against the opponent island's newest): one cell of the grid, both ways round
yomi.db stays the authority; nothing is read back."""
import argparse, json, os, socket, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SERVICE = "yomi-results"
PORT = int(os.environ.get("YOMI_DD_LOG_PORT", "10518"))


def score_rows(rows, letters, rnd):
    """rows: db.sealed_rows, oldest first; letters: {stage folder: island}; rnd: path -> round. One line per scored main of the newest generation, the newest score of a net."""
    top = max((int(r[5]) for r in rows), default=0); out = {}
    for _, _, _, path, s, g in rows:
        I = letters.get(os.path.dirname(os.path.dirname(path)))
        if int(g) == top and I and rnd(path) and path.endswith("-reader-main/best.pt"):
            out[path] = dict(kind="score", island=I, round=rnd(path), sealed=round(s, 4), net=f"{I}-r{rnd(path)}")
    return sorted(out.values(), key=lambda r: (r["island"], r["round"]))


def pair_rows(nets, res):
    """nets: [(name, island, path)], one per island; res: tournament.results. One line per ordered pair that was played."""
    return [dict(kind="pair", island=I, net=n, opponent=J, opponent_net=m, win_rate=round(100 * res[p, q], 1)) for n, I, p in nets for m, J, q in nets if (p, q) in res]


def changed(rows, sets):
    """The rows with each 'NET or ISLAND-OPPONENT.FIELD=VALUE' applied to copies; an entry that matches no row or field is an error."""
    rows = [dict(r) for r in rows]
    for x in sets:
        key, v = x.split("=", 1); who, field = key.split(".", 1); hit = [r for r in rows if field in r and who == (f"{r['island']}-{r['opponent']}" if r["kind"] == "pair" else r["net"])]
        if len(hit) != 1:
            raise SystemExit(f"--set {x}: {len(hit)} lines have it")
        hit[0][field] = float(v)
    return rows


def envelope(rows, sent, service=SERVICE):
    return [dict(r, sent=sent, message=f"yomi2 {r['kind']} {r['net']}" + (f" vs {r['opponent_net']}" if r["kind"] == "pair" else ""), service=service, ddsource="yomi2") for r in rows]


def collect():
    import registry, tournament as T
    from yomi.db import connect, sealed_rows
    db = connect(); roster = T.roster(db); new = set(T.latest(roster))
    return score_rows(sealed_rows(db), {v["dir"]: k for k, v in registry.ISLANDS.items()}, registry.round_of) + pair_rows([n for n in roster if n[0] in new], T.results(db))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--send", action="store_true")
    ap.add_argument("--service", default=SERVICE); ap.add_argument("--set", action="append", default=[], metavar="WHO.FIELD=VALUE"); a = ap.parse_args()
    if a.set and a.service == SERVICE:
        ap.error(f"--set changes values: use another --service than {SERVICE}")
    sent = int(time.time()); lines = envelope(changed(collect(), a.set), sent, a.service); data = "".join(json.dumps(r) + "\n" for r in lines)
    if not a.send:
        print(data, end="")
    else:
        with socket.create_connection(("127.0.0.1", PORT), timeout=10) as s:
            s.sendall(data.encode())
    print(f"sent={sent} {a.service}: {len(lines)} lines, {len(data) / 1024:.0f} KB" + (" sent to the Agent" if a.send else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
