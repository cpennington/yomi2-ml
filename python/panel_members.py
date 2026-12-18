"""The sealed panel members (2026-12-16, Cale: a panel of strong opponents, mains and exploiters plus Hard AI, replacing the saturated bots).

Sealed mains are a fixed set of strong nets that no pool contains (registry.pool_for filters them out, for every island), so a net's win rate against them is a yardstick that
stays comparable from round to round. They are kept in the database (table panel_sealed); the panel (python/panel.py) plays them besides Hard AI and the newest held-out
exploiter snapshots. As the islands' nets get stronger a sealed member saturates (they beat it nearly every game and it stops telling nets apart): `report` shows each member's
win rate against the islands' latest mains, and `refresh` retires the saturated ones (back into the pools) and seals a replacement. See docs/research-log.md 2026-12-16.

  python python/panel_members.py status
  python python/panel_members.py crossplay [name=path ...]       candidates (the default list) against the islands' latest mains: win rates, nothing is changed
  python python/panel_members.py seal name=path [--note text]    seal a net (it leaves every pool from the next round on)
  python python/panel_members.py retire name                     unseal a net (it may join the pools again)
  python python/panel_members.py report                          each sealed member's mean win rate for the islands' latest mains, saturated ones marked
  python python/panel_members.py refresh [--apply]               the retire-and-replace step; without --apply it only says what it would do
"""
import argparse, glob, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry


def repo_root():
    """The repo (YOMI_ROOT for a pinned code copy), as a path bash accepts, for the queue jobs written here."""
    r = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return '"' + os.path.abspath(r).replace("\\", "/") + '"'
from registry import ISLANDS

SATURATED = 0.80    # a member the islands' latest mains beat this often (mean over islands) no longer separates nets
TARGET_NET = 0.60   # a replacement is the candidate the islands' newest mains beat closest to this often (informative, not saturated)
MIN_AGE = 3         # a replacement is a main at least this many rounds behind its island's newest (the newest stay in training)
GAMES = 256         # per seat per pair
MIN_ISLANDS = 2     # automatic swap: at least this many islands' newest nets have been scored against the saturated member
COOLDOWN = 12       # automatic swap: at least this many panel rows since the last swap (about two rounds of every island)


def active_islands():
    try:
        return open(os.path.join(registry.F, "ISLANDS")).read().split()
    except OSError:
        return [k for k in ISLANDS]


def mains(island):
    """[(round, path)] of an island's finished reader mains, oldest first."""
    out = []
    for m in sorted(glob.glob(ISLANDS[island]["dir"] + "/r*-reader-main")):
        if os.path.exists(m + "/last.pt") and os.path.exists(m + "/best.pt"):
            out.append((int(os.path.basename(m)[1:3]), (m + "/best.pt").replace("\\", "/")))
    return out


def latest_mains():
    """{island: path} of the newest finished main of each training island (those with an unfinished first round have none)."""
    out = {}
    for I in active_islands():
        if I in ISLANDS and not ISLANDS[I].get("maxround") and mains(I):
            out[I] = mains(I)[-1][1]
    return out


def default_candidates():
    """Mains to consider sealing: from each island, the main MIN_AGE+ rounds behind its newest, at three depths, plus the isolated forks' newest (already out of every other pool)."""
    c = {}
    for I in active_islands():
        if I not in ISLANDS:
            continue
        ms = mains(I)
        if ISLANDS[I].get("maxround"):   # G, H: isolated forks, finished
            if ms:
                c[f"{I}-r{ms[-1][0]}"] = ms[-1][1]
        elif len(ms) > MIN_AGE:
            for back in (MIN_AGE + 1, MIN_AGE + 7):
                if len(ms) > back:
                    r, p = ms[-1 - back]
                    c[f"{I}-r{r}"] = p
    return c


def crossplay(cands, opps, games=GAMES):
    """{candidate: {opponent island: win rate}} over both seats."""
    import hub_eval
    ev = hub_eval.HubEval()
    out = {}
    try:
        for name, path in cands.items():
            ms = [((p, 0), seat, games, 16_000_000) for p in opps.values() for seat in (0, 1)]
            res = ev.play((path, 0), ms)
            out[name] = {I: float(np.mean([hub_eval.rate(res[2 * i + s], s) for s in (0, 1)])) for i, I in enumerate(opps)}
    finally:
        ev.close()
    return out


def show(m, opps):
    print("candidate".ljust(10) + " ".join(I.rjust(6) for I in opps) + "   mean")
    for n, row in m.items():
        print(n.ljust(10) + " ".join(f"{row[I]:6.2f}" for I in opps) + f"   {np.mean(list(row.values())):.2f}")


def sealed():
    from yomi.db import sealed_members
    return sealed_members()


def member_rates():
    """{member: {island: win rate of that island's newest scored net against it}} from the panel rows (they store sealed_by): no new games."""
    from yomi.db import connect
    db = connect(); last = {}
    for tag, raw in db.execute("SELECT tag, raw FROM panel WHERE raw LIKE '%sealed_by%' ORDER BY line"):
        try:
            last[tag[:1]] = json.loads(raw).get("sealed_by") or {}
        except ValueError:
            pass
    out = {}
    for isl, by in last.items():
        for name, wr in by.items():
            out.setdefault(name, {})[isl] = wr
    return out


RESCORE = """# (generation @GEN@) Rescore the last six finished rounds of every training island under the current panel generation (the sealed set changed): new rows beside the old ones.
cd @ROOT@
export YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 PYTHONPATH=python
.venv/Scripts/python.exe - <<'PY'
import glob, os, subprocess, sys
sys.path.insert(0, "python")
from registry import ISLANDS
for I in "EFIJKM":
    ms = [m for m in sorted(glob.glob(ISLANDS[I]["dir"] + "/r*-reader-main")) if os.path.exists(m + "/last.pt") and os.path.exists(m + "/best.pt")][-6:]
    for m in ms:
        n = int(os.path.basename(m)[1:3])
        subprocess.run([sys.executable, "-u", "python/panel.py", "--tag", f"{I}-r{n:02d}", f"{I}-r{n}r={m}/best.pt"], check=False)
PY
echo "panel rescore done"
"""


def annotate(gen, old, new, rates, new_rate, auto):
    """The research-log entry for a swap (CLAUDE.md: a change to what the pools hold is logged) and the queue job that rescores recent rounds under the new generation."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    day = time.strftime("%Y-%m-%d")
    with open(os.path.join(root, "docs", "research-log.md"), "a", encoding="utf-8") as f:
        f.write(f"\n## {day}: panel generation {gen}: sealed member {old} replaced by {new} ({'automatic' if auto else 'by hand'})\n\n"
                f"Sealed panel member {old} was saturated: the islands' newest nets beat it {np.mean(list(rates.values())):.2f} on average ({', '.join(f'{k} {v:.2f}' for k, v in sorted(rates.items()))}). "
                f"It is retired (it may join the pools again) and {new} is sealed in its place (the islands' newest mains beat it {new_rate:.2f}); it leaves every pool from the next round. "
                f"The panel rows from now on are generation {gen}; the dashboard compares islands by generation (Island tab, \"Panel generations\"). A queue job rescores each island's last six rounds under generation {gen}. "
                f"Rule (python/panel_members.py refresh --auto, run by the supervisor after a panel run): swap when a member's mean saturation is at least {SATURATED}, at least {MIN_ISLANDS} islands report on it, and at least {COOLDOWN} panel rows have been added since the last swap; one member per swap.\n")
    job = os.path.join(root, "data", "full", "queue", f"{4000 + gen}-panel-rescore-g{gen}.sh")
    open(job, "w", encoding="utf-8", newline="\n").write(RESCORE.replace("@GEN@", str(gen)).replace("@ROOT@", repo_root()))


def run(refresh=False, apply=False, auto=False):
    """report: each sealed member's mean win rate for the islands' newest nets; refresh: retire the saturated ones and seal replacements."""
    from yomi import db as D
    rates = member_rates(); sat = []
    for m in sealed():
        r = rates.get(m["name"], {})
        mean = float(np.mean(list(r.values()))) if r else None
        flag = mean is not None and mean >= SATURATED
        print(f"{m['name']:10s} islands' newest nets beat it {'-' if mean is None else f'{mean:.2f}'} ({' '.join(f'{k} {v:.2f}' for k, v in sorted(r.items()))})" + ("  SATURATED" if flag else ""))
        if flag:
            sat.append(m["name"])
    if not refresh:
        return
    if not sat:
        print("nothing is saturated: no change"); return
    if auto:   # the automatic rule: at least MIN_ISLANDS islands report on the member, and at least COOLDOWN new panel rows since the last swap (no thrash)
        from yomi.db import connect
        db = connect()
        line = (db.execute("SELECT line FROM panel_gen ORDER BY gen DESC LIMIT 1").fetchone() or [0])[0]
        fresh = db.execute("SELECT COUNT(*) FROM panel WHERE line > ?", (line,)).fetchone()[0]
        sat = [n for n in sat if len(rates.get(n, {})) >= MIN_ISLANDS]
        if not sat or fresh < COOLDOWN:
            print(f"automatic swap held: saturated with enough islands {sat}, {fresh} panel rows since the last swap (needs {COOLDOWN})"); return
        sat = sat[:1]   # one member per swap, so a generation differs from the last in one member
    taken = {m["path"] for m in sealed()}
    cands = {n: p for n, p in default_candidates().items() if p not in taken}
    opps = latest_mains()
    scores = crossplay(cands, opps)
    best = sorted(scores, key=lambda n: abs((1 - np.mean(list(scores[n].values()))) - TARGET_NET))
    show(scores, opps)
    for name, new in zip(sat, best):
        print(f"{'retire' if apply else 'would retire'} {name}; {'seal' if apply else 'would seal'} {new} (the islands' newest mains beat it {1 - np.mean(list(scores[new].values())):.2f})")
        if apply:
            D.retire_member(name); D.seal_member(new, cands[new], f"replaces {name} (saturated {time.strftime('%Y-%m-%d')})")
            g = D.new_gen(f"{name} retired (the islands' newest nets beat it {np.mean(list(rates[name].values())):.2f}), {new} sealed")
            annotate(g, name, new, rates[name], 1 - float(np.mean(list(scores[new].values()))), auto)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "crossplay", "seal", "retire", "report", "refresh"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--note", default="")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--auto", action="store_true", help="refresh as the supervisor runs it: applies the swap when the rule's conditions hold, quietly does nothing otherwise")
    a = ap.parse_args()
    from yomi import db as D
    if a.cmd == "status":
        for m in sealed():
            print(f"{m['name']:10s} {m['path']}  since {time.strftime('%Y-%m-%d', time.localtime(m['since']))}  {m['note']}")
        print(f"{len(sealed())} sealed")
    elif a.cmd == "crossplay":
        cands = dict(x.split("=", 1) for x in a.args) or default_candidates()
        opps = latest_mains()
        show(crossplay(cands, opps), opps)
        print("(win rates of the candidate against each island's newest main; the islands' mains beat it 1 minus that)")
    elif a.cmd == "seal":
        for x in a.args:
            n, p = x.split("=", 1)
            D.seal_member(n, p.replace("\\", "/"), a.note)
            print("sealed", n)
    elif a.cmd == "retire":
        for n in a.args:
            D.retire_member(n)
            print("retired", n)
    elif a.cmd in ("report", "refresh"):
        run(a.cmd == "refresh", a.apply or a.auto, a.auto)


if __name__ == "__main__":
    main()
