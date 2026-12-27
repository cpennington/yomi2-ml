"""Reading the files that runs leave under data/: logs, curves, batch shards and queue jobs.

The dashboard itself shows what is in the database. These parsers are for `python -m yomi sync`, which stores such files in it (python/yomi/legacy.py), and for the
importer of the test queue (python/yomi/db_import.py).

  *.log                  stdout of mini_selfplay.py ("iter N  Ts  exploitability last X, average Y"),
                         Yomi.Mini solve ("iter N  Ts  value(P0) V  exploitability E") and
                         Yomi.Mini search ("== <policy> depth N", "blueprint: ...", "per-turn subgame solve (...): ...")
  <run>/metrics.jsonl    python/runlog.py format: {"step": N, "t": ..., <metric>: number, ...} per line
  <run>/curve.json       mini_selfplay.py's end-of-run curve
  <variant>/summary.json Yomi.Mini solve result: the exact CFR+ reference for that variant
  <run>/part-*.jsonl.gz  Yomi.Headless batch games: matchup mix, wins by character, agents, game length
  *.res                  the results of imitation-data games
"""
import array, codecs, gzip, json, os, re, sys, zlib

from runlog import tally_gems   # shared with the trainers' logged games

SKIP_DIRS = {"dataset", "replays", "__pycache__", ".git"}

RE_SELFPLAY = re.compile(r"^iter\s+(\d+)\s+([\d.]+)s\s+exploitability last ([\d.eE+-]+)(?:, average ([\d.eE+-]+))?")
RE_CFR = re.compile(r"^iter\s+(\d+)\s+([\d.]+)s\s+value\(P0\)\s+([\d.eE+-]+)\s+exploitability\s+([\d.eE+-]+)")
RE_KL = re.compile(r"P0 mean payoff ([+\-\d.eE]+), last kl ([\d.eE+-]+)")
RE_POLICY = re.compile(r"^== (\S+) depth (\d+)\s*(.*)$")
RE_BLUEPRINT = re.compile(r"^blueprint: exploitability ([\d.eE+-]+), value\(P0\) ([\d.eE+-]+)")
RE_SUBGAME = re.compile(r"^per-turn subgame solve \(([^)]*)\): exploitability ([\d.eE+-]+).*?value\(P0\) ([\d.eE+-]+)"
                        r"(?: br0 ([\d.eE+-]+) br1 ([\d.eE+-]+))?(?:.*\[([\d.]+)s\])?")
RE_ETA = re.compile(r"^eta\s+([\d.eE+-]+): exploitability ([\d.eE+-]+)")
RE_VARIANT = re.compile(r"(?:^|[\\/_-])(v\d+)(?=$|[\\/_.-])")
RE_ARM = re.compile(r"arm\.sh\s+([\w.-]+)\s+(\d+)")


def read_text(path):
    """Windows PowerShell 5.1's Tee-Object and > write UTF-16; everything else here writes UTF-8."""
    with open(path, "rb") as f:
        b = f.read()
    if b[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return b.decode("utf-16", errors="replace")
    return b.decode("utf-8-sig", errors="replace")


def variant_of(rel):
    """Mini-game variant of a file: its first directory named like v1 or v1-grave-h4, else a vN in the file name."""
    *folders, name = rel.replace("\\", "/").split("/")
    for folder in folders:
        if folder == "full" or re.match(r"v\d+", folder):
            return folder
    m = RE_VARIANT.search(name)
    return m.group(1) if m else "other"


# ---- logs and curves ----

def _float(s):
    return None if s is None else float(s)


def parse_log(path):
    """A mini-game log: the points of its curve, the exploitability of each solved policy, and each policy's own (its blueprint's)."""
    points, results, blueprint, game, policy = [], [], {}, None, None
    for i, line in enumerate(read_text(path).splitlines()):
        line = line.rstrip()
        if i == 0 and line.startswith("life "):
            game = line
        if m := RE_SELFPLAY.match(line):
            points.append({"step": int(m[1]), "seconds": float(m[2]), "exploitability": float(m[3])})
            if m[4]:
                points[-1]["avg_exploitability"] = float(m[4])
        elif m := RE_CFR.match(line):
            points.append({"step": int(m[1]), "seconds": float(m[2]), "value_p0": float(m[3]), "exploitability": float(m[4])})
        elif (m := RE_KL.search(line)) and points:
            points[-1].update(p0_payoff=float(m[1]), kl=float(m[2]))
        elif m := RE_POLICY.match(line):
            policy = {"policy": m[1].replace("\\", "/"), "depth": int(m[2])}
        elif (m := RE_BLUEPRINT.match(line)) and policy:
            blueprint[policy["policy"]] = float(m[1])
        elif (m := RE_SUBGAME.match(line)) and policy:
            how = [d.strip() for d in m[1].split(",")]
            results.append({**policy, "method": ", ".join(d for d in how if not d.startswith("depth") and "iterations" not in d),
                            "iterations": next((int(d.split()[0]) for d in how if "iterations" in d), None),
                            "exploitability": float(m[2]), "value_p0": float(m[3]),
                            "br0": _float(m[4]), "br1": _float(m[5]), "seconds": _float(m[6]), "pre_fix": m[4] is None})
        elif m := RE_ETA.match(line):
            results.append({**(policy or {"policy": "", "depth": None}), "method": f"eta {m[1]}", "exploitability": float(m[2]), "pre_fix": False})
    return {"points": points, "results": results, "blueprint": blueprint, "game": game}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse_jsonl(path):
    """A metrics.jsonl: its points, and the games and matchups of all its rows added up. A last line that is still being written is left out."""
    with open(path, "rb") as f:
        text = f.read()
    points, meta, games, by_type = [], {}, {}, {}
    for line in text[:text.rfind(b"\n") + 1].decode("utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "step" not in row:
            meta.update(row)
            continue
        # numbers are charted; short strings (e.g. field_worst, the weakest matchup's name) ride along for tooltips
        point = {k: v for k, v in row.items() if _is_number(v) or isinstance(v, str) and len(v) < 80}
        if isinstance(row.get("league"), dict):   # opponent -> [games this iteration, learner wins, running win rate]
            point["league"] = {k: v[:3] for k, v in row["league"].items() if isinstance(v, list)}
        points.append(point)
        if isinstance(row.get("matchups_by"), dict):   # game type -> "A|B": [games, wins of A, wins of B, draws], kept as [wins of A, wins of B]
            for label, matchups in row["matchups_by"].items():
                add_wins(by_type.setdefault(label, {}), {pair: v[1:3] for pair, v in matchups.items()})
        if isinstance(row.get("games"), dict):   # per-iteration game mix (docs/dashboard.md)
            add_counts(games, row["games"])
    return {"points": points, "config": meta.get("config"), "game": meta.get("game"), "games": games, "mby": by_type}


def parse_curve(path):
    with open(path, encoding="utf-8") as f:
        return parse_curve_obj(json.load(f))


def parse_curve_obj(o):
    points = []
    for row in o.get("curve", []):
        point = {("step" if k.lower() == "iter" else k.lower()): v for k, v in row.items() if isinstance(v, (int, float))}
        if "value" in point:
            point["value_p0"] = point.pop("value")
        points.append(point)
    return {"points": points, "config": o.get("args"), "game": o.get("game"), "final": o.get("exploitability")}


# ---- games ----

def add_wins(total, matchups):
    """Adds {"A|B": [wins of A, wins of B]} to total."""
    for pair, (a, b) in matchups.items():
        t = total.setdefault(pair, [0, 0])
        t[0] += a; t[1] += b


def add_counts(total, counts):
    """Adds numbers and tables of numbers (or of lists of numbers) to total, key by key; anything else is left out."""
    for key, value in counts.items():
        if isinstance(value, dict):
            table = total.setdefault(key, {})
            for k, v in value.items():
                if not isinstance(v, list):
                    table[k] = table.get(k, 0) + v
                elif k in table:
                    table[k] = [a + b for a, b in zip(table[k], v)]
                else:
                    table[k] = list(v)
        elif isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


class GameCounts:
    """Adds up finished games: the mix of characters, gems and agents, and who won."""

    def __init__(self):
        self.n = self.turns = self.decisions = self.errors = self.unfinished = 0
        self.matchups, self.agents, self.gems, self.by_gem = {}, {}, {}, {}   # matchups: "A|B" -> [games, wins of A, wins of B, draws]

    def add(self, chars, gems, winner, turns, agents, decisions=0, error=False):
        self.n += 1; self.turns += turns; self.decisions += decisions
        cell = self.matchups.setdefault("|".join(chars), [0, 0, 0, 0])
        cell[0] += 1
        if error:
            self.errors += 1
        elif winner in (0, 1, 2):
            cell[1 + winner] += 1
        else:
            self.unfinished += 1
        self.agents[agents] = self.agents.get(agents, 0) + 1
        for g in gems:
            self.gems[g] = self.gems.get(g, 0) + 1
        if not error:
            tally_gems(self.by_gem, *chars, *gems, winner)

    def result(self):
        return {**self.by_gem, "games": self.n, "matchups": self.matchups, "agents": self.agents, "gems": self.gems, "turns": self.turns, "decisions": self.decisions,
                "errors": self.errors, "unfinished": self.unfinished}


def _game_of(line):
    """(a shard's game without its decisions, how many it had). The decisions are most of the line, so they are counted without parsing them."""
    start, end = line.find(',"decisions":['), line.rfind('],"winner"')
    if start < 0 or end < start:
        game = json.loads(line)
        return game, len(game.get("decisions", []))
    return json.loads(line[:start] + "," + line[end + 2:]), line.count('"move":', start, end)


def parse_shard(path):
    """Game counts from one batch shard (part-*.jsonl.gz, docs/batch.md). Stops quietly at a truncated end, since the runner may still be writing the file."""
    counts = GameCounts()
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    game, decisions = _game_of(line)
                except json.JSONDecodeError:
                    break
                a, b = game["players"]
                counts.add((a["character"], b["character"]), (a.get("gem", "?"), b.get("gem", "?")), game.get("winner"), game.get("turns", 0),
                           a.get("agent", "?") + " vs " + b.get("agent", "?"), decisions, "error" in game)
    except (EOFError, OSError, zlib.error):
        pass
    return counts.result()


_vocab = {}   # the names in vocab.json and the file's time


def vocab_names(root):
    """Character and gem names for the full game's enum ints (data/full/vocab.json)."""
    path = os.path.join(root, "full", "vocab.json")
    try:
        mtime = os.path.getmtime(path)
        if _vocab.get("mtime") != mtime:
            with open(path, encoding="utf-8") as f:
                names = json.load(f)
            gems = names.get("gems", [])
            _vocab.update(mtime=mtime, characters=names.get("characters", []), gems=gems + ["Orange", "Diamond"] if len(gems) == 6 else gems)
    except (OSError, ValueError):
        pass
    return _vocab.get("characters", []), _vocab.get("gems", [])


def parse_res(path, root):
    """An imitation-data results file: int32[games, 8] = game, seed, winner, turns, c0, c1, g0, g1."""
    characters, gems = vocab_names(root)
    name = lambda names, i: names[i] if 0 <= i < len(names) else f"#{i}"
    with open(path, "rb") as f:
        b = f.read()
    a = array.array("i")
    a.frombytes(b[: len(b) // 32 * 32])
    if sys.byteorder != "little":
        a.byteswap()
    counts = GameCounts()
    for r in range(0, len(a), 8):
        _, _, winner, turns, c0, c1, g0, g1 = a[r:r + 8]
        if turns > 0:   # else a row that is not written yet
            counts.add((name(characters, c0), name(characters, c1)), (name(gems, g0), name(gems, g1)), winner, turns, "hard vs hard")
    return counts.result()


# ---- the test queue ----

def _job_comment(lines):
    """A job script's explanation: the comment lines at its top, without the bookkeeping ones."""
    comment = []
    for line in lines:
        if not comment and not line.strip():
            continue
        if not line.startswith("#") or line.startswith("#!"):
            break
        text = line.lstrip("# ").strip()
        if text and not text.lower().startswith(("owner-session", "expect:", "progress-log")):
            comment.append(text)
    return " ".join(comment)


def read_job(path, project=None):
    """What a queue script says about itself: its comment, its arms (arm.sh <name> <iterations>) and how to follow its progress."""
    text = read_text(path)
    lines = text.splitlines()
    arms = []
    for line in lines:
        games = re.search(r"\bGAMES=(\d+)", line)
        arms += [{"name": name, "iters": int(iters), "games": int(games.group(1)) if games else 4096} for name, iters in RE_ARM.findall(line)]   # arm.sh's default is 4096
    job = {"comment": _job_comment(lines)[:600], "arms": arms, "ladder": "ladder.py" in text}
    if not project:
        return job
    # a job that is not an arm.sh sweep (mini-game runs and the like) shows as running while the log it redirects to (`> path.log`, or `# progress-log: path`) is written
    log = re.search(r"^#\s*progress-log:\s*(\S+)", text, re.M) or re.search(r">\s*(\S+\.log)\s*2>&1", text)
    if log:
        job["progress_log"] = log.group(1)
    specialist = re.search(r"spec_test\.sh\s+(\w+)", text)
    if specialist:   # two arms with the budget written in scripts/spec_test.sh
        script = read_text(os.path.join(project, "scripts", "spec_test.sh"))
        budget = re.search(r"--iters (\d+) --games (\d+)", script)
        if budget:
            job["spec"] = {"char": specialist.group(1), "iters": int(budget.group(1)), "games": int(budget.group(2)), "arms": len(re.findall(r"^arm \S+", script, re.M))}
    return job
