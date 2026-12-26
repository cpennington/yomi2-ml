"""Live training progress to Datadog (2026-12-22, Cale): one line (kind "iter") per logged iteration, sent by the trainer while data/full/DDLOGS exists.

It can not slow or stop training: add() only puts the line in a bounded queue (a full queue drops it), and a daemon thread does the sending to the local Datadog Agent. A failed send
drops the line and waits a minute before the next try. python/dd_logs.py sends everything else after a round."""
import atexit, json, os, queue, socket, threading, time

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAG = os.path.join(ROOT, "data", "full", "DDLOGS")
PORT = int(os.environ.get("YOMI_DD_LOG_PORT", "10518"))
FIELDS = ("seconds", "entropy", "kl", "p0_win", "decisions_per_s", "vs_hard", "vs_target", "field_mean", "loop_worst", "loop_open")   # loop_*: a loop main's lowest win rate against its exploiters over their latest games, and how many still beat it
RETRY = 60.0   # seconds without tries after a failed send


def clock(t):
    """'Dec 22, 8:23 PM', in this computer's time zone (US Eastern)."""
    x = time.localtime(t)
    return f"{time.strftime('%b', x)} {x.tm_mday}, {x.tm_hour % 12 or 12}:{x.tm_min:02d} {'AM' if x.tm_hour < 12 else 'PM'}"


def is_loop(island):
    """Whether the island trains as an alternating loop (python/loop_league.py); False when that can not be told."""
    try:
        import registry
        return bool(registry.ISLANDS[island].get("loop"))
    except Exception:
        return False


def line(rel, island, rnd, role, row):
    """The line of one logged row of the stage folder rel (such as exabT/r03-reader-main)."""
    vals = {k: round(float(row[k]), 5) for k in FIELDS if isinstance(row.get(k), (int, float)) and row[k] == row[k]}
    sent = int(row.get("t") or time.time())
    return {"kind": "iter", "stage": rel, "step": int(row["step"]), **{k: v for k, v in (("island", island), ("round", rnd), ("role", role)) if v is not None}, **({"loop": 1} if is_loop(island) else {}), **vals,
            "sent": sent, "sent_at": clock(sent), "message": f"yomi2 iter {rel} {row['step']}", "service": "yomi-results", "ddsource": "yomi2"}


class Live:
    def __init__(self, port=PORT, size=2000):
        self.q, self.port, self.sock, self.wait = queue.Queue(size), port, None, 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, obj):
        try:
            self.q.put_nowait(obj)
        except queue.Full:
            pass

    def _run(self):
        while True:
            obj = self.q.get()
            try:
                if time.time() >= self.wait:
                    if self.sock is None:
                        self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
                    self.sock.sendall((json.dumps(obj) + "\n").encode())
            except Exception:
                try:
                    self.sock and self.sock.close()
                except Exception:
                    pass
                self.sock, self.wait = None, time.time() + RETRY
            finally:
                self.q.task_done()

    def drain(self, seconds=2.0):
        """At the end of the program: up to this long for the last lines."""
        end = time.time() + seconds
        while self.q.unfinished_tasks and time.time() < end:
            time.sleep(0.02)


_live = None


def iteration(writer, row):
    """Called by runlog.RunLog for every row it logs; writer is its yomi.db.StageWriter. Never raises."""
    global _live
    try:
        if "step" not in row or not getattr(writer, "stage", False) or not os.path.exists(FLAG):
            return
        if _live is None:
            _live = Live(); atexit.register(_live.drain)
        from yomi.db import classify, _letters
        if not hasattr(writer, "_dd"):
            island, rnd, _, role, _ = classify(writer.rel)
            writer._dd = (_letters().get(writer.rel.split("/")[0], island), rnd, role)
        _live.add(line(writer.rel, *writer._dd, row))
    except Exception:
        pass
