"""Live training dashboard: a stdlib-only local web server that charts the runs in the run database.

    python python/dashboard.py            # then open http://localhost:8765
    python python/dashboard.py --port 8800 --root D:/Projects/yomi2/data --host 0.0.0.0

Nothing to install. The page (dashboard.html) polls every few seconds, so a run shows up and updates while it is going. See docs/dashboard.md.

This file is the web server. What it serves comes from dash_scan.py (all runs, batches and queue jobs), dash_islands.py (the league's islands), dash_gems.py (the best-gem
chart), dashdelta.py (what changed since the page last asked) and dash_files.py (parsers for files that are not in the database yet).
"""
import argparse, collections, gzip, hashlib, json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dashdelta
import ddspan   # Datadog APM spans, off unless data/full/DDTRACE exists
from dashdelta import finite
# scripts and tests use these as dashboard.<name>
from dash_files import SKIP_DIRS, add_counts, parse_curve, parse_curve_obj, parse_jsonl, parse_log, parse_res, parse_shard, read_job, variant_of, vocab_names   # noqa: F401
from dash_gems import gemgrid_json, selfplay_blob   # noqa: F401
from dash_islands import archived_islands, island_detail, island_matchups, islands_of, panel_generations, settledness, shared_exploiters   # noqa: F401
from dash_scan import experiments, history_rows, scan, slim   # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), "web", "dist")   # what `npm run build` in web/ makes
SCAN_SECONDS = 15
JSON = "application/json"


# ---- one scan for all pages ----

_scan = [0.0, None]   # when it was made, the scan
_scan_lock, _first_scan_lock = threading.Lock(), threading.Lock()
_scan_running = [False]


def _make_scan(root):
    try:
        d = scan(root)
        with _scan_lock:
            _scan[:] = [time.time(), d]
        return d
    finally:
        _scan_running[0] = False


def latest_scan(root):
    """The scan is shared by every open page: it takes 2-4 s and the pages poll every 5 s, so scanning inside each request kept a core busy. One older than SCAN_SECONDS is
    still answered at once, while a background thread makes the next."""
    with _scan_lock:
        made, d = _scan
        if d is not None:
            if time.time() - made > SCAN_SECONDS and not _scan_running[0]:
                _scan_running[0] = True
                threading.Thread(target=_make_scan, args=(root,), daemon=True).start()
            return d
    with _first_scan_lock:   # the first scan takes minutes: requests that come meanwhile wait for it instead of each starting their own
        return _scan[1] if _scan[1] is not None else _make_scan(root)


# ---- the answers ----

Answer = collections.namedtuple("Answer", "body type tag zipped", defaults=(JSON, None, None))   # tag and zipped: when they are known already

_whole = {}   # view -> the Answer of the latest scan
_cuts, _cut_lock = {}, threading.Lock()   # view -> (tag, sections, the scan), for /api/delta


def _view(root, q):
    """What a page asked to see: (key, the scan, slim's arguments)."""
    d = latest_scan(root)
    full, games, mx = q.get("full", ""), q.get("games", "0"), int(q.get("mx", "5"))
    return (id(d), full, games, mx, tuple(archived_islands())), d, (set(full.split(",")) - {""}, games == "1", mx)


def _data(root, q):
    """The scan as one JSON. The same scan answers every page: it is serialized (18 MB) and gzipped once, not per request."""
    key, d, shown = _view(root, q)
    answer = _whole.get(key)
    if answer is None:
        view = slim(d, *shown)
        try:
            body = json.dumps(view, allow_nan=False).encode()   # the common case: nothing to clean, no walk of the 5 MB structure
        except ValueError:
            body = json.dumps(finite(view)).encode()   # a trainer logged a NaN or Infinity: send null instead
        answer = Answer(body, JSON, hashlib.sha1(body).hexdigest()[:16], gzip.compress(body, 5))
        _whole.clear(); _whole[key] = answer
    return answer


def _delta(root, q):
    """What the page polls: only what changed since the version it has (python/dashdelta.py)."""
    key, d, shown = _view(root, q)
    with _cut_lock:   # one page at a time cuts; the others then find it done
        if key not in _cuts:
            for old in [k for k in _cuts if k[0] != key[0]] + list(_cuts)[:-2]:   # older scans, and at most three views of this one
                _cuts.pop(old, None)
            _cuts[key] = (*dashdelta.cut(slim(d, *shown)), d)   # holding the scan keeps its id from being reused
        tag, sections, _ = _cuts[key]
        return dashdelta.since(tag, sections, q.get("since", ""))


def _about_islands():
    import island_docs
    return json.dumps(island_docs.island_docs()).encode()


def _matchup_ranges():
    import matchup_ranges
    return json.dumps(matchup_ranges.report()).encode()


def _investigations():
    from yomi import investigations
    db = investigations.connect()
    try:
        return json.dumps(investigations.overview(db, closed=True)).encode()
    finally:
        db.close()


# path (or its start) -> the JSON it answers with, given the query; an exception is answered as {"error": ...}
ROUTES = {
    "/api/gemgrid": lambda q: gemgrid_json(q.get("net", ""), q.get("isl", "")),
    "/api/aboutislands": lambda q: _about_islands(),
    "/api/investigations": lambda q: _investigations(),
    "/api/matchupranges": lambda q: _matchup_ranges(),
    "/api/panelgen": lambda q: panel_generations(),
    "/api/xexp": lambda q: shared_exploiters(),
    "/api/island": lambda q: island_detail(q.get("letter", "")),
    "/api/history": lambda q: json.dumps({"history": history_rows()}).encode(),
}


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _page():
    body = _read(os.path.join(HERE, "dashboard.html"))
    if os.path.exists(os.path.join(WEB, "app.css")):
        body = body.replace(b"</head>", b'<link rel="stylesheet" href="/web/app.css">\n</head>', 1)
    return Answer(body, "text/html; charset=utf-8")


def answer(root, url):
    """The Answer to a GET, or None if there is no such page."""
    path, query = url.split("?")[0], urlparse(url).query
    q = {k: v[0] for k, v in parse_qs(query).items()}
    if path.startswith("/api/delta"):
        return Answer(_delta(root, q))
    if path.startswith("/api/data"):
        return _data(root, q)
    for start, route in ROUTES.items():
        if path.startswith(start):
            try:
                return Answer(route(q))
            except Exception as e:
                return Answer(json.dumps({"error": repr(e)}).encode())
    if path in ("/web/app.js", "/web/app.css") and os.path.exists(os.path.join(WEB, path[5:])):
        return Answer(_read(os.path.join(WEB, path[5:])), "text/javascript; charset=utf-8" if path.endswith(".js") else "text/css")
    return _page() if url in ("/", "/index.html") else None


class Handler(BaseHTTPRequestHandler):
    root = None

    def _send(self, code, headers, body=b""):
        self.send_response(code)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self._send(code, {"Content-Type": JSON, "Cache-Control": "no-store", "Content-Length": str(len(body))}, body)

    # Datadog APM (python/ddspan.py): one span per request, resource "GET /api/data", tagged with the status code
    def send_response(self, code, message=None):
        self._dd_code = code
        super().send_response(code, message)

    def _traced(self, method, fn):
        with ddspan.span("http.request", resource=f"{method} {urlparse(self.path).path}", root=True, **{"http.method": method}) as s:
            fn()
            ddspan.tags(s, **{"http.status_code": str(getattr(self, "_dd_code", ""))})

    def do_POST(self):
        self._traced("POST", self._post)

    def do_GET(self):
        self._traced("GET", self._get)

    def _post(self):
        """League controls (python/trainctl.py): /api/control/<pause|resume|stop|stop-now|start>."""
        import trainctl
        controls = {"pause": trainctl.pause, "resume": trainctl.resume, "stop": trainctl.stop, "start": trainctl.start, "stop-now": lambda: trainctl.stop(now=True)}
        control = controls.get(self.path.rsplit("/", 1)[-1])
        if not self.path.startswith("/api/control/") or control is None:
            self.send_error(404)
        elif self.headers.get("X-Yomi-Control") != "1":   # only the page's own buttons (a plain cross-site form cannot set it)
            self.send_error(403)
        else:
            try:
                self._json({"message": control(), "status": trainctl.status()})
            except Exception as e:
                self._json({"message": f"error: {e}"}, 500)

    def _get(self):
        if self.path.startswith("/api/control"):
            import trainctl
            self._json(trainctl.status())
            return
        a = answer(self.root, self.path)
        if a is None:
            self.send_error(404)
            return
        # The data is a few MB and mostly unchanged between polls: answer "not modified" when the browser
        # already has it, and gzip it otherwise (about 10x smaller, which matters on a phone).
        tag = f'"{a.tag or hashlib.sha1(a.body).hexdigest()[:16]}"'
        if self.headers.get("If-None-Match") == tag:
            self._send(304, {"ETag": tag})
            return
        headers, body = {"Content-Type": a.type, "Cache-Control": "no-cache", "ETag": tag}, a.body
        if "gzip" in (self.headers.get("Accept-Encoding") or "") and len(body) > 4096:
            headers["Content-Encoding"], body = "gzip", a.zipped or gzip.compress(body, 5)
        self._send(200, {**headers, "Content-Length": str(len(body))}, body)

    def log_message(self, *a):
        pass


# ---- running it ----

WATCHED = ("dashboard.py", "dash_files.py", "dash_gems.py", "dash_islands.py", "dash_scan.py", "dashdelta.py", "island_docs.py", "gem_chart.py", "panel_members.py", "registry.py",
           "trainctl.py", "yomi/db.py", "yomi/db_schema.py", "yomi/db_import.py", "yomi/legacy.py", "yomi/planner.py")


def _file_times():
    paths = [os.path.join(HERE, f) for f in WATCHED]
    return [os.path.getmtime(p) if os.path.exists(p) else 0 for p in paths]


def reloader():
    """Run the server as a child process and start it again when one of its Python files changes (or when it dies): no more dashboard restarts by hand.
    The page itself (dashboard.html, web/) is read per request and needs none; `npm run dev` in web/ adds hot reload to it."""
    while True:
        seen = _file_times()
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env=dict(os.environ, YOMI_DASH_CHILD="1"))
        try:
            while child.poll() is None and _file_times() == seen:
                time.sleep(2)
        except KeyboardInterrupt:
            child.terminate()
            return
        if child.poll() is None:
            print("dashboard: a Python file changed, restarting the server", flush=True)
            child.terminate()
            try:
                child.wait(15)
            except subprocess.TimeoutExpired:
                child.kill()
        else:
            print(f"dashboard: the server exited ({child.returncode}), restarting in 3 s", flush=True)
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to view from other devices on your network")
    ap.add_argument("--dump", action="store_true", help="print the scanned data as JSON and exit")
    ap.add_argument("--no-reload", action="store_true", help="do not restart the server when its Python files change")
    a = ap.parse_args()
    if not a.dump and not a.no_reload and not os.environ.get("YOMI_DASH_CHILD"):
        return reloader()
    root = os.path.abspath(a.root)
    if a.dump:
        json.dump(scan(root), sys.stdout, indent=1)
        return
    Handler.root = root
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"dashboard for {root} at http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
