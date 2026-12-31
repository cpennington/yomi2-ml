"""Datadog APM spans for training (2026-12-20, Cale): the supervisor's rounds and queue jobs, the trainer's iterations (waiting for games,
the update, evals), self-play calls, and the dashboard's requests; the engine adds its own under the self-play calls (src/Yomi.Headless/DdTrace.cs).

Off unless data/full/DDTRACE exists or YOMI_DDTRACE=1 (YOMI_DDTRACE=0 forces it off). When on, ddtrace's tracer sends spans to the local Datadog
Agent (localhost:8126; DD_TRACE_AGENT_URL overrides), with env "yomi2" unless DD_ENV is set, and YOMI_DDTRACE=1 is exported so the engine
processes started from here trace too. Only these hand-made spans are sent: no library is patched (sqlite and subprocess calls would be
thousands of spans an hour). Every function here is a no-op when tracing is off or ddtrace is missing, so the pinned training code runs the same
without it.

    from ddspan import span, tags
    with span("train.iteration", resource="E r26", iteration=12) as s:
        ...
        tags(s, vs_hard=0.71)
"""
import contextlib
import os
import sys

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_flag = os.environ.get("YOMI_DDTRACE", "")
ENABLED = _flag == "1" or (_flag != "0" and os.path.exists(os.path.join(ROOT, "data", "full", "DDTRACE")))
_tracer = None
# the service a span belongs to: DD_SERVICE, else from the script that is running (full_stream -> yomi-full_stream; python -m yomi -> yomi-supervisor)
_script = os.path.splitext(os.path.basename(sys.argv[0] if sys.argv and sys.argv[0] else "python"))[0]
SERVICE = os.environ.get("DD_SERVICE") or ("yomi-supervisor" if _script == "__main__" else f"yomi-{_script}")


def program(script):
    """This process now runs another program (one_process.py): its spans' service, and the switch read again."""
    global SERVICE, ENABLED
    SERVICE = os.environ.get("DD_SERVICE") or f"yomi-{os.path.splitext(os.path.basename(script))[0]}"; flag = os.environ.get("YOMI_DDTRACE", "")
    ENABLED = flag == "1" or (flag != "0" and os.path.exists(os.path.join(ROOT, "data", "full", "DDTRACE")))


def stage_name(out):
    """A stage's folder relative to data/full (seedE/r26-reader-main), for span resources; the folder name if it lies elsewhere."""
    try:
        r = os.path.relpath(os.path.abspath(out), os.path.join(ROOT, "data", "full")).replace("\\", "/")
        return r if not r.startswith("..") else os.path.basename(os.path.normpath(out))
    except ValueError:   # another drive
        return os.path.basename(os.path.normpath(out))


def tracer():
    """ddtrace's global tracer, or None when tracing is off or ddtrace cannot load."""
    global _tracer, ENABLED
    if not ENABLED:
        return None
    if _tracer is None:
        try:
            os.environ.setdefault("DD_ENV", "yomi2")
            os.environ.setdefault("DD_TRACE_STARTUP_LOGS", "false")
            os.environ["YOMI_DDTRACE"] = "1"   # engine processes started from here send their spans too
            from ddtrace.trace import tracer as t
            _tracer = t
        except Exception as e:
            ENABLED = False
            print(f"ddspan: tracing off ({e!r})", flush=True)
            return None
    return _tracer


def tags(s, **kv):
    """Numbers become span metrics (graphable in APM), everything else string tags. None values are skipped."""
    if s is None:
        return
    for k, v in kv.items():
        if v is None:
            continue
        try:
            if isinstance(v, bool):
                s.set_tag(k, "true" if v else "false")
            elif isinstance(v, (int, float)):
                s.set_metric(k, float(v))
            else:
                s.set_tag(k, str(v))
        except Exception:
            pass


@contextlib.contextmanager
def span(name, resource=None, service=None, root=False, **kv):
    """A span (child of the active one unless root=True), with tags; yields it, or None when tracing is off. An exception marks it as an error."""
    t = tracer()
    if t is None:
        yield None
        return
    try:
        s = t.start_span(name, child_of=None if root else t.current_span(), service=service or SERVICE, resource=resource or name, activate=True)
    except Exception:
        yield None
        return
    tags(s, **kv)
    try:
        yield s
    except BaseException as e:
        try:
            s.set_exc_info(type(e), e, e.__traceback__)
        except Exception:
            pass
        raise
    finally:
        try:
            s.finish()
        except Exception:
            pass


def context(s=None):
    """{"trace_id", "parent_id", "tid"} of span s (else the active one) for the engine to parent its spans on, or None."""
    t = tracer()
    if t is None:
        return None
    try:
        s = s or t.current_span()
        if s is None:
            return None
        tid = int(s.trace_id)
        return {"trace_id": tid & (2 ** 64 - 1), "parent_id": int(s.span_id), "tid": f"{tid >> 64:016x}" if tid >> 64 else None}
    except Exception:
        return None
