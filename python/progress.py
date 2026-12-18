"""Standard progress reporting for queue jobs and long runs: written straight to the database (table job_progress) for the dashboard.

  from progress import Progress
  pr = Progress(path, total=5000, unit="iterations")     # path: only its file name is used, <job id>.progress.json: the job id
  pr.update(done)                                          # call every iteration; writes at most every 5 s

The row holds {done, total, unit, started, updated, finished}; the dashboard shows a bar and an ETA from the rate since
`started`. A job script passes the path with its own id (the queue's job id), e.g. --progress data/full/queue/0212-name.progress.json.
A run with several stages gives each Progress its own `stage` label; `base`/`span` map a stage onto part of the whole.
"""
import json, os, sys, time


class Progress:
    def __init__(self, path, total, unit="iterations", stage="", base=0, span=None):
        self.path, self.total, self.unit, self.stage = path, total, unit, stage
        self.base, self.span = base, span if span is not None else total
        self.started = time.time(); self._last = 0.0
        self.job = os.path.basename(path)[:-len(".progress.json")] if path and path.endswith(".progress.json") else (os.path.basename(path) if path else "")

    def update(self, done, finished=False, force=False):
        now = time.time()
        if not self.path or (now - self._last < 5 and not finished and not force):
            return
        self._last = now
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from yomi.db import set_progress
        set_progress(self.job, dict(done=self.base + done, total=self.total if self.span == self.total else self.base + self.span,
                                    unit=self.unit, stage=self.stage, started=self.started, updated=now, finished=finished))
