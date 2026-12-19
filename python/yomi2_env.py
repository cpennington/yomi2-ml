"""Gym-style wrapper around the Yomi 2 headless rules engine.

Talks to `Yomi.Headless serve` over stdin/stdout, one JSON object per line (see
src/Yomi.Headless/Worker.cs for the protocol). Standard library only; if `gymnasium`
is installed you can wrap YomiEnv yourself, but it is not required.

    env = YomiEnv()                      # finds the Release build in the repo
    obs, info = env.reset(seed=1)        # you play seat 0 vs the built-in Hard AI
    while True:
        move = random.choice(info["legal"])
        obs, reward, terminated, truncated, info = env.step(move)
        if terminated or truncated:
            break
    env.close()

Actions are the engine's move strings (e.g. "play A1", "click T2", "c_exchange"). They come from
info["legal"] / env.legal_actions(), which is the complete legal set for the player to act.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parent.parent
DEFAULT_EXE = REPO / "src" / "Yomi.Headless" / "bin" / "Release" / "net8.0" / (
    "Yomi.Headless.exe" if os.name == "nt" else "Yomi.Headless"
)


class YomiError(RuntimeError):
    pass


class YomiEnv:
    """One game at a time against an opponent policy, from the point of view of seat `me`.

    opponent: "builtin" (the game's own AI, difficulty from ai0/ai1), "random", or "none".
    With "none" the caller drives both seats: after every step, info["actor"] says who acts,
    and the returned observation is that player's (masked) view.
    """

    def __init__(self, exe: Optional[str] = None, me: int = 0, opponent: str = "builtin",
                 max_steps: int = 5000, **setup: str):
        self.exe = str(exe or DEFAULT_EXE)
        self.me = me
        self.opponent = opponent
        self.max_steps = max_steps
        self.setup = setup  # optional c0, g0, c1, g1, ai0, ai1 (e.g. c1="Grave", g1="Red", ai1="Hard")
        self._steps = 0
        self._proc = subprocess.Popen(
            [self.exe, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
        )

    # -- protocol -------------------------------------------------------------------------
    def _call(self, **req: Any) -> dict:
        if self._proc.poll() is not None:
            raise YomiError("worker process has exited")
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise YomiError("worker closed its output")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise YomiError(resp.get("error", "unknown error"))
        return resp

    @staticmethod
    def _info(r: dict) -> dict:
        return {"actor": r["actor"], "legal": r["legal"], "winner": r["winner"]}

    # -- gym-style API --------------------------------------------------------------------
    def reset(self, seed: int = 1, **setup: str):
        """Start a new game. Returns (observation, info). Seed must be non-zero."""
        self._steps = 0
        r = self._call(cmd="reset", seed=seed, me=self.me, opponent=self.opponent,
                       **{**self.setup, **setup})
        return r["obs"], self._info(r)

    def step(self, move: str):
        """Play `move` for the player to act. Returns (obs, reward, terminated, truncated, info).

        reward is +1 / -1 for `me` winning / losing at the end of the game, else 0.
        """
        r = self._call(cmd="step", move=move)
        self._steps += 1
        truncated = not r["done"] and self._steps >= self.max_steps
        return r["obs"], float(r["reward"]), bool(r["done"]), truncated, self._info(r)

    def legal_actions(self) -> list[str]:
        return self._call(cmd="legal_actions")["legal"]

    def observation(self, player: Optional[int] = None) -> dict:
        """Masked observation for `player` (default: the player to act)."""
        req = {"cmd": "observation"}
        if player is not None:
            req["player"] = player
        return self._call(**req)["obs"]

    def state(self) -> str:
        """Full serialized engine state, including hidden information (for debugging only)."""
        return self._call(cmd="state")["state"]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._call(cmd="close")
            except (YomiError, OSError):
                pass
            self._proc.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
