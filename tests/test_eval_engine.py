"""The evaluation scripts on the compact engine (python/hub_eval.py, the line "evals" in data/full/SPEED): only the hub sees the engine's settings, and a net keeps the inputs it had."""
import os

import numpy as np
import torch

import hub_eval as H
import nets
from yomi import supervisor as S

NAMES = ("YOMI_ENGINE", "YOMI_ORACLE", "YOMI_GEM_INPUTS", "YOMI_EVAL_ENGINE")


def test_only_the_hub_sees_the_settings(monkeypatch):
    monkeypatch.setenv("YOMI_ORACLE", ""); monkeypatch.setenv("YOMI_ENGINE", "0"); monkeypatch.setenv("YOMI_GEM_INPUTS", "0")
    now = lambda: [os.environ.get(n) for n in NAMES[:3]]; assert H.public_inputs() == 2515
    with H.compact_engine(True):
        assert now() == ["1", "1", "1"]
    assert now() == ["0", "", "0"]
    with H.compact_engine(0):
        assert now() == ["0", "", "0"]
    monkeypatch.setenv("YOMI_GEM_INPUTS", "1"); assert H.public_inputs() == 2521


def test_the_inputs_behind_get_no_weight(monkeypatch, tmp_path):
    w = torch.ones(4, 2521); saved = {}
    monkeypatch.setattr(nets, "load_sd", lambda path, F, dev: {"body.0.weight": w[:, :F].clone()}); monkeypatch.setattr(H, "save_weights", lambda sd, out: saved.update(w=sd["body.0.weight"]))
    e = H.HubEval.__new__(H.HubEval); e.F, e.public, e.dir, e.files = 2795, 2515, str(tmp_path), {}
    e.file(("a.pt", 0)); assert saved["w"].shape == (4, 2795) and saved["w"][:, :2515].min() == 1 and saved["w"][:, 2515:].abs().max() == 0
    e.file(("a.pt", 1413)); assert saved["w"].shape == (4, 2795) and saved["w"].sum() == 4 * 1413
    e.F, e.public, e.files = 2521, 0, {}; e.file(("a.pt", 0)); assert saved["w"].shape == (4, 2521)


def test_the_switch(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "F", str(tmp_path)); on = lambda **k: S.Supervisor.rules_env("U", n=81, **k).get("YOMI_EVAL_ENGINE")
    assert on(panel=True) is None
    (tmp_path / "SPEED").write_text("engine UWX\n"); assert on(panel=True) is None
    (tmp_path / "SPEED").write_text("engine UWX\nevals\n"); assert on(panel=True) == "1" and on() is None
    assert S.Supervisor.rules_env("D", panel=True).get("YOMI_EVAL_ENGINE") == "1"
