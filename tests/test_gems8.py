"""Orange and Diamond in loop U and island T (2026-12-25): the round it starts, and nets with and without the six inputs under every encoder."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_the_switch_comes_at_the_named_round():
    from yomi import supervisor as S
    env = S.Supervisor.rules_env
    for I, n in (("U", 11), ("T", 17)):
        assert "YOMI_GEMS8" not in env(I, n=n - 1) and "YOMI_GEM_INPUTS" not in env(I, n=n - 1)
        assert env(I, n=n)["YOMI_GEMS8"] == env(I, n=n)["YOMI_GEM_INPUTS"] == "1"
        p = env(I, panel=True, n=n); assert p["YOMI_GEM_INPUTS"] == "1" and "YOMI_GEMS8" not in p, "the panel keeps six gems"
    assert env("N")["YOMI_GEMS8"] == "1" and "YOMI_GEM_INPUTS" not in env("D", n=60)


def test_the_loop_command_hides_the_right_columns():
    import registry as R
    from yomi import supervisor as S
    keep = R.pool_for, R.refresh
    R.pool_for, R.refresh = (lambda *a, **k: ["p.pt"]), lambda: None
    try:
        for n, w in ((10, "2515"), (11, "2521")):
            c = S.Supervisor(dry=True).round_cmd("U", n); assert c[c.index("--oracle-from") + 1] == w
    finally:
        R.pool_for, R.refresh = keep


def test_a_gem_net_never_reads_other_columns_as_gems(tmp_path):
    import torch
    from nets import GEM_NET, load_sd
    p = str(tmp_path / "n.pt"); w = torch.ones(4, GEM_NET); old = os.environ.pop("YOMI_GEM_INPUTS", None)
    try:
        def load(nf):
            torch.save({"body.0.weight": w.clone()}, p); return load_sd(p, nf, "cpu")["body.0.weight"]
        assert load(2515).shape[1] == 2515
        x = load(2700); assert x.shape[1] == 2700 and float(x[:, 2515:].abs().sum()) == 0, "the hidden hands start at 2515 here"
        os.environ["YOMI_GEM_INPUTS"] = "1"; x = load(2700); assert float(x[:, 2515:2521].min()) == 1 and float(x[:, 2521:].abs().sum()) == 0
    finally:
        os.environ.pop("YOMI_GEM_INPUTS", None)
        if old is not None:
            os.environ["YOMI_GEM_INPUTS"] = old


def test_gem_check_covers_every_gem_and_seat():
    import gem_check as G
    j = G.jobs(("x", 0), 8); assert len(j) == 32 and len({(o, s, g) for o, s, _, _, g in j}) == 32 and all(g.startswith(f"--g{s} ") for _, s, _, _, g in j)
    assert "Diamond" in G.table({("a", o, g): 0.5 for o in ("the net", "Hard AI") for g in G.GEMS})
