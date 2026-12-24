"""python/full_stream.py: the span numbers of an iteration."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_an_iteration_after_a_pause_has_its_numbers_once():
    from full_stream import iteration_tags
    t = iteration_tags(2048, 60.0, {"t_play": 2.0}, {"paused_s": 60.0, "t_play": 2.5, "kl": 0.1, "best": True, "note": "x"})
    (lambda s, **kv: None)(None, **t)
    assert t == {"games": 2048, "paused_s": 60.0, "t_play": 2.5, "t_wait": None, "kl": 0.1}
