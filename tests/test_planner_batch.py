"""python/planner_batch.py: the paired gain, and reading a batch folder."""
import gzip, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import planner_batch as P


def test_gain_is_paired():
    g, se = P.gain([True, True, False, True], [True, False, False, True])
    assert abs(g - 0.25) < 1e-9 and 0.21 < se < 0.22


def test_winners_reads_every_shard():
    with tempfile.TemporaryDirectory() as d:
        for i, w in enumerate((0, 1)):
            with gzip.open(os.path.join(d, f"part-{i}.jsonl.gz"), "wt", encoding="utf-8") as f:
                f.write(json.dumps(dict(seed=5 + i, winner=w, **({"error": "x"} if i else {}))) + "\n")
        assert P.winners(d) == {5: (0, None), 6: (1, "x")}
