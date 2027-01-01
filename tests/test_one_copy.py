"""python/one_copy.py: the same net under two names is one file on disk."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import one_copy as OC


def put(p, b):
    with open(p, "wb") as f:
        f.write(b)


def test_only_files_with_the_same_bytes_are_linked(tmp_path):
    d, run = tmp_path / "r01-reader-main", tmp_path / "r02-reader-main"; os.makedirs(d); os.makedirs(run)
    for n, b in (("last.pt", b"A" * 9), ("snapshot.pt", b"A" * 9), ("ema.pt", b"B" * 9), ("best.pt", b"B" * 9), ("best-raw.pt", b"C" * 9), ("train.log", b"A" * 9)):
        put(d / n, b)
    put(run / "ema.pt", b"B" * 9); put(run / "best.pt", b"B" * 9)   # no last.pt: still running
    same = lambda x, y: os.path.samefile(d / x, d / y); before = {n: open(d / n, "rb").read() for n in os.listdir(d)}
    OC.main([str(tmp_path)]); assert not same("last.pt", "snapshot.pt"), "nothing without --do"
    OC.main([str(tmp_path), "--do"])
    assert same("last.pt", "snapshot.pt") and same("ema.pt", "best.pt") and not same("last.pt", "best.pt") and not same("last.pt", "train.log") and not os.path.samefile(run / "ema.pt", run / "best.pt")
    assert {n: open(d / n, "rb").read() for n in os.listdir(d)} == before and OC.same_in(d) == []


def test_a_link_replaces_what_was_there_and_can_be_repeated(tmp_path):
    a, b, raw = (str(tmp_path / n) for n in "abc"); put(a, b"new"); put(b, b"old")
    OC.link(b, raw); OC.link(a, b); OC.link(a, b)
    assert open(b, "rb").read() == b"new" and open(raw, "rb").read() == b"old" and os.path.samefile(a, b)
    os.remove(a); assert open(b, "rb").read() == b"new"


def test_the_loop_links_its_nets(tmp_path):
    import loop_league as LL
    for n in ("best", "ema"):
        for s in (".pt", ".belief.bin"):
            put(tmp_path / (n + s), (n + s).encode())
    for _ in range(2):   # again after a crash
        LL.adopt_ema(str(tmp_path)); read = lambda n: open(tmp_path / n, "rb").read()
        assert read("best.pt") == b"ema.pt" and not os.path.exists(tmp_path / "best-raw.pt") and read("best.belief.bin") == b"ema.belief.bin" and os.path.samefile(tmp_path / "best.pt", tmp_path / "ema.pt")
