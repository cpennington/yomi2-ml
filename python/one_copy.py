"""One copy on disk for files that are the same (2026-12-28, Cale: "can we just name them so that we don't duplicate them in the first place?").

A finished stage keeps the same net under several names, because each name says what it is for: ema.pt is the weight average, best.pt what the island carries on with, last.pt the end of the
training, snapshot.pt what joins the pool. In the loops best is always the average and a snapshot always the end, so half of those files were copies. link() gives a file a second name instead
(a hard link: both names are the same bytes on disk, and deleting one leaves the other).

  python python/one_copy.py [--do] [FOLDER]     same nets within one folder of finished stages below FOLDER (data/full): what linking them would free; --do links them
"""
import argparse, collections, filecmp, os, sys

NETS = (".pt", ".belief.bin")


def link(src, dst):
    """dst becomes another name of src; whatever dst was is replaced in one step. Where links do not work it is a copy, as before."""
    if os.path.exists(dst) and os.path.samefile(src, dst):
        return
    tmp = dst + ".linking"
    if os.path.exists(tmp):
        os.remove(tmp)
    try:
        os.link(src, tmp)
    except OSError:
        import shutil
        shutil.copy(src, tmp)
    os.replace(tmp, dst)


def same_in(folder):
    """[(file to keep, a file with the same bytes that is not linked to it yet)] among a folder's nets. Every pair is compared in full."""
    sizes = collections.defaultdict(list)
    for e in os.scandir(folder):
        if e.is_file() and e.name.endswith(NETS):
            sizes[e.stat().st_size].append(e.path)
    out = []
    for files in sizes.values():
        kept = []
        for f in sorted(files, key=lambda p: (os.path.basename(p).split(".")[0] != "last", p)):
            twin = next((k for k in kept if os.path.samefile(k, f) or filecmp.cmp(k, f, shallow=False)), None)
            if twin is None:
                kept.append(f)
            elif not os.path.samefile(twin, f):
                out.append((twin, f))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?", default="data/full"); ap.add_argument("--do", action="store_true"); a = ap.parse_args(argv)
    n = freed = 0
    for d, _, files in os.walk(a.folder):
        if "last.pt" not in files:   # not a finished stage
            continue
        for keep, twin in same_in(d):
            size = os.path.getsize(twin)
            if a.do:
                link(keep, twin)
            n += 1; freed += size
    print(f"{n} files, {freed / 2**30:.1f} GB {'freed' if a.do else 'to free (--do links them)'}")


if __name__ == "__main__":
    sys.exit(main())
