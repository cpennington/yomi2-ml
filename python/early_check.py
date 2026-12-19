"""Early-stop check for scripts/arm.sh: python early_check.py <arm dir> <base arm dir> <iteration> <margin>
Prints nothing until both arms have a field_mean at that iteration, then 'stop <arm> <base>' if the arm is <margin> or more
below the base arm at that iteration AND at the eval before it (50 earlier), else 'ok <arm> <base>'."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.db import stage_points   # a stage's rows live in the run database
arm, base, it, margin = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
def at(d, it=it):
    try:
        for r in stage_points(d):
            if r.get("step") == it and "field_mean" in r: return r["field_mean"]
    except Exception: pass
a, b = at(arm), at(base)
a0, b0 = at(arm, it - 50), at(base, it - 50)
if a is not None and b is not None and a0 is not None and b0 is not None:
    low = a <= b - margin - 1e-9 and a0 <= b0 - margin - 1e-9
    print(("stop" if low else "ok"), f"{a:.3f} {b:.3f}")
