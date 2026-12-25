"""Package a policy checkpoint for the in-game bot (src/Yomi.NetBot plugin and src/Yomi.DropIn; docs/netbot.md).

Writes <out>/net.bin (weights in the hub's format, first layer cropped to --features), vocab.txt (phase ids and move
templates from vocab.json, plus "E NAME=value" encoder settings and "O name value" play options), fixture.bin (a few
inputs with torch's outputs, for Yomi.NetBotCheck), source.txt, and copies the built BepInEx plugin DLL. CPU only.

  .venv/Scripts/python.exe python/export_netbot.py --ckpt data/full/seedE/r23-reader-main/best.pt \
      --features 2515 --env YOMI_SPEED_INPUTS=1 --opt no-backout=1 --opt turn-budget=50
"""
import argparse, json, os, shutil, struct, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hub import save_weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def forward(sd, x):
    """The policy MLP in plain torch: Linear [+ character and gem adapters] [+ LayerNorm] + ReLU per layer, then pi and tanh(v)."""
    ln = sd.get("body.1.weight") is not None and sd["body.1.weight"].dim() == 1
    stride = 3 if ln else 2
    h = torch.from_numpy(x)
    if "ad.dims" in sd:   # python/char_adapter.py: B ((A h) * mask) added to the pre-activation of every layer from `first` on
        nc, ng, rc, rg, first = (int(v) for v in sd["ad.dims"])
        mask = torch.cat([h[:, :2 * nc].repeat_interleave(rc, 1), h[:, 2 * nc:2 * nc + 2 * ng].repeat_interleave(rg, 1)], 1)
    i = 0
    while f"body.{stride * i}.weight" in sd:
        z = h @ sd[f"body.{stride * i}.weight"].T + sd[f"body.{stride * i}.bias"]
        if "ad.dims" in sd and i >= first:
            z = z + ((h @ sd[f"ad.A.{i - first}"].T) * mask) @ sd[f"ad.B.{i - first}"].T
        h = z
        if ln:
            h = torch.nn.functional.layer_norm(h, (h.shape[-1],), sd[f"body.{stride * i + 1}.weight"], sd[f"body.{stride * i + 1}.bias"], 1e-5)
        h = torch.relu(h)
        i += 1
    return (h @ sd["pi.weight"].T + sd["pi.bias"]).numpy(), torch.tanh(h @ sd["v.weight"].T + sd["v.bias"]).squeeze(-1).numpy(), i, ln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "netbot", "YomiNetBot"))
    ap.add_argument("--vocab", default=os.path.join(ROOT, "data", "full", "vocab.json"))
    ap.add_argument("--features", type=int, default=0, help="input width the net plays with (crops zero columns beyond it)")
    ap.add_argument("--env", action="append", default=[], help="encoder setting NAME=value, e.g. YOMI_SPEED_INPUTS=1")
    ap.add_argument("--opt", action="append", default=[], help="play option name=value: no-backout, turn-budget, max-toggles")
    ap.add_argument("--dll", default=os.path.join(ROOT, "src", "Yomi.NetBot", "bin", "Release", "netstandard2.1", "Yomi.NetBot.dll"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sd = torch.load(a.ckpt, map_location="cpu")
    sd = {k: v.float() for k, v in sd.items() if torch.is_tensor(v)}
    w0 = sd["body.0.weight"]
    if a.features and w0.shape[1] > a.features:
        extra = w0[:, a.features:].abs().max().item()
        if extra != 0:
            sys.exit(f"columns past {a.features} are not zero (max {extra}): the net uses them")
        sd["body.0.weight"] = w0[:, :a.features].contiguous()
    save_weights(sd, os.path.join(a.out, "net.bin"))
    with open(a.vocab) as f:
        v = json.load(f)
    with open(os.path.join(a.out, "vocab.txt"), "w", newline="\n") as f:
        for e in a.env:
            f.write(f"E {e}\n")
        for o in a.opt:
            k, val = o.split("=", 1)
            f.write(f"O {k} {val}\n")
        # One-hot orders as in training (the headless engine's lists, recorded in vocab.json). The game client sets
        # its own gem list (8 with the expansion), so the in-game encoder must not take the engine's.
        for c in v["characters"]:
            f.write(f"C {c}\n")
        for g in v["gems"]:
            f.write(f"G {g}\n")
        f.write(f"F {sd['body.0.weight'].shape[1]}\n")
        for p in v["phases"]:
            f.write(f"P {p}\n")
        for m in v["move_templates"]:
            f.write(f"M {m}\n")

    # Fixture: sparse random inputs (like encoder rows) and torch's logits and value.
    nf = sd["body.0.weight"].shape[1]
    rng = np.random.default_rng(1)
    x = np.zeros((8, nf), np.float32)
    for r in range(8):
        idx = rng.choice(nf, 200, replace=False)
        x[r, idx] = rng.choice([0.25, 0.5, 1.0], 200).astype(np.float32)
    logits, value, layers, ln = forward(sd, x)
    with open(os.path.join(a.out, "fixture.bin"), "wb") as f:
        f.write(struct.pack("<iii", 8, nf, logits.shape[1]))
        f.write(x.tobytes()); f.write(logits.astype("<f4").tobytes()); f.write(value.astype("<f4").tobytes())

    if os.path.exists(a.dll):
        shutil.copy2(a.dll, os.path.join(a.out, "Yomi.NetBot.dll"))
    else:
        print(f"note: {a.dll} not built yet; build src/Yomi.NetBot first")
    with open(os.path.join(a.out, "source.txt"), "w") as f:
        f.write(os.path.abspath(a.ckpt) + "\n" + " ".join(sys.argv[1:]) + "\n")
    print(f"{a.ckpt}: {layers} layers x {sd['pi.weight'].shape[1]}{' LayerNorm' if ln else ''}, {nf} inputs, "
          f"{sd['pi.weight'].shape[0]} actions -> {a.out}")


if __name__ == "__main__":
    main()
