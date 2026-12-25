"""A copy of a net that plays the same odds at another temperature: its policy output divided by T (above 1: it mixes more, below 1: less). Value and belief outputs stay as they are.

  python python/soften.py net.pt out.pt 1.5"""
import os, shutil, sys


def soften(sd, t):
    """The state dict with the policy head's logits divided by t. Pure."""
    return {k: v / t if k in ("pi.weight", "pi.bias") else v for k, v in sd.items()}


if __name__ == "__main__":
    import torch
    src, out, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save(soften(torch.load(src, map_location="cpu", weights_only=True), t), out)
    b = src[:-3] + ".belief.bin"
    if os.path.exists(b):
        shutil.copy(b, out[:-3] + ".belief.bin")
