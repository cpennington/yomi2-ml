"""Tiny example: a uniform-random agent (seat 0) against the built-in Hard AI.

    dotnet build src/Yomi.Headless -c Release
    python python/example_random.py --games 20
"""
import argparse
import random
import time

from yomi2_env import YomiEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--opponent", default="builtin", choices=["builtin", "random"])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    wins = steps = 0
    t0 = time.time()
    with YomiEnv(me=0, opponent=args.opponent) as env:
        for i in range(args.games):
            obs, info = env.reset(seed=args.seed + i)
            done = False
            while not done:
                move = rng.choice(info["legal"])
                obs, reward, terminated, truncated, info = env.step(move)
                steps += 1
                done = terminated or truncated
            wins += reward > 0
            me, opp = obs["self"], obs["opp"]
            print(f"game {i + 1}: seed {args.seed + i}, {me.get('character')} vs {opp.get('character')}, "
                  f"reward {reward:+.0f}, turn {obs['turn']}")
    dt = time.time() - t0
    print(f"random agent won {wins}/{args.games}; {steps} steps in {dt:.1f}s ({steps / dt:.0f} steps/s)")


if __name__ == "__main__":
    main()
