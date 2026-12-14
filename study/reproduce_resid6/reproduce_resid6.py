#!/usr/bin/env python3
"""Standalone reproduction of RSI-RESID-6 (Python 3.10+, standard library only).

No network, no CAIN repository import: the `cain` subset is bundled locally.
Runs the frozen confirmatory seeds 9-24 and checks the published aggregates.
"""
from __future__ import annotations
import json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cain.resid6.depth3 import build_p2, run_seed  # noqa: E402

EXPECT = {
    "static_solve": 0.8529411764705882, "static_ops": 14388.126838235294,
    "depth3_solve": 0.9411764705882353, "depth3_ops": 75802.89154411765,
    "delta": 0.08823529411764708, "ratio": 5.268433646461716,
}


def main() -> int:
    pre = json.loads((HERE / "RESID6_PREREGISTRATION.json").read_text())
    seeds = pre["confirm_seeds"]
    p2 = build_p2()
    t0 = time.time()
    ss = sd = os_ = od_ = 0.0
    for seed in seeds:
        a = run_seed(seed, "STATIC", p2)
        b = run_seed(seed, "DEPTH3", p2)
        ss += a["solve"]; os_ += a["ops"]
        sd += b["solve"]; od_ += b["ops"]
    n = len(seeds)
    out = {"static_solve": ss / n, "static_ops": os_ / n,
           "depth3_solve": sd / n, "depth3_ops": od_ / n,
           "delta": (sd - ss) / n, "ratio": od_ / os_, "wall_seconds": time.time() - t0}
    print(json.dumps(out, indent=1))
    bad = []
    for k, v in EXPECT.items():
        if abs(out[k] - v) > 1e-6:
            bad.append(f"{k}: {out[k]} != {v}")
    if bad:
        print("REPRODUCTION: MISMATCH")
        for b in bad:
            print(" ", b)
        return 1
    print("REPRODUCTION: MATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
