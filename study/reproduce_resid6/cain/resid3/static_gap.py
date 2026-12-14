"""H1: can in-step exact->noise fallback beat the static noise-robust arm?

RESID-2's static NOISE_ROBUST arm solves almost everything but pays its cost on
clean phases.  A controller that tries EXACT first and falls back to
NOISE_ROBUST in the same step should match solve while saving ops on clean
phases.  Mode memory avoids retrying EXACT after a noisy step.
"""
from __future__ import annotations

import random

from cain.resid2.core import ComputeLedger, Task, eval_alg_program
from cain.resid2.noise_residual import (
    DEFAULT_BOUNDS, build_promoted_pools_ab, make_noise_task,
    solve_noise_robust_unified,
)
from cain.resid2.regime_intelligence import (
    DISTRACTORS, fn_A_F1, fn_A_F2, fn_A_G1, fn_A_N8, fn_A_N12,
    fn_B_B1, fn_B_B2, fn_B_BG1, fn_B_BN7, fn_B_BN10,
    make_stream_task, solve_add_resid_exact, solve_peel_exact,
)

PHASES = ["P1_CLEAN_A", "P2_TRAPS", "P3_NOISY", "P4_SHIFT_B",
          "P5_SIMULTANEOUS", "P6_GRADUAL", "P7_SURPRISE", "P8_RETURN"]


def build_stream(seed):
    steps = []
    idx = 0
    def add(phase, task, noisy=False):
        nonlocal idx
        steps.append({"idx": idx, "phase": phase, "task": task, "noisy": noisy})
        idx += 1
    for fam, fn in (("F1", fn_A_F1), ("F2", fn_A_F2), ("G1", fn_A_G1), ("N8", fn_A_N8), ("N12", fn_A_N12)):
        add("P1_CLEAN_A", make_stream_task(f"h1_{seed}_{idx}", fam, fn, seed + idx * 31, shifted=True))
    d = DISTRACTORS
    t_tr1, _ = make_noise_task("TRAP_SYSTEMATIC_MISMATCH", seed + 2201)
    t_tr2, _ = make_noise_task("TRAP_PURE_NOISE", seed + 2202)
    for t_obj, noisy in ((make_stream_task(f"h1_{seed}_{idx}", d[0][0], d[0][1], seed + idx * 31), True),
                         (t_tr1, True),
                         (make_stream_task(f"h1_{seed}_{idx+2}", d[1][0], d[1][1], seed + (idx + 2) * 31), True),
                         (t_tr2, True),
                         (make_stream_task(f"h1_{seed}_{idx+4}", d[0][0], d[0][1], seed + (idx + 4) * 31), True)):
        add("P2_TRAPS", t_obj, noisy)
    for fam in ("UNSEEN_COEFF_NOISY", "NOISY_MULT_UNIF", "UNSEEN_COEFF_ZEROS", "NOISY_MULT_GAUSS", "UNSEEN_COEFF_NOISY"):
        t, _ = make_noise_task(fam, seed + 3000 + idx * 47)
        add("P3_NOISY", t, True)
    for fam, fn in (("B1", fn_B_B1), ("B2", fn_B_B2), ("BG1", fn_B_BG1), ("BN7", fn_B_BN7), ("BN10", fn_B_BN10)):
        add("P4_SHIFT_B", make_stream_task(f"h1_{seed}_{idx}", fam, fn, seed + idx * 41, shifted=True))
    for i, (fam, fn) in enumerate((("F1", fn_A_F1), ("B1", fn_B_B1), ("G1", fn_A_G1),
                                   ("BG1", fn_B_BG1), ("N8", fn_A_N8), ("BN10", fn_B_BN10))):
        add("P5_SIMULTANEOUS", make_stream_task(f"h1_{seed}_{idx}", fam, fn, seed + 5000 + i, shifted=True))
    for i, fam in enumerate(("NOISY_MULT_UNIF", "NOISY_MULT_UNIF", "NOISY_MULT_UNIF")):
        add("P6_GRADUAL", make_stream_task(f"h1_{seed}_{idx}", "F1", fn_A_F1, seed + 6000 + i, shifted=True))
    for i, fam in enumerate(("SPARSE_OUTLIER_MULT", "UNSEEN_COEFF_OUTLIER")):
        t, _ = make_noise_task(fam, seed + 7000 + i)
        add("P7_SURPRISE", t, True)
    for fam, fn in (("N12", fn_A_N12), ("N8", fn_A_N8), ("F1", fn_A_F1)):
        add("P8_RETURN", make_stream_task(f"h1_{seed}_{idx}", fam, fn, seed + 8000 + idx, shifted=True))
    return steps


def solve_exact(view, pool, lg):
    return solve_peel_exact(view, pool, lg) or solve_add_resid_exact(view, pool, lg)


def solve_noise(view, pool, lg):
    r = solve_noise_robust_unified(view, pool, DEFAULT_BOUNDS, lg)
    return r[0] if r is not None else None


def run(seed, controller):
    steps = build_stream(seed)
    pool, _ = build_promoted_pools_ab(seed + 11)
    total_ops = 0
    solved = 0
    per = {}
    mode = "EXACT"
    clean_streak = 0
    noisy_streak = 0
    for st in steps:
        view = st["task"].strip_hidden()
        lg = ComputeLedger()
        prog = None
        if controller == "STATIC_NOISE":
            prog = solve_noise(view, pool, lg)
        elif controller == "STATIC_EXACT":
            prog = solve_exact(view, pool, lg)
        elif controller == "V3_INSTEP":
            if mode == "EXACT":
                prog = solve_exact(view, pool, lg)
                if prog is None:
                    prog = solve_noise(view, pool, lg)
                    noisy_streak += 1
                    clean_streak = 0
                    if noisy_streak >= 1:
                        mode = "NOISE"
                else:
                    clean_streak += 1
                    noisy_streak = 0
            else:
                prog = solve_noise(view, pool, lg)
                # de-escalate only after 2 consecutive exact-capable steps:
                # try exact cheaply first on the next step via mode memory
                mode = "EXACT" if noisy_streak == 0 else "NOISE"
                # a clean exact hit is detected by a cheap exact try next step
                noisy_streak = 0
        else:
            raise ValueError(controller)
        ok = bool(prog is not None and all(eval_alg_program(prog, x) == y for x, y in st["task"].hidden_eval))
        solved += int(ok)
        total_ops += lg.ops
        r = per.setdefault(st["phase"], {"n": 0, "solved": 0, "ops": 0})
        r["n"] += 1; r["solved"] += int(ok); r["ops"] += lg.ops
    n = len(steps)
    return {"controller": controller, "seed": seed, "n": n, "solved": solved,
            "solve_rate": solved / n, "ops": total_ops,
            "mean_ops": total_ops / n,
            "efficiency": solved / n - 0.08 * (total_ops / n / 10000.0),
            "per_phase": {k: {"solve": v["solved"] / v["n"], "ops": v["ops"] / v["n"]}
                          for k, v in per.items()}}
