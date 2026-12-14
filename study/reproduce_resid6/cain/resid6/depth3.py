"""RESID-6: depth-3 composition over the P2 basis, invoked only on static failure.

Static = exact -> noise-robust (the RESID-3 STATIC_NOISE arm).
On failure, search products of three P2 terms (P2 = products of two declared terms).
Every candidate is verified on the visible examples; evaluation counts are charged.
No pool inheritance: the lifted terms are used to answer the current task only.
"""
from __future__ import annotations

from cain.resid2.core import (DECLARED_BASIS, ComputeLedger, eval_alg_program,
                              eval_term_raw, multiply_terms, prog_of_term)
from cain.resid2.noise_residual import build_promoted_pools_ab
from cain.resid3.static_gap import build_stream, solve_exact, solve_noise

EFF_COST = 0.08  # same efficiency convention as RESID-2/RESID-3


def build_p2() -> list:
    seen = {}
    for i, t1 in enumerate(DECLARED_BASIS):
        for j in range(i, len(DECLARED_BASIS)):
            t = multiply_terms(t1, DECLARED_BASIS[j], round_id=2)
            seen.setdefault(t.factors, t)
    return list(seen.values())


def depth3_search(view, p2, lg: ComputeLedger, max_verify: int = 20000):
    """First visible-consistent product of 3 P2 terms, or None. Charges every eval."""
    vis = view.visible
    verified = 0
    for x0, y0 in vis:
        if y0 == 0:
            continue
        vals = [eval_term_raw(t, x0) for t in p2]
        lg.charge_eval(len(p2))
        by: dict[int, list[int]] = {}
        for i, v in enumerate(vals):
            if v:
                by.setdefault(v, []).append(i)
        for i, p in enumerate(vals):
            if p == 0 or y0 % p:
                continue
            q = y0 // p
            # depth-2 over P2
            for j in by.get(q, ()):
                if j < i:
                    continue
                verified += 1
                if verified > max_verify:
                    return None
                prog = {"kind": "prod", "a": prog_of_term(p2[i]), "b": prog_of_term(p2[j])}
                ok = True
                for x, y in vis:
                    lg.charge_eval(2)
                    if eval_term_raw(p2[i], x) * eval_term_raw(p2[j], x) != y:
                        ok = False
                        break
                if ok:
                    return prog
            # depth-3 over P2
            for ri, r in enumerate(vals):
                lg.charge_eval(1)
                if r == 0 or q % r:
                    continue
                s = q // r
                for k in by.get(s, ()):
                    verified += 1
                    if verified > max_verify:
                        return None
                    prog = {"kind": "prod", "a": prog_of_term(p2[i]),
                            "b": {"kind": "prod", "a": prog_of_term(p2[ri]),
                                  "b": prog_of_term(p2[k])}}
                    ok = True
                    for x, y in vis:
                        lg.charge_eval(3)
                        if eval_alg_program(prog, x) != y:
                            ok = False
                            break
                    if ok:
                        return prog
    return None


def run_seed(seed: int, arm: str, p2=None):
    if p2 is None:
        p2 = build_p2()
    steps = build_stream(seed)
    pool, _ = build_promoted_pools_ab(seed + 11)
    pool = list(pool)
    rows = []
    for st in steps:
        task = st["task"]
        view = task.strip_hidden()
        lg = ComputeLedger()
        prog = solve_exact(view, pool, lg)
        if prog is None:
            prog = solve_noise(view, pool, lg)
        lifted = False
        if prog is None and arm == "DEPTH3":
            prog = depth3_search(view, p2, lg)
            lifted = prog is not None
        ok = bool(prog is not None and all(eval_alg_program(prog, x) == y for x, y in task.hidden_eval))
        rows.append({"seed": seed, "phase": st["phase"], "family": task.family,
                     "solved": ok, "lifted": lifted, "ops": lg.ops})
    n = len(rows)
    solve = sum(r["solved"] for r in rows) / n
    ops = sum(r["ops"] for r in rows) / n
    return {"seed": seed, "arm": arm, "n": n, "solve": solve, "ops": ops,
            "efficiency": solve - EFF_COST * (ops / 10000.0), "rows": rows}
