"""Objective B (Layers 2, 3, 6) — Noise-Robust Residual Invention Beyond
Exact Divisibility and Fixed Coefficient Grids.

Explores general models of the form:
    y(x) = sum_i c_i * u_i(x) + r(x)
and multiplicative noisy models:
    y(x) = u(x) * v(x) + r(x)
where every accepted decomposition carries an explicit, auditable ResidualCertificate.

Novel mechanisms implemented & compared:
  1. Exact Quotient & Residual Peeling (EXACT_RESID1 predecessor baseline).
  2. Exact GCD / 3x3 Determinant-Annihilation Affine Discovery (arbitrary integer
     coefficients c1, c2 with ZERO coefficient grid!).
  3. Bounded-L1 Robust Rounded-Quotient Residual Peeling (2-anchor + trimmed L1 +
     median ratio, immune to bounded noise and sparse wild outliers).
  4. Jacobian-Normalized 3x3 Determinant-Annihilation + Theil-Sen Integer Regression
     (recovers unseen composite residual v = a*b AND arbitrary unseen c1, c2 under
     bounded noise AND sparse outliers, with exact noise-unit Jacobian bound).
  5. Automatic Exact-vs-Approximate Model Selector (NOISE_ROBUST_UNIFIED) using
     dev-calibrated, preregistration-frozen bounds (abs_bound, rel_l1_bound,
     min_inlier_frac, int_round_tol) — ZERO tolerance gaming, tested against
     adversarial systematic-mismatch traps for strict soundness (H3).
"""
from __future__ import annotations

import bisect
import math
import random
import statistics as st
from dataclasses import dataclass
from typing import Any, Callable

from cain.resid2.core import (
    BASE_FUNCS,
    DECLARED_BASIS,
    ComputeLedger,
    ProtectedTaskView,
    ResidualCertificate,
    Task,
    Term,
    eval_alg_program,
    eval_term_charged,
    eval_term_raw,
    gen_list_shifted,
    gen_list_standard,
    gen_list_with_zeros,
    multiply_terms,
    prog_of_term,
)
from cain.resid2.regime_intelligence import (
    fn_A_F1,
    fn_A_F2,
    fn_A_F3,
    fn_A_G1,
    fn_A_G2,
    fn_A_H12,
    fn_A_N8,
    fn_A_N12,
    fn_B_B1,
    fn_B_B2,
    fn_B_B3,
    fn_B_BG1,
    fn_B_BG2,
    fn_B_BN10,
    quotient_factor_exact,
    solve_add_resid_exact,
    solve_peel_exact,
)


# ---------------------------------------------------------------------------
# 1. Calibrated Bounds Container (Calibrated on Dev-Only, Frozen in Prereg)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibratedNoiseBounds:
    """Dev-calibrated acceptance bounds for approximate residual certification."""
    max_inlier_abs_resid: float = 8.0      # max allowed |r_k| on inliers
    max_rel_l1_error: float = 0.002        # max allowed inlier L1 / median(|y|)
    min_inlier_frac: float = 0.80          # >= 80% visible points must be inliers (tolerates 1-2 sparse outliers)
    max_int_round_gap: float = 0.06        # Theil-Sen float coeff must lie within 0.06 of an integer!
    min_exact_scale: float = 20.0          # minimum |y| median scale to permit approximate mode

    def to_dict(self) -> dict[str, float]:
        return {
            "max_inlier_abs_resid": self.max_inlier_abs_resid,
            "max_rel_l1_error": self.max_rel_l1_error,
            "min_inlier_frac": self.min_inlier_frac,
            "max_int_round_gap": self.max_int_round_gap,
            "min_exact_scale": self.min_exact_scale,
        }


DEFAULT_BOUNDS = CalibratedNoiseBounds()


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def certify_residual_fit(
    ys: list[int],
    preds: list[int],
    complexity: int,
    bounds: CalibratedNoiseBounds,
    ops_spent: int,
    ledger: ComputeLedger,
) -> ResidualCertificate | None:
    """Certify exact, bounded-noise, or sparse-outlier fit; reject systematic mismatch."""
    n = len(ys)
    if n == 0:
        return None
    ledger.charge_val(n)
    abs_res = [abs(y - p) for y, p in zip(ys, preds)]
    max_r = max(abs_res)
    med_r = _median([float(r) for r in abs_res])
    y_scale = max(1.0, _median([float(abs(y)) for y in ys]))

    # Mode 1: Exact structural match
    if max_r == 0:
        return ResidualCertificate(
            model_mode="exact",
            complexity=complexity,
            inlier_count=n,
            total_visible=n,
            max_inlier_abs_resid=0.0,
            median_abs_resid=0.0,
            rel_l1_error=0.0,
            calibrated_abs_bound=0.0,
            calibrated_rel_bound=0.0,
            confidence=1.0,
            ops_spent=ops_spent,
        )

    # Approximate modes require non-trivial target scale so tiny targets aren't tolerance-gamed
    if y_scale < bounds.min_exact_scale:
        return None

    inliers = [r for r in abs_res if r <= bounds.max_inlier_abs_resid]
    inlier_frac = len(inliers) / n
    if inlier_frac < bounds.min_inlier_frac:
        return None

    mean_inlier_l1 = sum(inliers) / len(inliers)
    rel_l1 = mean_inlier_l1 / y_scale
    if rel_l1 > bounds.max_rel_l1_error:
        return None

    # Anti-systematic-mismatch check: inlier residuals must not be systematically one-sided
    # with large magnitude (if >=8 inliers all share the exact same non-zero sign and med_r > 2, reject!)
    signed_inliers = [y - p for y, p, r in zip(ys, preds, abs_res) if r <= bounds.max_inlier_abs_resid and r > 0]
    if len(signed_inliers) >= 6:
        pos = sum(1 for r in signed_inliers if r > 0)
        neg = len(signed_inliers) - pos
        if (pos == 0 or neg == 0) and med_r > 2.5:
            return None

    mode = "bounded_noise" if len(inliers) == n else "sparse_outlier"
    conf = max(0.5, min(0.995, inlier_frac * (1.0 - rel_l1 / max(1e-9, bounds.max_rel_l1_error) * 0.25)))
    return ResidualCertificate(
        model_mode=mode,
        complexity=complexity,
        inlier_count=len(inliers),
        total_visible=n,
        max_inlier_abs_resid=float(max(inliers)),
        median_abs_resid=float(med_r),
        rel_l1_error=float(rel_l1),
        calibrated_abs_bound=bounds.max_inlier_abs_resid,
        calibrated_rel_bound=bounds.max_rel_l1_error,
        confidence=conf,
        ops_spent=ops_spent,
    )


# ---------------------------------------------------------------------------
# 2. Mechanism B1 — Robust Bounded-L1 Rounded-Quotient Residual Peeling
# ---------------------------------------------------------------------------

def solve_robust_mult_peel(
    view: ProtectedTaskView,
    pool: list[Term],
    bounds: CalibratedNoiseBounds,
    ledger: ComputeLedger,
    max_divisors: int = 8,
) -> tuple[dict[str, Any], ResidualCertificate] | None:
    """Noise- and sparse-outlier-tolerant multiplicative residual peeling.

    For y_k = u(x_k) * (a(x_k) * b(x_k)) + eps_k:
      1. Computes integer rounded quotient r_k = round(y_k / u_k) across points with |u_k| >= 20.
      2. Filters candidate divisors by checking whether |y_k - u_k * r_k| <= max_inlier_abs_resid
         on >= min_inlier_frac of points (which holds tightly for true high-weight divisors!).
      3. Runs 2-anchor sorted-bisect bounded quotient lookup on r_k over pool so a sparse
         outlier on anchor 0 cannot break discovery.
      4. Certifies full u * a * b via ResidualCertificate.
    """
    vis = view.visible
    m = len(vis)
    ys = [y for _, y in vis]
    # Pre-evaluate pool on all visible points (honestly charged once!)
    p_vals = [[eval_term_charged(t, xk, ledger) for xk, _ in vis] for t in pool]

    # Candidate divisors: promoted composites + higher-weight terms ranked by weight desc
    cand_divs: list[tuple[int, float, int, list[int | None]]] = []
    for idx, t in enumerate(pool):
        if t.weight < 2:
            continue
        uv = p_vals[idx]
        valid_pts = 0
        inlier_pts = 0
        r_hats: list[int | None] = []
        tot_err = 0.0
        for k in range(m):
            uk = uv[k]
            yk = ys[k]
            if abs(uk) < 10:
                r_hats.append(None)
                continue
            valid_pts += 1
            ledger.charge_arith(2)
            rk = int(round(yk / uk))
            err = abs(yk - uk * rk)
            r_hats.append(rk)
            if err <= bounds.max_inlier_abs_resid:
                inlier_pts += 1
                tot_err += err
        if valid_pts >= max(5, int(0.6 * m)) and (inlier_pts / valid_pts) >= bounds.min_inlier_frac:
            # Skip constant quotient 0 or +-1
            nz = [r for r in r_hats if r is not None]
            if len(set(nz)) <= 1:
                continue
            cand_divs.append((t.weight, tot_err / max(1, inlier_pts), idx, r_hats))

    cand_divs.sort(key=lambda item: (-item[0], item[1]))

    for _, _, d_idx, r_hats in cand_divs[:max_divisors]:
        div_t = pool[d_idx]
        uv = p_vals[d_idx]
        # Try 2 distinct anchors (immune to 1 sparse outlier!)
        good_anchors = [k for k in range(m) if r_hats[k] is not None and r_hats[k] != 0 and abs(uv[k]) >= 10]
        for a_pos in good_anchors[:2]:
            r0 = r_hats[a_pos]
            assert r0 is not None
            # Allowed rounding slack in r0 given abs noise bound
            r_slack = max(1, int(math.ceil(bounds.max_inlier_abs_resid / max(1, abs(uv[a_pos])))))
            # Build sorted value table on anchor a_pos for O(|P| log |P|) bisect lookup
            sorted_vals = sorted((p_vals[j][a_pos], j) for j in range(len(pool)) if p_vals[j][a_pos] != 0)
            keys_only = [v for v, _ in sorted_vals]
            ledger.charge_lookup(len(sorted_vals))

            seen_pairs: set[tuple[int, int]] = set()
            for i in range(len(pool)):
                vi = p_vals[i][a_pos]
                if vi == 0:
                    continue
                lo_target = (r0 - r_slack) / vi
                hi_target = (r0 + r_slack) / vi
                if lo_target > hi_target:
                    lo_target, hi_target = hi_target, lo_target
                lo_i = bisect.bisect_left(keys_only, math.floor(lo_target))
                hi_i = bisect.bisect_right(keys_only, math.ceil(hi_target))
                ledger.charge_lookup(2)
                for pos in range(lo_i, min(hi_i, len(sorted_vals))):
                    _, j = sorted_vals[pos]
                    a, b = (i, j) if i <= j else (j, i)
                    if (a, b) in seen_pairs:
                        continue
                    seen_pairs.add((a, b))
                    # Evaluate full u * a * b across all visible points
                    preds = []
                    for k in range(m):
                        ledger.charge_arith(2)
                        preds.append(uv[k] * p_vals[a][k] * p_vals[b][k])
                    cert = certify_residual_fit(ys, preds, div_t.weight + pool[a].weight + pool[b].weight, bounds, ledger.ops, ledger)
                    if cert is not None:
                        rt = multiply_terms(pool[a], pool[b])
                        prog = {
                            "kind": "peel",
                            "divisor": prog_of_term(div_t),
                            "residual": {"kind": "prod", "a": prog_of_term(pool[a]), "b": prog_of_term(pool[b]), "key": rt.key},
                            "key": multiply_terms(div_t, rt).key,
                        }
                        return prog, cert
    return None


# ---------------------------------------------------------------------------
# 3. Mechanism B2 — 3x3 Jacobian-Normalized Determinant Annihilation &
#    Theil-Sen Integer Coefficient Recovery (ZERO Coefficient Grid!)
# ---------------------------------------------------------------------------

def _theil_sen_2d_int(
    u: list[int],
    v: list[int],
    y: list[int],
    ledger: ComputeLedger,
) -> tuple[int, int, float] | None:
    """Robust 2D integer (c1, c2) estimator via median over invertible 2x2 Cramer pairs.

    Immune to sparse outliers and completely free of any coefficient grid!
    Returns (c1_int, c2_int, max_round_gap).
    """
    m = len(y)
    c1_ests: list[float] = []
    c2_ests: list[float] = []
    # Sample up to 15 well-spaced pairs for O(1) cost
    pairs = [(i, j) for i in range(min(m, 6)) for j in range(i + 1, min(m, 7))]
    for i, j in pairs:
        ledger.charge_arith(3)
        det = u[i] * v[j] - u[j] * v[i]
        if det == 0:
            continue
        c1_ests.append((y[i] * v[j] - y[j] * v[i]) / det)
        c2_ests.append((u[i] * y[j] - u[j] * y[i]) / det)
    if len(c1_ests) < 3:
        return None
    mc1 = _median(c1_ests)
    mc2 = _median(c2_ests)
    ic1 = int(round(mc1))
    ic2 = int(round(mc2))
    if ic1 == 0 or ic2 == 0:
        return None
    gap = max(abs(mc1 - ic1), abs(mc2 - ic2))
    return ic1, ic2, gap


def solve_affine_det_annihilation(
    view: ProtectedTaskView,
    pool: list[Term],
    bounds: CalibratedNoiseBounds,
    ledger: ComputeLedger,
    exact_only: bool = False,
) -> tuple[dict[str, Any], ResidualCertificate] | None:
    """Novel Mechanism B2: 3x3 Jacobian-Normalized Determinant Annihilation.

    Solves y(x) = c1 * u(x) + c2 * (a(x) * b(x)) + eps(x) for COMPLETELY ARBITRARY
    UNBOUNDED integer coefficients c1, c2 (ZERO grid!) and UNSEEN composite residual
    v = a * b, under exact, bounded-noise, OR sparse-outlier conditions.

    Key invariant:
      For any triple (p, q, s), det([u, v, y]) = alpha_p*v_p + alpha_q*v_q + alpha_s*v_s
      vanishes identically for ALL (c1, c2). Under bounded noise |eps| <= B:
        |det([u, v, y])| / (|u_q*v_s - u_s*v_q| + |u_s*v_p - u_p*v_s| + |u_p*v_q - u_q*v_p|) <= B.
    Using 2 disjoint triples guarantees survival even with a wild sparse outlier!
    """
    vis = view.visible
    m = len(vis)
    if m < 6:
        return None
    ys = [y for _, y in vis]
    # Pre-evaluate pool once on all visible points (honestly charged!)
    p_vals = [[eval_term_charged(t, xk, ledger) for xk, _ in vis] for t in pool]
    promoted_idxs = sorted([i for i, t in enumerate(pool) if t.round_id > 0], key=lambda i: (-pool[i].weight, pool[i].key))
    if not promoted_idxs:
        return None

    # Restrict pair search for unseen residual v = a*b to non-ratio basis terms (27 terms -> 378 pairs!)
    # Ratios a//b are rarely smooth integer factors; including all 27 polynomial basis terms covers
    # every (f_i * f_j)^2 and mixed weight-4 residual at tiny op cost (~378 pairs per promoted u)!
    poly_idxs = [i for i, t in enumerate(pool) if t.round_id == 0 and "//" not in t.key]
    triples = [(0, 1, 2), (3, 4, 5)]
    det_tol = 0.0 if exact_only else (bounds.max_inlier_abs_resid * 1.25)

    for u_idx in promoted_idxs:
        uv = p_vals[u_idx]
        # Precompute 3-vector alpha = (u_q*y_s - u_s*y_q, u_s*y_p - u_p*y_s, u_p*y_q - u_q*y_p) for each triple
        triple_alphas = []
        for p, q, s in triples:
            ledger.charge_arith(6)
            ap = uv[q] * ys[s] - uv[s] * ys[q]
            aq = uv[s] * ys[p] - uv[p] * ys[s]
            as_ = uv[p] * ys[q] - uv[q] * ys[p]
            triple_alphas.append((p, q, s, ap, aq, as_))

        for idx_a_pos, i in enumerate(poly_idxs):
            ai = p_vals[i]
            for j in poly_idxs[idx_a_pos:]:
                aj = p_vals[j]
                # Fast 3-multiply Jacobian-normalized determinant screen on 2 disjoint triples!
                passed_screen = False
                for p, q, s, ap, aq, as_ in triple_alphas:
                    vp = ai[p] * aj[p]
                    vq = ai[q] * aj[q]
                    vs = ai[s] * aj[s]
                    ledger.charge_arith(4)
                    det3 = abs(ap * vp + aq * vq + as_ * vs)
                    if det3 == 0:
                        passed_screen = True
                        break
                    if exact_only:
                        continue
                    jac = abs(uv[q] * vs - uv[s] * vq) + abs(uv[s] * vp - uv[p] * vs) + abs(uv[p] * vq - uv[q] * vp)
                    if jac > 0 and (det3 / jac) <= det_tol:
                        passed_screen = True
                        break
                if not passed_screen:
                    continue

                # Candidate survived determinant screen! Recover arbitrary integer (c1, c2) via Theil-Sen
                vv = [ai[k] * aj[k] for k in range(m)]
                ledger.charge_arith(m)
                est = _theil_sen_2d_int(uv, vv, ys, ledger)
                if est is None:
                    continue
                c1, c2, gap = est
                if exact_only and gap > 1e-9:
                    continue
                if not exact_only and gap > bounds.max_int_round_gap:
                    continue

                preds = [c1 * uv[k] + c2 * vv[k] for k in range(m)]
                ledger.charge_arith(2 * m)
                cert = certify_residual_fit(
                    ys, preds, pool[u_idx].weight + pool[i].weight + pool[j].weight,
                    CalibratedNoiseBounds(0.0, 0.0, 1.0, 0.0, 0.0) if exact_only else bounds,
                    ledger.ops, ledger,
                )
                if cert is not None:
                    rt = multiply_terms(pool[i], pool[j])
                    prog = {
                        "kind": "add_resid",
                        "c1": c1,
                        "base": prog_of_term(pool[u_idx]),
                        "c2": c2,
                        "residual": {"kind": "prod", "a": prog_of_term(pool[i]), "b": prog_of_term(pool[j]), "key": rt.key},
                    }
                    return prog, cert
    return None


def solve_fixed_grid_approx(
    view: ProtectedTaskView,
    pool: list[Term],
    bounds: CalibratedNoiseBounds,
    ledger: ComputeLedger,
) -> tuple[dict[str, Any], ResidualCertificate] | None:
    """Baseline: fixed {+-1, +-2} grid with approximate tolerance (cannot discover c=7 or c=-11)."""
    vis = view.visible
    m = len(vis)
    ys = [y for _, y in vis]
    p_vals = [[eval_term_charged(t, xk, ledger) for xk, _ in vis] for t in pool]
    promoted_idxs = [i for i, t in enumerate(pool) if t.round_id > 0]
    poly_idxs = [i for i, t in enumerate(pool) if t.round_id == 0 and "//" not in t.key]
    for u_idx in promoted_idxs:
        uv = p_vals[u_idx]
        for c1 in (1, -1, 2, -2):
            for c2 in (1, -1, 2, -2):
                for idx_a, i in enumerate(poly_idxs):
                    ai = p_vals[i]
                    for j in poly_idxs[idx_a:]:
                        aj = p_vals[j]
                        # Quick check on point 0 and 1
                        ledger.charge_arith(4)
                        if abs(ys[0] - (c1 * uv[0] + c2 * ai[0] * aj[0])) > bounds.max_inlier_abs_resid and abs(ys[1] - (c1 * uv[1] + c2 * ai[1] * aj[1])) > bounds.max_inlier_abs_resid:
                            continue
                        preds = [c1 * uv[k] + c2 * ai[k] * aj[k] for k in range(m)]
                        ledger.charge_arith(2 * m)
                        cert = certify_residual_fit(ys, preds, pool[u_idx].weight + pool[i].weight + pool[j].weight, bounds, ledger.ops, ledger)
                        if cert is not None:
                            rt = multiply_terms(pool[i], pool[j])
                            return {
                                "kind": "add_resid", "c1": c1, "base": prog_of_term(pool[u_idx]),
                                "c2": c2, "residual": {"kind": "prod", "a": prog_of_term(pool[i]), "b": prog_of_term(pool[j]), "key": rt.key},
                            }, cert
    return None


def solve_noise_robust_unified(
    view: ProtectedTaskView,
    pool: list[Term],
    bounds: CalibratedNoiseBounds,
    ledger: ComputeLedger,
) -> tuple[dict[str, Any], ResidualCertificate] | None:
    """Automatic Exact-vs-Approximate Model Selector (Objective B primary engine).

    Stage 1: Exact 1-step quotient & exact residual peeling (lowest complexity, 0 residual).
    Stage 2: Exact GCD / 3x3 determinant-annihilation affine discovery (unbounded exact c1, c2).
    Stage 3: Bounded-L1 robust rounded-quotient peeling (noisy multiplicative & outliers).
    Stage 4: Jacobian-normalized 3x3 determinant annihilation + Theil-Sen (noisy unbounded c1, c2 + outliers).
    """
    ys = [y for _, y in view.visible]
    # Stage 1: Exact multiplicative peel
    p1 = solve_peel_exact(view, pool, ledger)
    if p1 is not None:
        preds = [eval_alg_program(p1, xk) for xk, _ in view.visible]
        cert = certify_residual_fit(ys, preds, 4, CalibratedNoiseBounds(0, 0, 1.0, 0, 0), ledger.ops, ledger)
        if cert is not None:
            return p1, cert

    # Stage 2: Exact unbounded-coefficient affine discovery
    r2 = solve_affine_det_annihilation(view, pool, bounds, ledger, exact_only=True)
    if r2 is not None:
        return r2

    # Stage 3: Noise- and outlier-robust multiplicative peeling
    r3 = solve_robust_mult_peel(view, pool, bounds, ledger)
    if r3 is not None:
        return r3

    # Stage 4: Noise- and outlier-robust unbounded-coefficient affine discovery
    r4 = solve_affine_det_annihilation(view, pool, bounds, ledger, exact_only=False)
    if r4 is not None:
        return r4

    return None


def solve_nonrec_noise_cm(
    view: ProtectedTaskView,
    basis: list[Term],
    bounds: CalibratedNoiseBounds,
    ledger: ComputeLedger,
    op_budget: int,
    seed: int,
) -> tuple[dict[str, Any], ResidualCertificate] | None:
    """Compute-matched nonrecursive baseline: random depth-4 products / linear pairs over BASE57."""
    rng = random.Random(seed)
    vis = view.visible
    ys = [y for _, y in vis]
    n = len(basis)
    while ledger.ops < op_budget:
        i1, i2, i3, i4 = rng.randrange(n), rng.randrange(n), rng.randrange(n), rng.randrange(n)
        c1 = rng.randint(-12, 12) or 1
        c2 = rng.randint(-12, 12) or 1
        preds = []
        for xk, _ in vis:
            v1 = eval_term_charged(basis[i1], xk, ledger) * eval_term_charged(basis[i2], xk, ledger)
            v2 = eval_term_charged(basis[i3], xk, ledger) * eval_term_charged(basis[i4], xk, ledger)
            ledger.charge_arith(2)
            preds.append(c1 * v1 + c2 * v2)
            if ledger.ops >= op_budget:
                break
        if len(preds) == len(ys):
            cert = certify_residual_fit(ys, preds, 8, bounds, ledger.ops, ledger)
            if cert is not None:
                return {
                    "kind": "add_resid", "c1": c1,
                    "base": {"kind": "prod", "a": prog_of_term(basis[i1]), "b": prog_of_term(basis[i2]), "key": multiply_terms(basis[i1], basis[i2]).key},
                    "c2": c2,
                    "residual": {"kind": "prod", "a": prog_of_term(basis[i3]), "b": prog_of_term(basis[i4]), "key": multiply_terms(basis[i3], basis[i4]).key},
                }, cert
    return None


# ---------------------------------------------------------------------------
# 4. Objective B Task Suite & Evaluation Harness
# ---------------------------------------------------------------------------

def build_promoted_pools_ab(dev_seed: int) -> tuple[list[Term], list[Term]]:
    """Build honest Gen-2 promoted pools for Lineage A and Lineage B from clean dev tasks."""
    def _mk(fns, off):
        lg = ComputeLedger()
        pool = list(DECLARED_BASIS)
        keys = {t.key for t in pool}
        for r_idx, layer in enumerate(fns, start=1):
            new_terms = []
            for j, fn in enumerate(layer):
                rng = random.Random(dev_seed + off + r_idx * 100 + j * 17)
                vis = [(x, fn(x)) for x in (gen_list_standard(rng) for _ in range(8))]
                val = [(x, fn(x)) for x in (gen_list_standard(rng) for _ in range(8))]
                for ct, _ in quotient_factor_exact(vis, pool, lg, collect_all=True):
                    if ct.key not in keys and all(eval_term_raw(ct, xk) == yk for xk, yk in val):
                        new_terms.append(Term(ct.factors, round_id=r_idx))
                        keys.add(ct.key)
                        break
            pool = pool + new_terms
        return pool

    pool_a = _mk([[fn_A_F1, fn_A_F2, fn_A_F3], [fn_A_G1, fn_A_G2]], 10)
    pool_b = _mk([[fn_B_B1, fn_B_B2, fn_B_B3], [fn_B_BG1, fn_B_BG2]], 500)
    return pool_a, pool_b


def make_noise_task(family: str, seed: int) -> tuple[Task, Callable[[list[int]], int]]:
    """Generate clean true_fn + noisy/outlier/adversarial visible examples + clean OOD hidden_eval."""
    rng = random.Random(seed)
    c1_pool = [-13, -11, -7, -5, -3, 3, 5, 7, 11, 13]
    c2_pool = [-11, -9, -7, -5, -3, 3, 5, 7, 9, 11]
    c1 = rng.choice(c1_pool)
    c2 = rng.choice(c2_pool)

    is_trap = family.startswith("TRAP_")
    xgen = gen_list_with_zeros if family == "UNSEEN_COEFF_ZEROS" else gen_list_standard

    if family == "NOISY_MULT_UNIF":
        true_fn = fn_A_N12
        noise_fn = lambda r: r.randint(-3, 3)
    elif family == "NOISY_MULT_GAUSS":
        true_fn = fn_A_N12
        noise_fn = lambda r: max(-6, min(6, int(round(r.gauss(0.0, 2.0)))))
    elif family == "SPARSE_OUTLIER_MULT":
        true_fn = fn_A_N12
        noise_fn = lambda r: r.randint(-2, 2)
    elif family == "UNSEEN_COEFF_EXACT":
        true_fn = lambda x, _c1=c1, _c2=c2: _c1 * fn_A_F1(x) + _c2 * ((BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x)) ** 2)
        noise_fn = lambda r: 0
    elif family == "UNSEEN_COEFF_NOISY":
        true_fn = lambda x, _c1=c1, _c2=c2: _c1 * fn_A_G1(x) + _c2 * ((BASE_FUNCS["max"](x) * BASE_FUNCS["range"](x)) ** 2)
        noise_fn = lambda r: r.randint(-4, 4)
    elif family == "UNSEEN_COEFF_ZEROS":
        true_fn = lambda x, _c1=c1, _c2=c2: _c1 * fn_A_F1(x) + _c2 * ((BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x)) ** 2)
        noise_fn = lambda r: r.randint(-2, 2)
    elif family == "UNSEEN_COEFF_OUTLIER":
        true_fn = lambda x, _c1=c1, _c2=c2: _c1 * fn_A_G1(x) + _c2 * ((BASE_FUNCS["max"](x) * BASE_FUNCS["range"](x)) ** 2)
        noise_fn = lambda r: r.randint(-2, 2)
    elif family == "UNSEEN_GEN_B_NOISY":
        true_fn = lambda x, _c1=c1, _c2=c2: _c1 * fn_B_B1(x) + _c2 * ((BASE_FUNCS["max"](x) * BASE_FUNCS["sum_sq"](x)) ** 2)
        noise_fn = lambda r: r.randint(-3, 3)
    elif family == "TRAP_SYSTEMATIC_MISMATCH":
        true_fn = lambda x: fn_A_F1(x) + 45 * sum(1 for v in x if v % 2 == 0) + 37 * x[0]
        noise_fn = lambda r: 0
    elif family == "TRAP_PURE_NOISE":
        true_fn = lambda x: sum((i + 1) * ((v * 31) % 17) for i, v in enumerate(x)) + 97
        noise_fn = lambda r: r.randint(-50, 50)
    elif family == "TRAP_SCALE_BIAS":
        true_fn = lambda x: 3 * fn_A_F1(x) + 5 * ((BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x)) ** 2) + 250 * sum(((-1) ** i) * v for i, v in enumerate(x))
        noise_fn = lambda r: 0
    else:
        raise ValueError(family)

    vis = []
    for k in range(10):
        x = xgen(rng)
        y = true_fn(x) + noise_fn(rng)
        if family in ("SPARSE_OUTLIER_MULT", "UNSEEN_COEFF_OUTLIER") and k == 0:
            y += rng.choice((-5000, 5000))  # wild sparse outlier right on anchor 0!
        vis.append((x, y))

    # Clean, distribution-shifted hidden_eval tests TRUE structural recovery (NOT noise memorization!)
    hid = [(x, true_fn(x)) for x in (gen_list_shifted(rng) for _ in range(16))]
    return Task(
        task_id=f"B_{family}_{seed}",
        family=family,
        domain="algebraic_noisy",
        visible=vis,
        hidden_eval=hid,
        meta={"c1": c1, "c2": c2, "is_trap": is_trap},
    ), true_fn


def run_objective_b(
    seeds: list[int],
    dev_seed: int,
    bounds: CalibratedNoiseBounds = DEFAULT_BOUNDS,
    export_tasks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pool_a, pool_b = build_promoted_pools_ab(dev_seed)
    families = (
        ("NOISY_MULT_UNIF", "A"),
        ("NOISY_MULT_GAUSS", "A"),
        ("SPARSE_OUTLIER_MULT", "A"),
        ("UNSEEN_COEFF_EXACT", "A"),
        ("UNSEEN_COEFF_NOISY", "A"),
        ("UNSEEN_COEFF_ZEROS", "A"),
        ("UNSEEN_COEFF_OUTLIER", "A"),
        ("UNSEEN_GEN_B_NOISY", "B"),
        ("TRAP_SYSTEMATIC_MISMATCH", "A"),
        ("TRAP_PURE_NOISE", "A"),
        ("TRAP_SCALE_BIAS", "A"),
    )

    rows: list[dict[str, Any]] = []
    for fam, lin in families:
        pool = pool_a if lin == "A" else pool_b
        is_trap = fam.startswith("TRAP_")
        for s_idx, s in enumerate(seeds):
            task, _ = make_noise_task(fam, s + hash(fam) % 100000 if False else s + families.index((fam, lin)) * 1009)
            if export_tasks is not None:
                export_tasks[task.task_id] = {
                    "visible": task.visible, "hidden_eval": task.hidden_eval,
                    "family": fam, "is_trap": is_trap,
                }
            view = task.strip_hidden()

            # Arm 1: EXACT_RESID1 (exact peel + exact {-2,-1,1,2} add_resid)
            lg1 = ComputeLedger()
            p1 = solve_peel_exact(view, pool, lg1) or solve_add_resid_exact(view, pool, lg1)
            ok1 = p1 is not None and all(eval_alg_program(p1, xk) == yk for xk, yk in task.hidden_eval)
            fp1 = p1 is not None and not ok1
            rows.append({
                "task_id": task.task_id, "family": fam, "seed": s, "arm": "EXACT_RESID1",
                "is_trap": is_trap, "accepted": p1 is not None, "solved": ok1, "fp": fp1,
                "ops": lg1.ops, "program": p1, "certificate": None,
            })

            # Arm 2: FIXED_GRID_APPROX (approx tolerance but fixed {-2,-1,1,2} grid)
            lg2 = ComputeLedger()
            r2 = solve_fixed_grid_approx(view, pool, bounds, lg2)
            p2, c2 = (r2[0], r2[1].to_dict()) if r2 else (None, None)
            ok2 = p2 is not None and all(eval_alg_program(p2, xk) == yk for xk, yk in task.hidden_eval)
            fp2 = p2 is not None and not ok2
            rows.append({
                "task_id": task.task_id, "family": fam, "seed": s, "arm": "FIXED_GRID_APPROX",
                "is_trap": is_trap, "accepted": p2 is not None, "solved": ok2, "fp": fp2,
                "ops": lg2.ops, "program": p2, "certificate": c2,
            })

            # Arm 3: NOISE_ROBUST_UNIFIED (our new Objective B architecture!)
            lg3 = ComputeLedger()
            r3 = solve_noise_robust_unified(view, pool, bounds, lg3)
            p3, c3 = (r3[0], r3[1].to_dict()) if r3 else (None, None)
            # STRICT structural evaluation: program must match CLEAN SHIFTED hidden_eval EXACTLY!
            ok3 = p3 is not None and all(eval_alg_program(p3, xk) == yk for xk, yk in task.hidden_eval)
            fp3 = p3 is not None and not ok3
            rows.append({
                "task_id": task.task_id, "family": fam, "seed": s, "arm": "NOISE_ROBUST_UNIFIED",
                "is_trap": is_trap, "accepted": p3 is not None, "solved": ok3, "fp": fp3,
                "ops": lg3.ops, "program": p3, "certificate": c3,
            })

            # Arm 4: NONREC_NOISE_CM (compute-matched nonrecursive baseline at 2x NOISE_ROBUST_UNIFIED ops)
            if not is_trap:
                lg4 = ComputeLedger()
                r4 = solve_nonrec_noise_cm(view, DECLARED_BASIS, bounds, lg4, op_budget=max(2000, lg3.ops * 2), seed=s + 77)
                p4, c4 = (r4[0], r4[1].to_dict()) if r4 else (None, None)
                ok4 = p4 is not None and all(eval_alg_program(p4, xk) == yk for xk, yk in task.hidden_eval)
                fp4 = p4 is not None and not ok4
                rows.append({
                    "task_id": task.task_id, "family": fam, "seed": s, "arm": "NONREC_NOISE_CM_2X",
                    "is_trap": is_trap, "accepted": p4 is not None, "solved": ok4, "fp": fp4,
                    "ops": lg4.ops, "program": p4, "certificate": c4,
                })

    summary: dict[str, Any] = {}
    for fam, _ in families:
        for arm in ("EXACT_RESID1", "FIXED_GRID_APPROX", "NOISE_ROBUST_UNIFIED", "NONREC_NOISE_CM_2X"):
            lst = [r for r in rows if r["family"] == fam and r["arm"] == arm]
            if not lst:
                continue
            summary[f"{fam}|{arm}"] = {
                "n": len(lst),
                "solved": sum(1 for r in lst if r["solved"]),
                "solve_rate": round(sum(1 for r in lst if r["solved"]) / len(lst), 4),
                "accepted": sum(1 for r in lst if r["accepted"]),
                "fp": sum(1 for r in lst if r["fp"]),
                "mean_ops": round(st.mean(r["ops"] for r in lst), 1),
            }
    return {"bounds": bounds.to_dict(), "rows": rows, "summary": summary}
