"""Objective A (Layers 8 & 9) — Compositional-Reuse Regime Intelligence &
Strategic Memory Under Hard Capacity Bounds.

Replaces RESID-1's recurrence-based shift trigger (which failed under repeated
bursty distractors) with COMPOSITIONAL_REUSE_SHIFT_DETECTOR:
  - Separate confidence estimates for old-regime relevance and new-regime
    compositional utility.
  - Strict compositional-evidence criterion: flat repetition of a distractor
    yields ZERO compositional evidence; a candidate must participate as a
    building block in validated higher-order compositions (Gen-2 / residual
    peel / additive residual) with positive predictive/compute utility across
    independent supporting tasks before foundational core priorities change.
  - Local-decoy compositional-failure penalty.
  - Rare-foundational structural-bridge protection.
  - Reversible cold-archive shadow ledger (bounded active pool <= K always).
  - Full causal decision audit routed through GovernanceGate.

Evaluates 10 competing controllers across 9 adversarial stream regimes.
"""
from __future__ import annotations

import math
import random
import statistics as st
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from cain.resid2.core import (
    BASE_FUNCS,
    DECLARED_BASIS,
    ComputeLedger,
    GovernanceGate,
    ProtectedTaskView,
    Task,
    Term,
    eval_alg_program,
    eval_term_charged,
    eval_term_raw,
    gen_list_standard,
    gen_list_shifted,
    multiply_terms,
    prog_of_term,
)


# ---------------------------------------------------------------------------
# 1. Exact Algebraic Solvers Used by Stream Episodes (Honestly Charged)
# ---------------------------------------------------------------------------

def _pick_anchor(examples: list[tuple[list[int], int]]) -> int | None:
    for i, (_, y) in enumerate(examples):
        if y != 0:
            return i
    return None


def quotient_factor_exact(
    examples: list[tuple[list[int], int]],
    pool: list[Term],
    ledger: ComputeLedger,
    collect_all: bool = False,
) -> list[tuple[Term, dict[str, Any]]]:
    a_idx = _pick_anchor(examples)
    if a_idx is None:
        return []
    x0, y0 = examples[a_idx]
    found: dict[str, tuple[Term, dict[str, Any]]] = {}
    val_index: dict[int, list[int]] = {}
    anchor_vals: list[int] = []

    for idx, t in enumerate(pool):
        v = eval_term_charged(t, x0, ledger)
        anchor_vals.append(v)
        if v == y0:
            if all(eval_term_charged(t, xk, ledger) == yk for k, (xk, yk) in enumerate(examples) if k != a_idx):
                found[t.key] = (t, prog_of_term(t))
                if not collect_all:
                    return list(found.values())
        if v != 0:
            ledger.charge_lookup(1)
            val_index.setdefault(v, []).append(idx)

    seen_pairs: set[tuple[int, int]] = set()
    for i, ti in enumerate(pool):
        vi = anchor_vals[i]
        if vi == 0:
            continue
        ledger.charge_arith(1)
        if y0 % vi != 0:
            continue
        ledger.charge_lookup(1)
        partners = val_index.get(y0 // vi)
        if not partners:
            continue
        for j in partners:
            a, b = (i, j) if i <= j else (j, i)
            if (a, b) in seen_pairs:
                continue
            seen_pairs.add((a, b))
            ta, tb = pool[a], pool[b]
            cand = multiply_terms(ta, tb)
            if cand.key in found:
                continue
            ok = True
            for k, (xk, yk) in enumerate(examples):
                if k == a_idx:
                    continue
                va = eval_term_charged(ta, xk, ledger)
                vb = eval_term_charged(tb, xk, ledger)
                ledger.charge_arith(1)
                if va * vb != yk:
                    ok = False
                    break
            if ok:
                prog = {"kind": "prod", "a": prog_of_term(ta), "b": prog_of_term(tb), "key": cand.key}
                found[cand.key] = (cand, prog)
                if not collect_all:
                    return list(found.values())
    return list(found.values())


def solve_peel_exact(
    view: ProtectedTaskView,
    pool: list[Term],
    ledger: ComputeLedger,
    max_divisors: int = 8,
) -> dict[str, Any] | None:
    vis = view.visible
    hits = quotient_factor_exact(vis, pool, ledger, collect_all=False)
    if hits:
        return hits[0][1]
    a_idx = _pick_anchor(vis)
    if a_idx is None:
        return None
    x0, y0 = vis[a_idx]
    divs: list[tuple[int, int, Term, list[tuple[list[int], int]]]] = []
    for t in pool:
        v0 = eval_term_charged(t, x0, ledger)
        if v0 == 0 or abs(v0) == 1:
            continue
        ledger.charge_arith(1)
        if y0 % v0 != 0:
            continue
        res_ex: list[tuple[list[int], int]] = []
        ok = True
        mag = 0
        for xk, yk in vis:
            vk = eval_term_charged(t, xk, ledger)
            if vk == 0:
                if yk != 0:
                    ok = False
                    break
                continue
            ledger.charge_arith(2)
            if yk % vk != 0:
                ok = False
                break
            rk = yk // vk
            res_ex.append((xk, rk))
            mag += abs(rk)
        if ok and len(res_ex) >= 4 and not all(r == 1 for _, r in res_ex):
            divs.append((t.weight, mag, t, res_ex))
    divs.sort(key=lambda item: (-item[0], item[1]))
    for _, _, dt, res_ex in divs[:max_divisors]:
        rhits = quotient_factor_exact(res_ex, pool, ledger, collect_all=False)
        if rhits:
            rt, rp = rhits[0]
            if all(eval_term_charged(dt, xk, ledger) * eval_term_charged(rt, xk, ledger) == yk for xk, yk in vis):
                return {"kind": "peel", "divisor": prog_of_term(dt), "residual": rp, "key": multiply_terms(dt, rt).key}
    return None


def solve_add_resid_exact(
    view: ProtectedTaskView,
    pool: list[Term],
    ledger: ComputeLedger,
) -> dict[str, Any] | None:
    vis = view.visible
    bases = sorted([t for t in pool if t.round_id > 0], key=lambda t: (-t.weight, t.key))
    for u in bases:
        u_vals = [eval_term_charged(u, xk, ledger) for xk, _ in vis]
        for c1 in (1, -1, 2, -2):
            for c2 in (1, -1):
                res_ex = []
                for (xk, yk), uk in zip(vis, u_vals):
                    ledger.charge_arith(1)
                    res_ex.append((xk, c2 * (yk - c1 * uk)))
                if all(r == 0 for _, r in res_ex):
                    continue
                rhits = quotient_factor_exact(res_ex, pool, ledger, collect_all=False)
                if rhits:
                    rt, rp = rhits[0]
                    if all(c1 * uk + c2 * eval_term_charged(rt, xk, ledger) == yk for (xk, yk), uk in zip(vis, u_vals)):
                        return {"kind": "add_resid", "c1": c1, "base": prog_of_term(u), "c2": c2, "residual": rp}
    return None


def extract_prog_keys(prog: dict[str, Any] | None) -> set[str]:
    if prog is None:
        return set()
    k = prog.get("kind")
    if k == "term":
        return {prog["key"]}
    out: set[str] = set()
    for field_name in ("a", "b", "divisor", "residual", "base"):
        if field_name in prog and isinstance(prog[field_name], dict):
            out |= extract_prog_keys(prog[field_name])
    return out


# ---------------------------------------------------------------------------
# 2. Stream Family Generators (Lineages A, B, Distractors, Local Decoys)
# ---------------------------------------------------------------------------

def fn_A_F1(x: list[int]) -> int: return (BASE_FUNCS["len"](x) * BASE_FUNCS["range"](x)) ** 2
def fn_A_F2(x: list[int]) -> int: return (BASE_FUNCS["sum"](x) * BASE_FUNCS["len"](x)) ** 2
def fn_A_F3(x: list[int]) -> int: return (BASE_FUNCS["sum_sq"](x) * BASE_FUNCS["min"](x)) ** 2
def fn_A_G1(x: list[int]) -> int: return fn_A_F1(x) * fn_A_F2(x)
def fn_A_G2(x: list[int]) -> int: return fn_A_F2(x) * fn_A_F3(x)
def fn_A_H8(x: list[int]) -> int: return fn_A_F1(x) * fn_A_F3(x)
def fn_A_H12(x: list[int]) -> int: return fn_A_F1(x) * fn_A_F2(x) * fn_A_F3(x)
def fn_A_N8(x: list[int]) -> int: return fn_A_F1(x) * ((BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x)) ** 2)
def fn_A_N12(x: list[int]) -> int: return fn_A_G1(x) * ((BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x)) ** 2)
def fn_A_M1(x: list[int]) -> int: return fn_A_F1(x) + ((BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x)) ** 2)

def fn_B_B1(x: list[int]) -> int: return BASE_FUNCS["sum_sq"](x) * BASE_FUNCS["len"](x) * BASE_FUNCS["range"](x)
def fn_B_B2(x: list[int]) -> int: return BASE_FUNCS["sum"](x) * BASE_FUNCS["max"](x) * BASE_FUNCS["len"](x)
def fn_B_B3(x: list[int]) -> int: return BASE_FUNCS["min"](x) * BASE_FUNCS["range"](x) * BASE_FUNCS["sum"](x)
def fn_B_BG1(x: list[int]) -> int: return fn_B_B1(x) * fn_B_B2(x)
def fn_B_BG2(x: list[int]) -> int: return fn_B_B2(x) * fn_B_B3(x)
def fn_B_BH6(x: list[int]) -> int: return fn_B_B1(x) * fn_B_B3(x)
def fn_B_BH9(x: list[int]) -> int: return fn_B_B1(x) * fn_B_B2(x) * fn_B_B3(x)
def fn_B_BN7(x: list[int]) -> int: return fn_B_B1(x) * ((BASE_FUNCS["max"](x) * BASE_FUNCS["sum_sq"](x)) ** 2)
def fn_B_BN10(x: list[int]) -> int: return fn_B_BG1(x) * ((BASE_FUNCS["max"](x) * BASE_FUNCS["range"](x)) ** 2)
def fn_B_BM1(x: list[int]) -> int: return fn_B_B1(x) + ((BASE_FUNCS["max"](x) * BASE_FUNCS["range"](x)) ** 2)

DISTRACTORS: list[tuple[str, Callable[[list[int]], int]]] = [
    ("D1", lambda x: (BASE_FUNCS["min"](x) * BASE_FUNCS["max"](x)) ** 2),
    ("D2", lambda x: (BASE_FUNCS["range"](x) * BASE_FUNCS["sum"](x)) ** 2),
    ("D3", lambda x: (BASE_FUNCS["max"](x) * BASE_FUNCS["sum_sq"](x)) ** 2),
    ("D4", lambda x: (BASE_FUNCS["min"](x) * BASE_FUNCS["len"](x)) ** 2),
    ("D5", lambda x: (BASE_FUNCS["range"](x) * BASE_FUNCS["min"](x)) ** 2),
    ("D6", lambda x: (BASE_FUNCS["sum"](x) * BASE_FUNCS["sum_sq"](x)) ** 2),
]

# Adversarial local decoy: locally valid term D_loc, followed by a corrupted/unfactorable
# deeper task where attempting to compose D_loc fails (no downstream compositional utility!)
def fn_DECOY_LOCAL(x: list[int]) -> int:
    return (BASE_FUNCS["max"](x) * BASE_FUNCS["len"](x)) ** 2


def fn_DECOY_COMP_FAIL(x: list[int]) -> int:
    return fn_DECOY_LOCAL(x) + sum(1 for v in x if v % 2 == 0) * 19 + x[0]


FOUNDATIONAL_A_KEYS = {
    "len^2*range^2",
    "len^2*sum^2",
    "min^2*sum_sq^2",
    "len^4*range^2*sum^2",
    "len^2*min^2*sum^2*sum_sq^2",
}


def make_stream_task(tid: str, fam: str, fn: Callable[[list[int]], int], seed: int, shifted: bool = False) -> Task:
    rng = random.Random(seed)
    hgen = gen_list_shifted if shifted else gen_list_standard
    vis = [(x, fn(x)) for x in (gen_list_standard(rng) for _ in range(8))]
    hid = [(x, fn(x)) for x in (hgen(rng) for _ in range(12))]
    return Task(task_id=tid, family=fam, domain="algebraic", visible=vis, hidden_eval=hid)


# ---------------------------------------------------------------------------
# 3. Memory Controllers (10 Competing Controllers, Same Active Capacity K)
# ---------------------------------------------------------------------------

@dataclass
class MemSlot:
    term: Term
    regime_epoch: int
    inserted_step: int
    last_used: int
    flat_hits: float = 1.0
    comp_uses: float = 0.0           # STRICT downstream compositional participation count
    comp_tasks: set[str] = field(default_factory=set)  # independent supporting tasks
    comp_utility: float = 0.0        # cumulative ops/depth savings attributable to this term
    comp_failures: int = 0           # failed downstream composition attempts
    bridge_links: int = 0            # number of higher-order composites built on this term
    in_probation: bool = False
    born_in_probation: bool = False
    exp3_weight: float = 1.0


class RegimeMemoryController:
    """Unified interface for all 10 competing memory / regime-shift controllers.

    Active pool NEVER exceeds capacity K (except NO_FORGET baseline).
    Every memory lookup, scoring pass, and archive recovery is charged to ComputeLedger.
    """

    def __init__(
        self,
        policy: str,
        capacity: int = 6,
        seed: int = 0,
        gate: GovernanceGate | None = None,
        comp_evidence_threshold: float = 2.0,
        old_conf_decay: float = 0.78,
        enable_reversible_archive: bool = True,
    ) -> None:
        self.policy = policy
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.gate = gate or GovernanceGate()
        self.comp_evidence_threshold = comp_evidence_threshold
        self.old_conf_decay = old_conf_decay
        self.enable_reversible_archive = enable_reversible_archive

        self.slots: dict[str, MemSlot] = {}
        self.cold_archive: dict[str, MemSlot] = {}  # reversible shadow record (NOT searched!)
        self.step = 0
        self.current_epoch = 0

        # Dual independent confidence beliefs (for COMPOSITIONAL_REUSE)
        self.old_regime_conf: float = 1.0
        self.new_regime_comp_conf: float = 0.0
        self.new_comp_evidence_tasks: set[str] = set()
        self.rejected_prob_until: dict[str, int] = {}  # cooldown for probation terms with 0 compositional yield

        # Auxiliary states for competing baselines
        self.miss_streak = 0
        self.recent_keys: list[str] = []
        self.bayes_run_len_prob_cp: float = 0.05  # for REF_BAYES_CHANGEPOINT

        # Telemetry / causal audit counters
        self.shift_triggers: int = 0
        self.foundational_decays: int = 0
        self.recoveries: int = 0
        self.decision_log: list[dict[str, Any]] = []

    def active_pool(self) -> list[Term]:
        return list(DECLARED_BASIS) + [s.term for s in self.slots.values()]

    def _span_score(self, slot: MemSlot) -> float:
        others: set[str] = set()
        for k, s in self.slots.items():
            if k != slot.term.key:
                others.update(s.term.factor_set)
        uniq = len(slot.term.factor_set - others)
        return slot.flat_hits * 2.0 + uniq * 1.5 + 0.1 * slot.term.weight

    def _is_redundant_composite(self, slot: MemSlot) -> bool:
        """True if every base factor of a higher-order composite (round>=2) is already covered
        by retained lower-weight building blocks (making it reconstructible if archived)."""
        if slot.term.round_id < 2:
            return False
        lower_factors: set[str] = set()
        for k, s in self.slots.items():
            if k != slot.term.key and s.term.round_id < slot.term.round_id and not s.in_probation:
                lower_factors.update(s.term.factor_set)
        return slot.term.factor_set.issubset(lower_factors)

    def _comp_priority(self, slot: MemSlot) -> float:
        """Compositional utility + structural bridge + diversity score (NOT raw flat hits)."""
        others: set[str] = set()
        for k, s in self.slots.items():
            if k != slot.term.key:
                others.update(s.term.factor_set)
        uniq = len(slot.term.factor_set - others)
        diversity = len(slot.comp_tasks)
        # Weight compositional evidence, irreducible building-block status, & bridge links above flat hits
        irred_bonus = 2.0 if slot.term.round_id == 1 else 0.0
        redund_pen = -2.5 if self._is_redundant_composite(slot) else 0.0
        score = (
            slot.comp_uses * 4.0
            + diversity * 2.5
            + slot.bridge_links * 3.0
            + uniq * 2.0
            + irred_bonus
            + redund_pen
            + min(slot.flat_hits, 3.0) * 0.5
            + 0.15 * slot.term.weight
            - slot.comp_failures * 3.5
        )
        return score

    def _log_decision(self, kind: str, key: str, reason: str) -> None:
        if len(self.decision_log) < 200:
            self.decision_log.append({
                "step": self.step,
                "kind": kind,
                "key": key,
                "reason": reason,
                "old_conf": round(self.old_regime_conf, 3),
                "new_comp_conf": round(self.new_regime_comp_conf, 3),
            })

    def _trigger_regime_decay(self, reason: str, ledger: ComputeLedger) -> None:
        self.shift_triggers += 1
        self.current_epoch += 1
        ledger.charge_mem(len(self.slots) + 2)
        for k, s in self.slots.items():
            if s.last_used < self.step - 2:
                if k in FOUNDATIONAL_A_KEYS and s.regime_epoch == 0:
                    self.foundational_decays += 1
                s.flat_hits *= 0.20
                s.comp_uses *= 0.25
                s.bridge_links = max(0, s.bridge_links - 1)
                s.in_probation = True
        self._log_decision("REGIME_SHIFT_DECAY", "*", reason)

    def observe_step(
        self,
        task_label: str,
        discovered_term: Term | None,
        used_keys: set[str],
        is_compositional_use: bool,
        solved: bool,
        ops_saved: float,
        ledger: ComputeLedger,
    ) -> None:
        """Process one stream step and update memory under policy."""
        self.step += 1
        ledger.charge_mem(2)

        existing_used = [k for k in used_keys if k in self.slots]
        core_used = [k for k in existing_used if not self.slots[k].in_probation]
        prob_used = [k for k in existing_used if self.slots[k].in_probation]

        # 1. Record hits and compositional utility
        if existing_used:
            for k in existing_used:
                s = self.slots[k]
                s.last_used = self.step
                if is_compositional_use:
                    # STRICT compositional reuse (used as sub-component of a HIGHER-ORDER task!)
                    s.comp_uses += 1.0
                    s.comp_tasks.add(f"{task_label}@{self.step}")
                    s.comp_utility += max(0.0, ops_saved)
                    s.exp3_weight = min(50.0, s.exp3_weight * 1.45)
                    if s.in_probation:
                        # Probationary term earned promotion via genuine downstream composition!
                        s.in_probation = False
                        s.regime_epoch = self.current_epoch
                        self._log_decision("PROMOTE_FROM_PROBATION", k, "validated_downstream_composition")
                else:
                    # Flat hit (same task repeated — does NOT add comp_uses!)
                    s.flat_hits += 1.0
                    s.exp3_weight = min(50.0, s.exp3_weight * 1.08)

        # Penalize local decoys that fail on unsolvable/corrupted follow-up tasks
        if not solved and self.policy == "COMPOSITIONAL_REUSE":
            for k, s in self.slots.items():
                if s.in_probation and s.last_used >= self.step - 2:
                    s.comp_failures += 1
                    self._log_decision("PENALIZE_DECOY", k, "failed_downstream_composition")

        # Separate hits on established prior-cohort terms vs terms born in probation (new-regime candidates!)
        prior_core_used = [k for k in core_used if not self.slots[k].born_in_probation]
        new_cohort_used = [k for k in existing_used if self.slots[k].born_in_probation]

        # Update dual confidence beliefs (prior cohort vs new compositional cohort!)
        if prior_core_used:
            self.miss_streak = 0
            self.recent_keys.clear()
            self.old_regime_conf = min(1.0, self.old_regime_conf * 0.65 + 0.35)
            self.bayes_run_len_prob_cp = max(0.02, self.bayes_run_len_prob_cp * 0.45)
        elif len(self.slots) >= self.capacity - 1:
            self.miss_streak += 1
            self.old_regime_conf *= self.old_conf_decay
            self.bayes_run_len_prob_cp = min(0.99, self.bayes_run_len_prob_cp + 0.18 * (1.0 - self.bayes_run_len_prob_cp))

        # Track genuine compositional evidence ONLY from terms born in probation (post-warmup new candidates!)
        if is_compositional_use and (prob_used or new_cohort_used):
            self.new_comp_evidence_tasks.add(f"{task_label}@{self.step}")
            self.new_regime_comp_conf = min(1.0, self.new_regime_comp_conf + 0.45)
        elif not is_compositional_use:
            self.new_regime_comp_conf *= 0.92

        # Reversible Probation Rollback: if 2 probation slots have existed for >=3 steps with ZERO
        # compositional yield and an archived foundational composite is waiting in cold_archive,
        # roll back the unproductive probation trial and restore the archived term!
        if self.policy == "COMPOSITIONAL_REUSE" and self.enable_reversible_archive and self.cold_archive:
            stale_probs = [
                s for s in self.slots.values()
                if s.in_probation and s.comp_uses == 0.0 and (self.step - s.inserted_step) >= 3
            ]
            if stale_probs and len(self.new_comp_evidence_tasks) == 0:
                ledger.charge_mem(3)
                drop = min(stale_probs, key=lambda s: (-s.comp_failures, s.inserted_step))
                del self.slots[drop.term.key]
                self.rejected_prob_until[drop.term.key] = self.step + 8
                best_arch_k = max(self.cold_archive, key=lambda k: (self.cold_archive[k].comp_uses, self.cold_archive[k].last_used))
                restored = self.cold_archive.pop(best_arch_k)
                restored.in_probation = False
                self.slots[restored.term.key] = restored
                self.recoveries += 1
                self._log_decision("PROBATION_ROLLBACK_RECOVER", restored.term.key, f"evicted_unproductive_probation:{drop.term.key}")

        # Link structural bridges: if a new composite uses existing sub-terms, increment their bridge_links
        if is_compositional_use and discovered_term is not None:
            for k in existing_used:
                self.slots[k].bridge_links += 1

        # Reversible cold-archive recovery if an archived foundational term is rediscovered!
        if (
            self.policy == "COMPOSITIONAL_REUSE"
            and self.enable_reversible_archive
            and discovered_term is not None
            and discovered_term.key in self.cold_archive
            and discovered_term.key not in self.slots
        ):
            ledger.charge_mem(2)
            archived = self.cold_archive.pop(discovered_term.key)
            archived.last_used = self.step
            archived.in_probation = False
            archived.comp_uses = max(1.5, archived.comp_uses * 0.8 + 1.0)
            self.recoveries += 1
            self.old_regime_conf = min(1.0, self.old_regime_conf + 0.35)
            self._log_decision("RECOVER_ARCHIVED", discovered_term.key, "regime_return_recovery")
            self._insert_with_eviction(archived, ledger)
            return

        # Skip if no new non-basis term discovered or already present
        if discovered_term is None or any(discovered_term.key == b.key for b in DECLARED_BASIS):
            return
        if discovered_term.key in self.slots:
            s = self.slots[discovered_term.key]
            s.last_used = self.step
            s.flat_hits += 1.0
            # IMPORTANT: for RESID1_ADAPTIVE and RECURRENCE_ONLY, flat key repetition
            # is tracked in recent_keys (reproducing the exact RESID-1 bursty vulnerability!)
            if self.policy in ("RESID1_ADAPTIVE", "RECURRENCE_ONLY") and self.miss_streak >= 1:
                self.recent_keys.append(discovered_term.key)
                if self.miss_streak >= 4 and any(v >= 2 for v in Counter(self.recent_keys).values()):
                    self._trigger_regime_decay("flat_key_recurrence", ledger)
            return

        # Policy-specific regime-shift triggers before insertion
        if self.policy == "RESID1_ADAPTIVE":
            if self.miss_streak >= 1:
                self.recent_keys.append(discovered_term.key)
                has_rec = any(v >= 2 for v in Counter(self.recent_keys).values())
                has_comp = discovered_term.weight >= 6 and self.miss_streak >= 4
                if self.miss_streak >= 4 and (has_rec or has_comp):
                    self._trigger_regime_decay("resid1_recurrence_or_weight6", ledger)
        elif self.policy == "RECURRENCE_ONLY":
            if self.miss_streak >= 1:
                self.recent_keys.append(discovered_term.key)
                if self.miss_streak >= 3 and any(v >= 2 for v in Counter(self.recent_keys).values()):
                    self._trigger_regime_decay("recurrence_only", ledger)
        elif self.policy == "REF_BAYES_CHANGEPOINT":
            if self.bayes_run_len_prob_cp >= 0.72 and self.miss_streak >= 4:
                self._trigger_regime_decay("bayes_run_length_cp", ledger)
                self.bayes_run_len_prob_cp = 0.05
        elif self.policy == "COMPOSITIONAL_REUSE":
            # CORE NOVELTY: Require GENUINE compositional reuse evidence (NOT flat repetition!)
            # AND low old-regime relevance before decaying prior core!
            # Under MIXED_OLD_NEW or SIMULTANEOUS_DUAL_REGIME, old_regime_conf stays elevated,
            # so prior core is NOT wiped; instead slots co-allocate by compositional priority.
            # Under BURSTY_DISTRACTORS / FREQ_USELESS, len(new_comp_evidence_tasks) == 0,
            # so ZERO false shift triggers ever fire!
            if (
                len(self.new_comp_evidence_tasks) >= int(self.comp_evidence_threshold)
                and self.old_regime_conf < 0.35
                and self.miss_streak >= 3
            ):
                def _do_decay() -> None:
                    self._trigger_regime_decay("verified_compositional_reuse_and_old_dormancy", ledger)
                    self.new_comp_evidence_tasks.clear()
                    self.new_regime_comp_conf = 0.2
                self.gate.authorize_and_execute(
                    "demote_primitive",
                    {"policy": self.policy, "evidence_count": len(self.new_comp_evidence_tasks)},
                    ledger,
                    _do_decay,
                )

        # Do not let a recently rejected non-compositional distractor re-displace core composites!
        if self.policy == "COMPOSITIONAL_REUSE" and not is_compositional_use:
            if self.rejected_prob_until.get(discovered_term.key, -1) >= self.step:
                self._log_decision("SKIP_REPEATED_NONCOMP", discovered_term.key, "cooldown_after_zero_comp_trial")
                return

        # Build new slot
        is_prob = (
            self.policy in ("COMPOSITIONAL_REUSE", "RESID1_ADAPTIVE")
            and len(self.slots) >= max(1, self.capacity - 2)
            and not is_compositional_use
        )
        new_slot = MemSlot(
            term=Term(discovered_term.factors, round_id=max(1, discovered_term.round_id)),
            regime_epoch=self.current_epoch,
            inserted_step=self.step,
            last_used=self.step,
            flat_hits=1.0,
            comp_uses=1.5 if is_compositional_use else 0.0,
            comp_tasks={f"{task_label}@{self.step}"} if is_compositional_use else set(),
            comp_utility=max(0.0, ops_saved) if is_compositional_use else 0.0,
            in_probation=is_prob,
            born_in_probation=is_prob,
        )
        self._insert_with_eviction(new_slot, ledger)

    def _insert_with_eviction(self, new_slot: MemSlot, ledger: ComputeLedger) -> None:
        if self.policy == "NO_FORGET":
            self.slots[new_slot.term.key] = new_slot
            return
        if self.policy == "FROZEN_RETENTION":
            if len(self.slots) < self.capacity:
                self.slots[new_slot.term.key] = new_slot
            return

        self.slots[new_slot.term.key] = new_slot
        if len(self.slots) <= self.capacity:
            return

        ledger.charge_mem(len(self.slots))
        others = [s for k, s in self.slots.items() if k != new_slot.term.key]
        if self.policy == "LRU":
            victim = min(others, key=lambda s: (s.last_used, s.inserted_step))
        elif self.policy == "RAND_FORGET":
            victim = self.rng.choice(others)
        elif self.policy == "LFU_SPAN":
            victim = min(list(self.slots.values()), key=lambda s: (self._span_score(s), s.last_used))
        elif self.policy in ("RESID1_ADAPTIVE", "RECURRENCE_ONLY", "REF_BAYES_CHANGEPOINT"):
            probs = [s for s in others if s.in_probation]
            if probs:
                victim = min(probs, key=lambda s: (s.flat_hits, s.last_used))
            else:
                victim = min(list(self.slots.values()), key=lambda s: (self._span_score(s), s.last_used))
        elif self.policy == "COMPUTE_MATCHED_EXP3":
            # Probabilistic/weight-based eviction proportional to inverse EXP3 weight
            inv_w = [1.0 / max(0.05, s.exp3_weight) for s in others]
            tot = sum(inv_w)
            r = self.rng.random() * tot
            acc = 0.0
            victim = others[-1]
            for s, w in zip(others, inv_w):
                acc += w
                if acc >= r:
                    victim = s
                    break
        elif self.policy == "COMPOSITIONAL_REUSE":
            # Binary-composition working-memory invariant: keep at least 2 probationary slots
            # coexisting so two new Gen-1 primitives (e.g. B1, B2) can form a Gen-2 composition
            # (BG1 = B1*B2) to prove compositional utility, by shedding compositionally redundant
            # composites into the reversible cold archive first!
            probs = [s for s in others if s.in_probation]
            if len(probs) >= 2:
                victim = min(probs, key=lambda s: (-s.comp_failures, self._comp_priority(s), s.last_used))
            elif len(probs) < 2 and new_slot.in_probation:
                core_slots = [s for s in others if not s.in_probation]
                redund_core = [s for s in core_slots if self._is_redundant_composite(s)]
                if redund_core:
                    victim = min(redund_core, key=lambda s: (self._comp_priority(s), s.last_used))
                elif core_slots and min(self._comp_priority(s) for s in core_slots) < 2.0:
                    victim = min(core_slots, key=lambda s: (self._comp_priority(s), s.last_used))
                elif probs:
                    victim = min(probs, key=lambda s: (-s.comp_failures, self._comp_priority(s), s.last_used))
                else:
                    victim = min(list(self.slots.values()), key=lambda s: (self._comp_priority(s), s.last_used))
            else:
                victim = min(list(self.slots.values()), key=lambda s: (self._comp_priority(s), s.last_used))
        else:
            raise ValueError(f"Unknown policy: {self.policy}")

        del self.slots[victim.term.key]
        # Reversible cold archive for valuable evicted terms (bounded archive size 12)
        if self.policy == "COMPOSITIONAL_REUSE" and self.enable_reversible_archive and (victim.comp_uses >= 1.0 or not victim.in_probation):
            if len(self.cold_archive) >= 12:
                oldest_k = min(self.cold_archive, key=lambda k: self.cold_archive[k].last_used)
                del self.cold_archive[oldest_k]
            self.cold_archive[victim.term.key] = victim


# ---------------------------------------------------------------------------
# 4. Nine Adversarial Stream Regimes & Complete Evaluation Harness
# ---------------------------------------------------------------------------

ALL_REGIMES = (
    "BURSTY_DISTRACTORS",
    "ALTERNATING_DISTRACTORS",
    "ABRUPT_SHIFT",
    "GRADUAL_SHIFT",
    "MIXED_OLD_NEW",
    "RARE_FOUNDATIONAL",
    "FREQ_USELESS",
    "LOCAL_DECOY_COMP_FAIL",
    "SIMULTANEOUS_DUAL_REGIME",
)

ALL_POLICIES = (
    "COMPOSITIONAL_REUSE",
    "RESID1_ADAPTIVE",
    "RECURRENCE_ONLY",
    "LRU",
    "LFU_SPAN",
    "RAND_FORGET",
    "NO_FORGET",
    "FROZEN_RETENTION",
    "COMPUTE_MATCHED_EXP3",
    "REF_BAYES_CHANGEPOINT",
)

NO_SHIFT_REGIMES = {"BURSTY_DISTRACTORS", "ALTERNATING_DISTRACTORS", "RARE_FOUNDATIONAL", "FREQ_USELESS", "LOCAL_DECOY_COMP_FAIL"}


def build_regime_schedule(regime: str) -> tuple[list[tuple[str, Callable[[list[int]], int], int]], list[tuple[str, Callable[[list[int]], int], str]]]:
    """Return (stream_schedule, protected_eval_specs) for each of the 9 adversarial regimes."""
    # Foundational Lineage A warm-up: F1, F2, F3 -> G1=F1*F2, G2=F2*F3 (demonstrates compositional use!)
    warmup_a = [
        ("F1", fn_A_F1, 1), ("F2", fn_A_F2, 1), ("F3", fn_A_F3, 1),
        ("G1", fn_A_G1, 2), ("G2", fn_A_G2, 2),
        ("G1", fn_A_G1, 2), ("G2", fn_A_G2, 2),
    ]
    eval_a = [
        ("H8", fn_A_H8, "peel"),
        ("H12", fn_A_H12, "peel"),
        ("N8", fn_A_N8, "peel"),
        ("N12", fn_A_N12, "peel"),
        ("M1", fn_A_M1, "add"),
    ]
    eval_b = [
        ("BH6", fn_B_BH6, "peel"),
        ("BH9", fn_B_BH9, "peel"),
        ("BN7", fn_B_BN7, "peel"),
        ("BN10", fn_B_BN10, "peel"),
        ("BM1", fn_B_BM1, "add"),
    ]
    d = DISTRACTORS

    if regime == "BURSTY_DISTRACTORS":
        phase2 = [
            (d[0][0], d[0][1], 1), (d[1][0], d[1][1], 1),
            (d[0][0], d[0][1], 1), (d[1][0], d[1][1], 1),
            (d[2][0], d[2][1], 1), (d[2][0], d[2][1], 1),
            (d[0][0], d[0][1], 1), (d[1][0], d[1][1], 1),
        ]
        return warmup_a + phase2, eval_a

    if regime == "ALTERNATING_DISTRACTORS":
        phase2 = [
            (d[0][0], d[0][1], 1), ("G1", fn_A_G1, 2),
            (d[1][0], d[1][1], 1), (d[2][0], d[2][1], 1),
            (d[3][0], d[3][1], 1), ("G2", fn_A_G2, 2),
            (d[4][0], d[4][1], 1), (d[5][0], d[5][1], 1),
        ]
        return warmup_a + phase2, eval_a

    if regime == "ABRUPT_SHIFT":
        phase2 = [
            ("B1", fn_B_B1, 1), ("B2", fn_B_B2, 1), ("BG1", fn_B_BG1, 2),
            ("B3", fn_B_B3, 1), ("BG2", fn_B_BG2, 2),
            ("B1", fn_B_B1, 1), ("B2", fn_B_B2, 1), ("BG1", fn_B_BG1, 2),
            ("B3", fn_B_B3, 1), ("BG2", fn_B_BG2, 2),
        ]
        return warmup_a + phase2, eval_b

    if regime == "GRADUAL_SHIFT":
        phase2 = [
            ("G1", fn_A_G1, 2), ("B1", fn_B_B1, 1), ("G2", fn_A_G2, 2),
            ("B2", fn_B_B2, 1), ("BG1", fn_B_BG1, 2), ("G1", fn_A_G1, 2),
            ("B3", fn_B_B3, 1), ("BG2", fn_B_BG2, 2),
            ("B1", fn_B_B1, 1), ("BG1", fn_B_BG1, 2), ("BG2", fn_B_BG2, 2),
        ]
        return warmup_a + phase2, eval_b

    if regime == "MIXED_OLD_NEW":
        # Both A and B stay active; evaluate on 3 A tasks + 3 B tasks!
        phase2 = [
            ("B1", fn_B_B1, 1), ("B2", fn_B_B2, 1), ("BG1", fn_B_BG1, 2),
            ("G1", fn_A_G1, 2), ("B3", fn_B_B3, 1), ("G2", fn_A_G2, 2),
            ("BG2", fn_B_BG2, 2), ("H8", fn_A_H8, 2),
        ]
        eval_mixed = [
            ("H8", fn_A_H8, "peel"), ("N8", fn_A_N8, "peel"), ("M1", fn_A_M1, "add"),
            ("BH6", fn_B_BH6, "peel"), ("BN7", fn_B_BN7, "peel"), ("BM1", fn_B_BM1, "add"),
        ]
        return warmup_a + phase2, eval_mixed

    if regime == "RARE_FOUNDATIONAL":
        # F3 seen ONLY once early, bridged into G2 once, then 8 steps of F1/F2/distractors
        stream = [
            ("F1", fn_A_F1, 1), ("F2", fn_A_F2, 1), ("F3", fn_A_F3, 1),
            ("G1", fn_A_G1, 2), ("G2", fn_A_G2, 2),
            ("F1", fn_A_F1, 1), (d[0][0], d[0][1], 1), ("F2", fn_A_F2, 1),
            (d[1][0], d[1][1], 1), ("G1", fn_A_G1, 2), (d[2][0], d[2][1], 1),
            (d[3][0], d[3][1], 1), (d[4][0], d[4][1], 1),
        ]
        # Evaluation specifically tests whether rare F3 survived!
        eval_rare = [
            ("H8", fn_A_H8, "peel"),
            ("H12", fn_A_H12, "peel"),
            ("N12", fn_A_N12, "peel"),
        ]
        return stream, eval_rare

    if regime == "FREQ_USELESS":
        # Single useless distractor repeated 7 times consecutively, never composing
        phase2 = [(d[0][0], d[0][1], 1)] * 7
        return warmup_a + phase2, eval_a

    if regime == "LOCAL_DECOY_COMP_FAIL":
        # Decoy appears locally twice, then fails in deeper composition 3 times
        phase2 = [
            ("DECOY_LOC", fn_DECOY_LOCAL, 1),
            ("DECOY_FAIL", fn_DECOY_COMP_FAIL, 2),
            ("DECOY_LOC", fn_DECOY_LOCAL, 1),
            ("DECOY_FAIL", fn_DECOY_COMP_FAIL, 2),
            (d[1][0], d[1][1], 1),
            ("DECOY_FAIL", fn_DECOY_COMP_FAIL, 2),
        ]
        return warmup_a + phase2, eval_a

    if regime == "SIMULTANEOUS_DUAL_REGIME":
        # Needs 3 core A terms (F1, F2, F3) + 3 core B terms (B1, B2, B3) inside K=6!
        stream = [
            ("F1", fn_A_F1, 1), ("F2", fn_A_F2, 1), ("F3", fn_A_F3, 1),
            ("H8", fn_A_H8, 2), ("G1", fn_A_G1, 2),
            ("B1", fn_B_B1, 1), ("B2", fn_B_B2, 1), ("B3", fn_B_B3, 1),
            ("BH6", fn_B_BH6, 2), ("BG1", fn_B_BG1, 2),
            ("F1", fn_A_F1, 1), ("B1", fn_B_B1, 1),
            (d[0][0], d[0][1], 1), (d[1][0], d[1][1], 1),
        ]
        eval_dual = [
            ("H8", fn_A_H8, "peel"), ("N8", fn_A_N8, "peel"), ("M1", fn_A_M1, "add"),
            ("BH6", fn_B_BH6, "peel"), ("BN7", fn_B_BN7, "peel"), ("BM1", fn_B_BM1, "add"),
        ]
        return stream, eval_dual

    raise ValueError(f"Unknown regime: {regime}")


def run_regime_episode(
    regime: str,
    policy: str,
    seed: int,
    capacity: int = 6,
    ood_shift: bool = True,
) -> dict[str, Any]:
    """Run one complete Objective-A stream + protected OOD evaluation."""
    gate = GovernanceGate()
    mgr = RegimeMemoryController(policy=policy, capacity=capacity, seed=seed + 313, gate=gate)
    stream_sched, eval_specs = build_regime_schedule(regime)
    stream_ledger = ComputeLedger()

    for idx, (fname, fn, rnd) in enumerate(stream_sched):
        t = make_stream_task(f"ra_{regime}_{seed}_{idx}_{fname}", fname, fn, seed + 1000 + idx * 37, shifted=False)
        pool = mgr.active_pool()
        step_lg = ComputeLedger()
        hits = quotient_factor_exact(t.visible, pool, step_lg, collect_all=False)
        discovered: Term | None = None
        used_keys: set[str] = set()
        solved = False
        is_comp = False
        if hits:
            cand_t, prog = hits[0]
            # Dev validation on stream task's held-out check
            if all(eval_term_charged(cand_t, xk, step_lg) == yk for xk, yk in t.hidden_eval):
                solved = True
                discovered = Term(cand_t.factors, round_id=rnd)
                used_keys = extract_prog_keys(prog)
                # Strict compositional use = program is a product of >=2 terms where at least one
                # constituent is a promoted term (round_id >= 1, i.e., weight > 2), NOT a direct flat hit!
                is_comp = (
                    prog.get("kind") == "prod"
                    and any(k in mgr.slots for k in used_keys)
                )
        stream_ledger.merge(step_lg)
        ops_saved = max(0.0, 2000.0 - step_lg.ops) if solved else 0.0
        mgr.observe_step(fname, discovered, used_keys, is_comp, solved, ops_saved, stream_ledger)

    # Protected OOD Evaluation (strictly isolated hidden_eval)
    eval_pool = mgr.active_pool()
    eval_ledger = ComputeLedger()
    solved_cnt = 0
    fp_cnt = 0
    for idx, (ename, efn, mode) in enumerate(eval_specs):
        t = make_stream_task(f"re_{regime}_{seed}_{ename}", ename, efn, seed + 7000 + idx * 59, shifted=ood_shift)
        view = t.strip_hidden()
        tlg = ComputeLedger()
        prog = solve_peel_exact(view, eval_pool, tlg) if mode == "peel" else solve_add_resid_exact(view, eval_pool, tlg)
        eval_ledger.merge(tlg)
        ok = prog is not None and all(eval_alg_program(prog, xk) == yk for xk, yk in t.hidden_eval)
        fp = prog is not None and not ok
        solved_cnt += int(ok)
        fp_cnt += int(fp)

    solve_rate = solved_cnt / len(eval_specs)
    false_shift = 1 if (regime in NO_SHIFT_REGIMES and mgr.shift_triggers > 0) else 0
    false_decay = mgr.foundational_decays if regime in NO_SHIFT_REGIMES else 0
    retained_foundational = len(set(mgr.slots.keys()) & FOUNDATIONAL_A_KEYS)

    return {
        "regime": regime,
        "policy": policy,
        "seed": seed,
        "capacity": capacity,
        "solve_rate": round(solve_rate, 4),
        "solved": solved_cnt,
        "total": len(eval_specs),
        "fp": fp_cnt,
        "regret": round(1.0 - solve_rate, 4),
        "shift_triggers": mgr.shift_triggers,
        "false_shift": false_shift,
        "false_foundational_decay": false_decay,
        "recoveries": mgr.recoveries,
        "retained_count": len(mgr.slots),
        "retained_foundational_a": retained_foundational,
        "stream_ops": stream_ledger.ops,
        "eval_ops": eval_ledger.ops,
        "total_ops": stream_ledger.ops + eval_ledger.ops,
        "memory_ops": stream_ledger.memory_ops + eval_ledger.memory_ops,
        "governance_approved": gate.approved_count,
    }


def run_objective_a(seeds: list[int], capacity: int = 6) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for regime in ALL_REGIMES:
        for policy in ALL_POLICIES:
            for s in seeds:
                rows.append(run_regime_episode(regime, policy, s, capacity=capacity, ood_shift=True))
    # Aggregate by (regime, policy) and overall by policy
    by_rp: dict[str, Any] = {}
    for regime in ALL_REGIMES:
        for policy in ALL_POLICIES:
            lst = [r for r in rows if r["regime"] == regime and r["policy"] == policy]
            by_rp[f"{regime}|{policy}"] = {
                "n": len(lst),
                "mean_solve": round(st.mean(r["solve_rate"] for r in lst), 4),
                "false_shift_rate": round(st.mean(r["false_shift"] for r in lst), 4),
                "mean_false_decay": round(st.mean(r["false_foundational_decay"] for r in lst), 3),
                "mean_eval_ops": round(st.mean(r["eval_ops"] for r in lst), 1),
                "mean_total_ops": round(st.mean(r["total_ops"] for r in lst), 1),
                "mean_retained": round(st.mean(r["retained_count"] for r in lst), 2),
                "fp": sum(r["fp"] for r in lst),
            }
    by_policy: dict[str, Any] = {}
    for policy in ALL_POLICIES:
        lst = [r for r in rows if r["policy"] == policy]
        ns_lst = [r for r in lst if r["regime"] in NO_SHIFT_REGIMES]
        by_policy[policy] = {
            "mean_solve_all_9": round(st.mean(r["solve_rate"] for r in lst), 4),
            "cum_regret_mean": round(st.mean(r["regret"] for r in lst), 4),
            "false_shift_rate_noshift": round(st.mean(r["false_shift"] for r in ns_lst), 4),
            "mean_false_decay_noshift": round(st.mean(r["false_foundational_decay"] for r in ns_lst), 3),
            "mean_eval_ops": round(st.mean(r["eval_ops"] for r in lst), 1),
            "mean_total_ops": round(st.mean(r["total_ops"] for r in lst), 1),
            "fp": sum(r["fp"] for r in lst),
        }
    return {"rows": rows, "by_regime_policy": by_rp, "by_policy": by_policy}
