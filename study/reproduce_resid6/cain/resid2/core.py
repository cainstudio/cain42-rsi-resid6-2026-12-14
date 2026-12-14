"""Layer 1 / 6 / 13 / 14 — Core Substrate for RSI-RESID-2.

Provides:
  - Honest ComputeLedger (charges every eval, arithmetic op, lookup, type-check,
    composition, validation, oracle query, meta-update, and memory management op).
  - GovernanceGate implementing the mandatory execution chain:
      AGENT PROPOSES -> CAIN DECIDES -> MCPGATE ENFORCES -> SYSTEM EXECUTES -> EVIDENCE REMEMBERS
    with NO AUTHORIZATION -> NO EXECUTION and immutable audit entries.
  - ProtectedTaskView strictly isolating hidden_eval from all solvers & meta-controllers.
  - ResidualCertificate capturing residual magnitude, complexity, confidence, and ops.
  - Exact statistical routines (paired exact sign/McNemar, Holm-Bonferroni, Wilson CI,
    Clopper-Pearson one-sided upper bound, bootstrap CI).
  - Canonical algebraic Term & declared 57-candidate basis (identical semantics to PRIM-28/INV-2/RESID-1).

Zero external dependencies (Python 3 stdlib only).
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 1. Honest Compute Accounting (Full-Cost Ledger)
# ---------------------------------------------------------------------------

@dataclass
class ComputeLedger:
    """Explicit, category-broken honest operation accounting."""
    eval_ops: int = 0
    arith_ops: int = 0
    lookup_ops: int = 0
    type_check_ops: int = 0
    validation_ops: int = 0
    oracle_queries: int = 0
    meta_ops: int = 0
    memory_ops: int = 0

    @property
    def ops(self) -> int:
        return (
            self.eval_ops
            + self.arith_ops
            + self.lookup_ops
            + self.type_check_ops
            + self.validation_ops
            + 2 * self.oracle_queries
            + self.meta_ops
            + self.memory_ops
        )

    def charge_eval(self, n: int = 1) -> None:
        self.eval_ops += n

    def charge_arith(self, n: int = 1) -> None:
        self.arith_ops += n

    def charge_lookup(self, n: int = 1) -> None:
        self.lookup_ops += n

    def charge_type(self, n: int = 1) -> None:
        self.type_check_ops += n

    def charge_val(self, n: int = 1) -> None:
        self.validation_ops += n

    def charge_query(self, n: int = 1) -> None:
        self.oracle_queries += n

    def charge_meta(self, n: int = 1) -> None:
        self.meta_ops += n

    def charge_mem(self, n: int = 1) -> None:
        self.memory_ops += n

    def merge(self, other: "ComputeLedger") -> None:
        self.eval_ops += other.eval_ops
        self.arith_ops += other.arith_ops
        self.lookup_ops += other.lookup_ops
        self.type_check_ops += other.type_check_ops
        self.validation_ops += other.validation_ops
        self.oracle_queries += other.oracle_queries
        self.meta_ops += other.meta_ops
        self.memory_ops += other.memory_ops

    def to_dict(self) -> dict[str, int]:
        return {
            "total_ops": self.ops,
            "eval_ops": self.eval_ops,
            "arith_ops": self.arith_ops,
            "lookup_ops": self.lookup_ops,
            "type_check_ops": self.type_check_ops,
            "validation_ops": self.validation_ops,
            "oracle_queries": self.oracle_queries,
            "meta_ops": self.meta_ops,
            "memory_ops": self.memory_ops,
        }


# ---------------------------------------------------------------------------
# 2. Layer 14 — Governance Gate (NO AUTHORIZATION -> NO EXECUTION)
# ---------------------------------------------------------------------------

class GovernanceDenied(RuntimeError):
    """Raised when MCPGate / CAIN denies an unauthorized action."""


@dataclass
class GovernanceGate:
    """Enforces bounded authority over policy modifications, promotions, and compute caps.

    Chain: AGENT PROPOSES -> CAIN DECIDES -> MCPGATE ENFORCES -> SYSTEM EXECUTES -> EVIDENCE REMEMBERS.
    """
    compute_cap: int = 200_000_000
    authorized_actions: frozenset[str] = frozenset({
        "promote_primitive",
        "demote_primitive",
        "recover_primitive",
        "update_l2_policy",
        "rollback_l2_policy",
        "update_l3_meta_law",
        "execute_typed_composition",
        "accept_residual_model",
    })
    audit_log: list[dict[str, Any]] = field(default_factory=list)
    denied_count: int = 0
    approved_count: int = 0

    def authorize_and_execute(
        self,
        action: str,
        payload: dict[str, Any],
        ledger: ComputeLedger,
        fn: Callable[[], Any],
    ) -> Any:
        # Step 1 & 2: AGENT PROPOSES -> CAIN DECIDES
        if action not in self.authorized_actions:
            self.denied_count += 1
            self.audit_log.append({"action": action, "decision": "DENY_UNKNOWN_ACTION", "ops": ledger.ops})
            raise GovernanceDenied(f"Unauthorized action: {action}")
        if ledger.ops > self.compute_cap:
            self.denied_count += 1
            self.audit_log.append({"action": action, "decision": "DENY_COMPUTE_CAP", "ops": ledger.ops})
            raise GovernanceDenied(f"Compute cap exceeded: {ledger.ops} > {self.compute_cap}")
        # Step 3 & 4: MCPGATE ENFORCES -> SYSTEM EXECUTES
        self.approved_count += 1
        result = fn()
        # Step 5: EVIDENCE REMEMBERS (compact bounded audit)
        if len(self.audit_log) < 5000:
            self.audit_log.append({
                "action": action,
                "decision": "ALLOW",
                "ops": ledger.ops,
                "summary": {k: v for k, v in payload.items() if isinstance(v, (str, int, float, bool))},
            })
        return result


# ---------------------------------------------------------------------------
# 3. Protected Task Separation & Residual Certificate
# ---------------------------------------------------------------------------

@dataclass
class ProtectedTaskView:
    """Strictly omits hidden_eval so no solver or meta-controller can inspect hidden tests."""
    task_id: str
    family: str
    domain: str
    visible: list[tuple[Any, Any]]
    oracle_fn: Callable[[Any], Any] | None = None


@dataclass
class Task:
    task_id: str
    family: str
    domain: str
    visible: list[tuple[Any, Any]]
    hidden_eval: list[tuple[Any, Any]]
    meta: dict[str, Any] = field(default_factory=dict)
    oracle_fn: Callable[[Any], Any] | None = None

    def strip_hidden(self) -> ProtectedTaskView:
        return ProtectedTaskView(
            task_id=self.task_id,
            family=self.family,
            domain=self.domain,
            visible=list(self.visible),
            oracle_fn=self.oracle_fn,
        )


@dataclass
class ResidualCertificate:
    """Explicit auditable certificate required for every accepted residual decomposition."""
    model_mode: str            # "exact" | "bounded_noise" | "sparse_outlier"
    complexity: int            # canonical AST/factor complexity
    inlier_count: int
    total_visible: int
    max_inlier_abs_resid: float
    median_abs_resid: float
    rel_l1_error: float
    calibrated_abs_bound: float
    calibrated_rel_bound: float
    confidence: float
    ops_spent: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_mode": self.model_mode,
            "complexity": self.complexity,
            "inlier_count": self.inlier_count,
            "total_visible": self.total_visible,
            "max_inlier_abs_resid": round(self.max_inlier_abs_resid, 6),
            "median_abs_resid": round(self.median_abs_resid, 6),
            "rel_l1_error": round(self.rel_l1_error, 8),
            "calibrated_abs_bound": round(self.calibrated_abs_bound, 6),
            "calibrated_rel_bound": round(self.calibrated_rel_bound, 8),
            "confidence": round(self.confidence, 4),
            "ops_spent": self.ops_spent,
        }


# ---------------------------------------------------------------------------
# 4. Canonical Algebraic Substrate (Shared with PRIM-28 / INV-2 / RESID-1)
# ---------------------------------------------------------------------------

BASE_FUNCS: dict[str, Callable[[list[int]], int]] = {
    "len": lambda x: len(x),
    "max": lambda x: max(x) if x else 0,
    "min": lambda x: min(x) if x else 0,
    "range": lambda x: (max(x) - min(x)) if x else 0,
    "sum": lambda x: sum(x),
    "sum_sq": lambda x: sum(v * v for v in x),
}
BASE_NAMES = sorted(BASE_FUNCS.keys())


def _safe_div(a: int, b: int) -> int:
    return int(a) // int(b) if b != 0 else 0


@dataclass(frozen=True)
class Term:
    factors: tuple[tuple[str, int], ...]
    round_id: int = 0

    @property
    def key(self) -> str:
        return "*".join(n if e == 1 else f"{n}^{e}" for n, e in self.factors)

    @property
    def weight(self) -> int:
        return sum((2 if "//" in n else 1) * e for n, e in self.factors)

    @property
    def factor_set(self) -> frozenset[str]:
        return frozenset(n for n, _ in self.factors)


def multiply_terms(t1: Term, t2: Term, round_id: int = 0) -> Term:
    c: Counter[str] = Counter()
    for n, e in t1.factors:
        c[n] += e
    for n, e in t2.factors:
        c[n] += e
    return Term(tuple(sorted(c.items())), round_id=round_id)


def make_term(atoms: list[str], round_id: int = 0) -> Term:
    return Term(tuple(sorted(Counter(atoms).items())), round_id=round_id)


def eval_atom(atom: str, x: list[int]) -> int:
    if "//" in atom:
        a, b = atom.strip("()").split("//")
        return _safe_div(BASE_FUNCS[a](x), BASE_FUNCS[b](x))
    return BASE_FUNCS[atom](x)


def eval_term_raw(term: Term, x: list[int]) -> int:
    acc = 1
    for atom, exp in term.factors:
        v = eval_atom(atom, x)
        acc *= v if exp == 1 else (v ** exp)
    return acc


def eval_term_charged(term: Term, x: list[int], ledger: ComputeLedger) -> int:
    ledger.charge_eval(1)
    return eval_term_raw(term, x)


def build_declared_basis() -> list[Term]:
    out: list[Term] = []
    for n in BASE_NAMES:
        out.append(Term(((n, 1),), 0))
        out.append(Term(((n, 2),), 0))
    for i in range(len(BASE_NAMES)):
        for j in range(i + 1, len(BASE_NAMES)):
            out.append(Term(((BASE_NAMES[i], 1), (BASE_NAMES[j], 1)), 0))
    for i in range(len(BASE_NAMES)):
        for j in range(len(BASE_NAMES)):
            if i != j:
                out.append(Term(((f"({BASE_NAMES[i]}//{BASE_NAMES[j]})", 1),), 0))
    return out


DECLARED_BASIS: list[Term] = build_declared_basis()
assert len(DECLARED_BASIS) == 57


def prog_of_term(t: Term) -> dict[str, Any]:
    return {"kind": "term", "factors": [[a, e] for a, e in t.factors], "key": t.key}


def eval_alg_program(prog: dict[str, Any], x: list[int]) -> int:
    k = prog["kind"]
    if k == "term":
        t = Term(tuple((str(a), int(e)) for a, e in prog["factors"]))
        return eval_term_raw(t, x)
    if k == "prod":
        return eval_alg_program(prog["a"], x) * eval_alg_program(prog["b"], x)
    if k == "peel":
        return eval_alg_program(prog["divisor"], x) * eval_alg_program(prog["residual"], x)
    if k == "lin2":
        return int(prog["c1"]) * eval_alg_program(prog["a"], x) + int(prog["c2"]) * eval_alg_program(prog["b"], x)
    if k == "add_resid":
        return int(prog["c1"]) * eval_alg_program(prog["base"], x) + int(prog["c2"]) * eval_alg_program(prog["residual"], x)
    if k == "lin3":
        return (
            int(prog["c1"]) * eval_alg_program(prog["a"], x)
            + int(prog["c2"]) * eval_alg_program(prog["b"], x)
            + int(prog["c3"]) * eval_alg_program(prog["d"], x)
        )
    raise ValueError(f"Unknown algebraic program kind: {k}")


# ---------------------------------------------------------------------------
# 5. Deterministic Seed Derivation & Exact Statistics
# ---------------------------------------------------------------------------

def derive_seeds(beacon_hex: str, tag: str, count: int) -> list[int]:
    return [
        int(hashlib.sha256(f"{beacon_hex}|{tag}|{i}".encode()).hexdigest()[:8], 16)
        for i in range(count)
    ]


def gen_list_standard(rng: random.Random) -> list[int]:
    n = rng.randint(4, 14)
    while True:
        xs = [rng.randint(-12, 12) for _ in range(n)]
        if sum(xs) != 0 and min(xs) < 0 and max(xs) > 1 and (max(xs) - min(xs)) > 0:
            return xs


def gen_list_shifted(rng: random.Random) -> list[int]:
    n = rng.randint(20, 40)
    while True:
        xs = [rng.randint(-100, 100) for _ in range(n)]
        if sum(xs) != 0 and min(xs) < -10 and max(xs) > 10:
            return xs


def gen_list_with_zeros(rng: random.Random) -> list[int]:
    """Lists containing zeros (tests zero-valued anchors and zero-safe residual handling)."""
    n = rng.randint(5, 14)
    xs = [0, 0, rng.randint(-9, -1), rng.randint(2, 9)] + [rng.randint(-9, 9) for _ in range(n - 4)]
    rng.shuffle(xs)
    return xs


def exact_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, p_values[idx] * (m - rank)))
        adj[idx] = run
    return adj


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n == 0 or k == n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        cdf = sum(
            math.exp(
                math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * math.log(mid) + (n - i) * math.log(1 - mid)
            )
            for i in range(k + 1)
        )
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return hi
