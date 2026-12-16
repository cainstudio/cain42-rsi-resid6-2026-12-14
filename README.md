# CAIN-42 · RSI-RESID-6 — depth-3 composition breaks the static solve ceiling

**Status: AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED**

**External verification of this repository: open · Model calls: 0**
**Verdict: `H1_PASS_H2_PASS_H3_FAIL_H4_PASS`**

This is the first result in the RESID line that breaks the static-best-arm **solve** ceiling.
It does **not** break the efficiency ceiling. The honest claim is capability-only: more tasks
solved, at materially higher cost.

---

## 1. Result (16 fresh confirmatory seeds, preregistered first)

| arm | solve | ops/step | efficiency |
|---|---:|---:|---:|
| `STATIC` | 0.8529 | 14,388 | **0.7378** |
| `DEPTH3` | **0.9412** | 75,803 | 0.3348 |

| gate | result | value |
|---|---|---|
| **H1 capability** | **PASS** | `+0.0882` (`+3` tasks), exact sign test `p = 3.05e-05` |
| **H2 cost** | **PASS** | `5.27×` ops (threshold `≤10×`) |
| **H3 efficiency** | **FAIL** | `−0.4031` |
| **H4 specificity** | **PASS** | all gains in `P4_SHIFT_B` (+0.40) and `P5_SIMULTANEOUS` (+0.167); clean phases unchanged |

The gain is exactly where RESID-3's diagnosis said it would be: Lineage B / trap solves.

---

## 2. Mechanism

- `STATIC` = exact solve, then noise-robust solve (the RESID-3 `STATIC_NOISE` arm).
- `DEPTH3` = `STATIC`; on failure, search products of **three P2 terms**.
- `P2` = all products of two declared terms (`1,478` distinct terms, up to 4 factors each).
- Depth-2 covers up to 8 declared factors; BN10 needs 10 (`B1·B2·(max·range)²`).
  Depth-3 reaches 12 and finds BN7, BN10, and the simultaneous BN10.
- **No pool inheritance**: lifted terms answer the current task only.

Every candidate is verified on the visible examples. Evaluation counts are charged, including
failed candidates, the anchor pass, and the inner factor loop.

---

## 3. Why this is a real discovery, and what it is not

**Real:** the static arms *cannot represent* BN10 in the current basis. Depth-3 adds a
representational capability, not a threshold tweak. The preregistered specificity check
confirms the gain is confined to the B-lineage phases.

**Not:** it is not an efficiency improvement (`H3` fails by a wide margin), not a general
intelligence result, and not a third-order RSI result. Search cost grows roughly with the
square of the P2 basis at each anchor. This is a **capability ceiling-break at a 5.27× compute
price**.

---

## 4. Reproduce

```bash
cd study/reproduce_resid6
python3 -I reproduce_resid6.py
```

Expected: `STATIC 0.852941 / 14388`, `DEPTH3 0.941176 / 75803`, delta `+0.088235`,
ratio `5.268`, sign-test `p=3.0518e-05`.

Zero-CAIN verifier:

```bash
cd study
python3 -I verify_resid6_offline.py
```

It checks the prereg hash, recomputes every aggregate from raw rows, re-derives the gates, and
verifies the Merkle manifest and Ed25519 signature. It does not import CAIN.

Tamper test: modifying a single `solved` flag makes the verifier exit `1`.

---

## 5. Integrity

- Prereg SHA-256: `d7fe96c223ac18dec5732d5e55a9c1f220e0cae0faad9b6b9448814e526e817a`
- Merkle root: `f02d5b797fc0c09076ec5a8f933ff1ceb83f5671388e7b9385a2e813eccafc08`
- Charged ops: `1,443,056` of `200,000,000`
- RFC-3161: **not obtained** for this study; external ordering is not proven.
- **Erratum:** the frozen prereg text says "42-step"; the actual stream is 34 steps
  (`5+5+5+5+6+3+2+3`). Documentary only; no hypothesis, seed, threshold, or gate changed.

---

## 6. Limitations

- Constructed algebraic microcosm; no compositional memory; no unfamiliar domain.
- The effect is deterministic, so the sign test is evidence of a structural capability
  difference on this stream, not of a noisy population effect.
- Ops are evaluation counts. Wall-clock and memory are not optimized.
- `H3` failed: this is not a compute-efficient improvement.
- External verification of this repository: open. Internal replay and cryptographic sealing are not replication.

---

## 7. Next objective

**RSI-RESID-7 — cost-aware depth-3.** Reduce the `5.27×` search cost without losing the `+3`
solves: structural priors on term weight / repeated factors, a learned proposal order from the
quotient signature, and a compute-matched static control given `5.27×` more search. Confirm on
fresh B-family parameterizations under a new preregistration.

**Status remains:** AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED.

## External verification of CAIN-42
[Amanda](https://github.com/cainstudio/cain-42-external-review-ledger) signed a paid offline review of 100 public repositories (165 checks, 8 December 2026). [Darla Brown](https://zenodo.org/records/25246277) signed a reproduction of the frozen KSR-81R engine (15 December 2026; raw output not public yet). Neither covered this repository.
