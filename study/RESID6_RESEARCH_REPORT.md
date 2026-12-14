# CAIN-42 — RSI-RESID-6: depth-3 composition breaks the static solve ceiling

**Organization:** FIRME AI CORPORATION
**System:** CAIN-42 AGI–RSI Superorganism
**Study:** `RSI-RESID-6-DEPTH3`
**Parent:** RESID-5 pilot (`6285513f6`); confirmatory parent RESID-3 (`cc05d83d0`)
**Status:** **AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED**
**External replications:** `0` · **Model calls:** `0`
**Prereg SHA-256:** `d7fe96c223ac18dec5732d5e55a9c1f220e0cae0faad9b6b9448814e526e817a`
**Code SHA-256:** `c3ce247cc209947dfee7bf0f28f084c91a56059c4135a46344582913ad054190`

---

## Executive summary

RESID-3 falsified the in-step fallback and identified the real gap: **solve rate on Lineage B/trap
tasks**. RESID-5's deployed controller gained only one task and was blocked by what looked like
identifiability failure. This study tested a different explanation and won:

> The blocked task was not ambiguous. It required a **depth-3 composition** over the P2 basis
> (a product of three P2 terms, i.e. up to 12 declared factors). Static and depth-2 cannot
> represent it; depth-3 can.

On **16 fresh confirmatory seeds** (9–24), with the preregistration frozen first:

| gate | result | value |
|---|---|---|
| **H1 capability** | **PASS** | solve `0.8529 → 0.9412` (**+0.0882**, `+3` tasks), exact sign test `p = 3.05e-05` |
| **H2 cost** | **PASS** | `5.27×` static ops (threshold `≤10×`) |
| **H3 efficiency** | **FAIL** | efficiency `0.7378 → 0.3348` (**−0.4031**) |
| **H4 specificity** | **PASS** | all gains in `P4_SHIFT_B` (+0.40) and `P5_SIMULTANEOUS` (+0.167); clean phases unchanged |

**This is the first result in the RESID line that breaks the static-best-arm solve ceiling.**
It does **not** break the efficiency ceiling. The honest claim is capability-only: more tasks
solved, at materially higher cost. No AGI, Level E, or third-order RSI claim follows.

---

## 1. Mechanism

- `STATIC` = exact solve, then noise-robust solve (the RESID-3 `STATIC_NOISE` arm).
- `DEPTH3` = `STATIC`; on failure, search products of three P2 terms.
- `P2` = all products of two declared terms (`1,478` distinct terms, up to 4 factors each).
- Depth-2 over P2 (RESID-5) covers up to 8 declared factors. BN10 needs 10
  (`B1·B2·(max·range)²`), so depth-2 misses it.
- Depth-3 covers up to 12 factors and finds BN10, BN7, and the simultaneous BN10.
- **No pool inheritance**: lifted terms answer the current task only.

Every candidate is verified on the visible examples; evaluation counts are charged, including
failed candidates, the anchor pass, and the inner factor loop.

---

## 2. Confirmatory results (seeds 9–24)

| arm | solve | ops/step | efficiency |
|---|---:|---:|---:|
| `STATIC` | 0.8529 | 14,388 | **0.7378** |
| `DEPTH3` | **0.9412** | 75,803 | 0.3348 |

Paired per-seed solve delta: **+0.0882 on 16/16 seeds** (min = max = +0.0882).
Exact two-sided sign test: `p = 3.0518e-05`.
Ops ratio: **5.268×**. Efficiency delta: **−0.4031**.

### Per-phase

| phase | static | depth3 | delta |
|---|---:|---:|---:|
| P1 clean A | 1.000 | 1.000 | 0.000 |
| P2 traps | 0.600 | 0.600 | 0.000 |
| P3 noisy | 1.000 | 1.000 | 0.000 |
| **P4 shift B** | **0.600** | **1.000** | **+0.400** |
| **P5 simultaneous** | **0.833** | **1.000** | **+0.167** |
| P6 gradual | 1.000 | 1.000 | 0.000 |
| P7 surprise | 1.000 | 1.000 | 0.000 |
| P8 return | 1.000 | 1.000 | 0.000 |

The gain is exactly where the diagnosis said it would be. Clean phases do not regress, so the
mechanism is not buying solves with false accepts.

---

## 3. Why this is a real discovery, and what it is not

**Real:** the static arms *cannot represent* BN10 in the current basis. Depth-3 adds a
representational capability, not a threshold tweak. The effect is deterministic across seeds
because the missing structure is structural, not statistical. The preregistered specificity
check confirms the gain is confined to the B-lineage phases.

**Not:** it is not an efficiency improvement (`H3` fails by a wide margin), not a general
intelligence result, and not a third-order RSI result. Search cost grows roughly with the
square of the P2 basis at each anchor. The mechanism is a **capability ceiling-break at a
5.27× compute price**.

---

## 4. Compute

- Charged ops (both arms, all 16 seeds, all 34 steps): **1,443,056**.
- Cap: `200,000,000`. Used: `0.72%`.
- Ops are evaluation counts, not wall-clock; inner-loop bookkeeping is charged explicitly.
- Wall time: `47.6 s` on the reference host.

---

## 5. Reproduce

```bash
cd reproduce_resid6
python3 -I reproduce_resid6.py
```

Expected: `STATIC 0.852941 / 14388`, `DEPTH3 0.941176 / 75803`, ratio `5.268`, delta `+0.088235`,
sign-test `p=3.0518e-05`.

Zero-CAIN verifier:

```bash
python3 -I verify_resid6_offline.py
```

It checks the prereg hash, recomputes every aggregate from the raw rows, re-derives the gates,
and verifies the Merkle manifest. It does not import CAIN.

---

## 6. Preregistration erratum

The frozen preregistration text says "42-step"; the actual `build_stream` produces **34 steps** (5+5+5+5+6+3+2+3). The error is documentary: no hypothesis, seed, threshold, endpoint, or gate changes. The frozen file hash is preserved and the discrepancy is reported rather than silently edited. The per-step rates and gates are unaffected.

## 7. Limitations

- Constructed algebraic microcosm; no compositional memory; no unfamiliar domain.
- The effect is deterministic, so the sign test is not evidence of a noisy population effect;
  it is evidence of a structural capability difference on this stream.
- Ops are evaluation counts. Wall-clock and memory are not optimized.
- `H3` failed: this is not a compute-efficient improvement.
- External replications: `0`. Internal replay and cryptographic sealing are not replication.

---

## 8. Exact next objective

**RSI-RESID-7 — cost-aware depth-3.** Reduce the `5.27×` search cost without losing the +3
solves:

1. Restrict the depth-3 search with structural priors (term weight, repeated factors, square
   signatures) instead of scanning all P2 triples.
2. Test a learned proposal order from the visible quotient's factor signature.
3. Compare against the brute-force depth-3 arm at matched solve, and against a compute-matched
   static arm given `5.27×` more search.
4. Confirm on fresh B-family parameterizations and new seeds under a new preregistration.

The capability result stands on its own; the next cycle must show whether it can be made
affordable.
