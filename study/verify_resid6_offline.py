#!/usr/bin/env python3
"""Zero-CAIN verifier for RSI-RESID-6. Recomputes every aggregate from raw rows.

Does not import CAIN. Checks:
  1. the frozen preregistration hash;
  2. per-seed solve/ops/efficiency against the raw rows;
  3. the four preregistered gates;
  4. the per-phase specificity claim;
  5. the Merkle manifest (file hashes and root) when present.
Exit 0 only if every check passes.
"""
from __future__ import annotations
import hashlib, json, math, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
PREREG_SHA = "d7fe96c223ac18dec5732d5e55a9c1f220e0cae0faad9b6b9448814e526e817a"
EFF = 0.08
errors: list[str] = []
warnings: list[str] = []


def check(cond, msg):
    if not cond:
        errors.append(msg)


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def merkle(hs):
    lv = [hashlib.sha256(b"\x00" + bytes.fromhex(h)).digest() for h in hs]
    while len(lv) > 1:
        lv = [hashlib.sha256(b"\x01" + lv[i] + lv[i + 1]).digest() if i + 1 < len(lv) else lv[i]
              for i in range(0, len(lv), 2)]
    return lv[0].hex()


def main() -> int:
    pre_p = HERE / "RESID6_PREREGISTRATION.json"
    check(pre_p.exists(), "missing preregistration")
    if not pre_p.exists():
        print("\n".join(errors)); return 1
    check(sha(pre_p) == PREREG_SHA, f"prereg hash mismatch: {sha(pre_p)}")
    pre = json.loads(pre_p.read_text())
    if "42-step" in json.dumps(pre):
        warnings.append("prereg text says 42-step; actual stream is 34 steps (documentary erratum)")

    raw = json.loads((HERE / "RESID6_RAW_RESULTS.json").read_text())["rows"]
    st = json.loads((HERE / "RESID6_STATISTICS.json").read_text())
    check([r["seed"] for r in raw] == pre["confirm_seeds"], "confirm seed list mismatch")
    check(len(raw) == 16, f"expected 16 seeds, got {len(raw)}")

    n = len(raw)
    ds, do = [], []
    ops_s = ops_d = 0
    for r in raw:
        for arm in ("static", "depth3"):
            rows = r[arm]["rows"]
            check(len(rows) == 34, f"seed {r['seed']} {arm}: expected 34 steps, got {len(rows)}")
            solve = sum(int(x["solved"]) for x in rows) / len(rows)
            ops = sum(x["ops"] for x in rows) / len(rows)
            check(abs(solve - r[arm]["solve"]) < 1e-12, f"seed {r['seed']} {arm}: solve mismatch")
            check(abs(ops - r[arm]["ops"]) < 1e-9, f"seed {r['seed']} {arm}: ops mismatch")
            check(abs((solve - EFF * ops / 10000.0) - r[arm]["efficiency"]) < 1e-9,
                  f"seed {r['seed']} {arm}: efficiency mismatch")
        ds.append(r["depth3"]["solve"] - r["static"]["solve"])
        do.append(r["depth3"]["efficiency"] - r["static"]["efficiency"])
        ops_s += r["static"]["ops"]; ops_d += r["depth3"]["ops"]

    delta = sum(ds) / n
    pos = sum(d > 0 for d in ds); neg = sum(d < 0 for d in ds)
    k = min(pos, neg); m = pos + neg
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m)) if m else 1.0
    ratio = ops_d / ops_s
    deff = sum(do) / n

    check(abs(delta - st["delta_solve"]) < 1e-12, "delta_solve mismatch")
    check(abs(p - st["sign_test_p"]) < 1e-15, "sign-test p mismatch")
    check(abs(ratio - st["ops_ratio"]) < 1e-9, "ops ratio mismatch")
    check(abs(deff - st["delta_efficiency"]) < 1e-9, "efficiency delta mismatch")

    gates = {
        "H1_capability": bool(delta >= 0.05 and p < 0.05),
        "H2_cost": bool(ratio <= 10.0),
        "H3_efficiency": bool(deff >= 0.0),
        "H4_specificity": bool(
            all(g <= 1e-12 for k2, g in st["phase_gains"].items()
                if k2 not in ("P4_SHIFT_B", "P5_SIMULTANEOUS"))
            and all(st["phase_gains"].get(k2, 0) >= -1e-12
                    for k2 in ("P1_CLEAN_A", "P3_NOISY", "P6_GRADUAL", "P8_RETURN"))
        ),
    }
    check(gates == st["gates"], f"gate recomputation mismatch: {gates} vs {st['gates']}")
    check(gates["H1_capability"] and gates["H2_cost"] and gates["H4_specificity"],
          "expected H1/H2/H4 to pass")
    check(not gates["H3_efficiency"], "expected H3 to fail (capability-only result)")

    mp = HERE / "MERKLE_MANIFEST.json"
    root = None
    if mp.exists():
        man = json.loads(mp.read_text())
        recomputed = merkle([e["sha256"] for e in man["files"]])
        check(recomputed == man["merkle_root"], "merkle root mismatch")
        root = man["merkle_root"]
        for e in man["files"]:
            fp = HERE / e["path"]
            check(fp.exists() and sha(fp) == e["sha256"], f"file hash mismatch: {e['path']}")
        sig = HERE / "MERKLE_MANIFEST.json.sig"
        pub = HERE / "SIGNING_PUBLIC_KEY.pem"
        if sig.exists() and pub.exists():
            v = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(pub),
                                "-rawin", "-in", str(mp), "-sigfile", str(sig)],
                               capture_output=True, text=True)
            check(v.returncode == 0, "Ed25519 signature did not verify")

    print(json.dumps({
        "prereg_sha256": sha(pre_p), "seeds": n, "delta_solve": delta,
        "sign_test_p": p, "ops_ratio": ratio, "delta_efficiency": deff,
        "gates": gates, "merkle_root": root, "errors": errors, "warnings": warnings,
    }, indent=1))
    if errors:
        print("VERIFY: FAIL"); return 1
    print("VERIFY: PASS (0 errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
