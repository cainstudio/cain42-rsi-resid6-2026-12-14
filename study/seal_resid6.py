#!/usr/bin/env python3
"""Seal the RSI-RESID-6 evidence directory: Merkle manifest + internal Ed25519 signature."""
import hashlib, json, pathlib, subprocess, time

HERE = pathlib.Path(__file__).resolve().parent
KEY = pathlib.Path('/root/.cain-meta-evo-ed25519.pem')
STATUS = 'AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED'
PREREG_SHA = 'd7fe96c223ac18dec5732d5e55a9c1f220e0cae0faad9b6b9448814e526e817a'
EXCLUDE_NAMES = {'MERKLE_MANIFEST.json', 'MERKLE_MANIFEST.json.sig', 'SHA256SUMS.txt',
                 'PUBLICATION_LOG.json', 'SIGNING_PUBLIC_KEY.pem'}


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def merkle(hs):
    lv = [hashlib.sha256(b'\x00' + bytes.fromhex(h)).digest() for h in hs]
    while len(lv) > 1:
        lv = [hashlib.sha256(b'\x01' + lv[i] + lv[i + 1]).digest() if i + 1 < len(lv) else lv[i]
              for i in range(0, len(lv), 2)]
    return lv[0].hex()


files = [p for p in sorted(HERE.rglob('*'))
         if p.is_file() and p.name not in EXCLUDE_NAMES
         and '__pycache__' not in p.parts and p.suffix != '.pyc']
rel = [str(p.relative_to(HERE)) for p in files]
entries = [{'path': r, 'bytes': (HERE / r).stat().st_size, 'sha256': sha(HERE / r)} for r in rel]
root = merkle([e['sha256'] for e in entries])
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

pub = subprocess.run(['openssl', 'pkey', '-in', str(KEY), '-pubout'],
                     capture_output=True, text=True, check=True).stdout
(HERE / 'SIGNING_PUBLIC_KEY.pem').write_text(pub)
man = {'schema': 'cain42.rfc6962_merkle_manifest.v1', 'generated_at': now,
       'organization': 'FIRME AI CORPORATION', 'status_line': STATUS,
       'study_dir': HERE.name, 'file_count': len(entries), 'merkle_root': root,
       'key_disclosure': 'Internal FIRME AI CORPORATION Ed25519 key. NOT an external CA '
                         'signature and NOT a statement of scientific truth.',
       'files': entries}
mp = HERE / 'MERKLE_MANIFEST.json'
mp.write_text(json.dumps(man, indent=1) + '\n')
sig = HERE / 'MERKLE_MANIFEST.json.sig'
subprocess.run(['openssl', 'pkeyutl', '-sign', '-rawin', '-inkey', str(KEY),
                '-in', str(mp), '-out', str(sig)], check=True)
v = subprocess.run(['openssl', 'pkeyutl', '-verify', '-pubin', '-inkey', str(HERE / 'SIGNING_PUBLIC_KEY.pem'),
                    '-rawin', '-in', str(mp), '-sigfile', str(sig)], capture_output=True, text=True)
ok = v.returncode == 0 and 'Signature Verified Successfully' in (v.stdout + v.stderr)
if not ok:
    raise SystemExit('signature verification failed')

log = {'schema': 'cain42.publication_log.v1', 'generated_at': now, 'status_line': STATUS,
       'directory': HERE.name, 'sealed_files': len(entries), 'merkle_root': root,
       'signature_verified_locally': ok,
       'prereg_payload_sha256': PREREG_SHA,
       'rfc3161': {'obtained': False,
                   'note': 'no external timestamp requested for this study; the prereg file hash is recorded, but external ordering is not proven'},
       'external_replications': 0, 'external_review': 'NOT OBTAINED',
       'verdict': 'H1_PASS_H2_PASS_H3_FAIL_H4_PASS',
       'note': 'Static solve ceiling broken: +0.0882 (+3 tasks), exact sign test p=3.05e-05, at 5.27x ops. Efficiency FAIL (-0.4031). Capability-only; no AGI/RSI upgrade.'}
(HERE / 'PUBLICATION_LOG.json').write_text(json.dumps(log, indent=1) + '\n')
allf = [p for p in sorted(HERE.rglob('*'))
        if p.is_file() and p.name != 'SHA256SUMS.txt' and '__pycache__' not in p.parts and p.suffix != '.pyc']
(HERE / 'SHA256SUMS.txt').write_text(''.join(f"{sha(p)}  {p.relative_to(HERE)}\n" for p in allf))
print('sealed', len(entries), 'merkle', root[:16], 'sig', ok)
