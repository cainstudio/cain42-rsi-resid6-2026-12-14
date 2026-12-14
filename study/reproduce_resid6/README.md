# RSI-RESID-6 Standalone Reproduction Kit

Python 3.10+ standard library only. No network, no CAIN repository imports; the `cain` subset is bundled locally.

```bash
cd reproduce_resid6
python3 -I reproduce_resid6.py
```

Expected (~50 s):

- `STATIC`: solve `0.852941`, `14,388` ops/step
- `DEPTH3`: solve `0.941176`, `75,803` ops/step
- delta `+0.088235`, ops ratio `5.268`, efficiency delta `-0.4031`

The kit reproduces the frozen confirmatory numbers on seeds 9–24. It is not an independent
scientific replication unless an unaffiliated operator runs it on an independently controlled
machine. External replications remain `0` until then.
