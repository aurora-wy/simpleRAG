# PJ2 Phase 2 (section 2.1)

Extract the phase2 folder under PJ2. Run from the directory containing run.py.
This policy does not replace the starter solution.py. The separate chunking suite
is pending. The default config is equal-weight RRF. The comparison changes only
the BM25 weight (1.0 to 1.5). BM25 counts each unique query term once and omits
nonmatches. Single-route ties follow corpus order. Fused ties follow passage ID.

## Offline smoke test on one available GPU

```bash
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python run.py --suite core --policy phase2/solution.py --config phase2/configs/rrf.json --limit 3 --answer none --tag phase2-smoke
python run.py --suite core --policy phase2/solution.py --config phase2/configs/rrf.json --limit 1 --answer all --tag phase2-reader
```

Inspect the error count and the selected passages. To inspect the first answer,
replace RUN_DIR with the second command's output directory.

```bash
python replay.py RUN_DIR bridge-godot-physics-dependent --show-text
```

## Formal runs for section 2.1 only

Use the same exports as above. The four commands below run on all 80 core questions.
Run once per new output directory. For answer comparisons use only fixed-answer-sample
(n=24), including for RRF. Keep its full result for section 2.2. Preserve the outputs,
commands and the exact policy revision that produced them.

```bash
python run.py --suite core --policy phase2/solution.py --config phase2/configs/bm25.json --context-budget 2000 --answer sample --tag core-bm25 --output runs/core/bm25
python run.py --suite core --policy phase2/solution.py --config phase2/configs/dense.json --context-budget 2000 --answer sample --tag core-dense --output runs/core/dense
python run.py --suite core --policy phase2/solution.py --config phase2/configs/rrf.json --context-budget 2000 --answer all --tag core-rrf --output runs/core/rrf
python run.py --suite core --policy phase2/solution.py --config phase2/configs/weighted.json --context-budget 2000 --answer sample --tag core-weighted --output runs/core/weighted
```
