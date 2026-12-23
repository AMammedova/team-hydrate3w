# Development notes

Internal notes kept from the project README. Run all commands from the repository root.

## Read before changing the pipeline

- `DATA_FINDINGS.md` — measured properties of the real Event-9 data and the
  rationale for the final labeling, channel, normalization, and window choices.
- `DL_Project_Statement_Hydrate3W.docx` — project specification; the Addendum
  remains the source of truth where it overrides the main body.

The real data changed several parts of the original plan:

- only **14** real Event-9 instances contain a transient phase;
- only **3** reach blockage;
- `failure_time` therefore means **transient onset**;
- hydrate wells and Normal wells are disjoint;
- per-instance normalization is required;
- the 1 Hz signals are decimated by 30 and the model window is
  **60 samples = 30 minutes**, not 60 seconds.

## Frozen primary channel set

The final main experiment uses exactly **5 channels**:

```text
P-MON-CKP
P-JUS-CKGL
T-TPT
T-JUS-CKP
P-ANULAR
```

Do **not** use the cache builder's automatic channel selection for the final
experiment. A smoke build with the automatic selector produced a different
6-channel set, so the final cache is built with the 5-channel list explicitly.

## Build the real cache

The cache builder is:

```text
src/data/build_cache.py
```

The generated real cache is:

```text
data/cache/
```

Build the canonical cache with the frozen 5-channel set:

```powershell
python -m src.data.build_cache `
  --root data/3W/dataset `
  --out data/cache `
  --channels P-MON-CKP,P-JUS-CKGL,T-TPT,T-JUS-CKP,P-ANULAR
```

Successful build on 2026-09-08:

| Source | Windows | Transient | Established |
|---|---:|---:|---:|
| real | 42,259 | 1,295 | 118 |
| simulated | 43,829 | 18,422 | 21,139 |
| **total** | **86,088** |  |  |

Additional build summary:

- 801 instances written
- 48,882 windows dropped by the existing NaN-label / validity rules
- 287 instances produced zero usable windows
- final deep-model smoke runs confirmed `C=5`, `W=60`

The long list of "0 usable windows" warnings during the build is expected for
recordings that fail the frozen validity rules; the build itself completed
successfully.

## Frozen grouped cross-validation

Generate / verify the frozen real folds with:

```powershell
python -m src.data.splits `
  --cache data/cache `
  --n-splits 3 `
  --n-repeats 1 `
  --val-mode nested
```

Validated real fold report:

| Fold | Train positive wells | Val positive wells | Test positive wells | Val positive events | Test positive events | Val Normal h | Test Normal h |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 1 | 1 | 1 | 5 | 530.7 | 509.2 |
| 1 | 2 | 1 | 4 | 3 | 5 | 305.2 | 561.8 |
| 2 | 4 | 1 | 2 | 5 | 4 | 509.2 | 530.7 |

The test folds contain all 14 positive events in total (`5 + 5 + 4 = 14`).
All validation and test folds clear the 300 Normal-hour floor.

**Important limitation:** fold 0 contains only one positive validation event.
Validation PR-AUC and early-stopping decisions for that fold are therefore
intrinsically unstable. This is a reporting limitation, not a reason to
redesign the folds after seeing test results.

The split configuration is now frozen. Do not change folds after final test
performance is observed.

## Data & model contract

- `X`, `mask`: `float32` / `uint8`, shape `[N, C, W]`, channels-first.
- Shared constants live in `src/contract.py`.
- `XGBoostBaseline` exposes estimator-style
  `fit(X, mask, y, groups)` / `predict_proba(X, mask)`.
- TCN and GRU expose `forward(x, mask)` and are trained through
  `src/models/train_loop.py`.
- Final primary input shape is `C=5`, `W=60`.
- `results/results.csv` schema:
  `model, fold, seed, condition, metric_name, value`.
- Required conditions:
  `real_only`, `real_plus_sim`.
- `failure_time` = transient onset.
- `blockage_time` = Established onset, retained as secondary metadata.
- `nan_label_policy="drop"` is the default.
- window labels are
  `NORMAL`, `TRANSIENT`, `ESTABLISHED`.
- alarm smoothing is causal / trailing only.

### Mask caveat

The deep models concatenate the presence mask with the sensor values. This is
deliberate because it distinguishes an observed value from a missing one.
However, sensor availability can also encode well identity. The XGBoost
analysis found evidence of this shortcut, so mask-aware deep-model results
should be interpreted cautiously. A mask-zeroed deep ablation is optional if
GPU time permits.

## Current implementation status

| Area | Status |
|---|---|
| Real 3W download + inventory | ✅ complete |
| Frozen 5-channel real cache | ✅ complete |
| Real grouped split + fold report | ✅ complete |
| `train_positive_wells >= 2` guard | ✅ complete |
| XGBoost implementation | ✅ complete |
| TCN implementation | ✅ complete |
| GRU implementation | ✅ complete |
| Deep training loop | ✅ complete |
| Real-cache GRU CPU smoke | ✅ passed |
| Real-cache TCN CPU smoke | ✅ passed |
| Evaluation primitives | ✅ complete |
| `run_all.sh` end-to-end reproduction | ✅ complete & verified |
| CUDA/A100 GPU execution | ✅ complete (12 runs on A100 GPU) |
| Full TCN/GRU real experiments | ✅ complete |
| Final test evaluation (matched FAR) | ✅ complete |
| Final deliverables (Report, Slides, Contribution Report) | ✅ complete |

## Project tests

Run only this repository's tests:

```powershell
pytest tests -q
```

Current result:

```text
179 passed
```

The 2 warnings are harmless seaborn `PendingDeprecationWarning`s from
`tests/test_eval_plots.py`.

After downloading the 3W repository, bare:

```powershell
pytest -q
```

also discovers `data/3W/tests`, which depends on the external
`ThreeWToolkit` package and is not part of this project's test suite.

Recommended permanent root `pytest.ini` setting:

```ini
[pytest]
testpaths = tests
```

## CPU smoke tests completed on the real cache

GRU:

```powershell
python -m tools.train_deep_models `
  --cache data/cache `
  --models gru `
  --conditions real_only `
  --n-splits 3 `
  --n-repeats 1 `
  --max-epochs 2 `
  --patience 2 `
  --batch-size 32 `
  --num-workers 0 `
  --device cpu `
  --no-amp `
  --out-results results/smoke_results.csv `
  --outputs-dir results/smoke_outputs `
  --checkpoint-root checkpoints/smoke
```

TCN:

```powershell
python -m tools.train_deep_models `
  --cache data/cache `
  --models tcn `
  --conditions real_only `
  --n-splits 3 `
  --n-repeats 1 `
  --max-epochs 2 `
  --patience 2 `
  --batch-size 32 `
  --num-workers 0 `
  --device cpu `
  --no-amp `
  --out-results results/smoke_tcn_results.csv `
  --outputs-dir results/smoke_tcn_outputs `
  --checkpoint-root checkpoints/smoke_tcn
```

Both completed all 3 folds and wrote validation/test probability files.

These are integration checks only. Do not report their metrics as final
results.

## Academy GPU environment

The Academy workspace is accessed through the provided WireGuard VPN and
JupyterLab URL.

Never commit:

- WireGuard `.conf`
- VPN private keys
- JupyterLab token
- endpoint credentials
- `.env` credential files

In JupyterLab, open a Terminal and first verify the GPU:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

Do not reinstall PyTorch before checking whether a compatible CUDA build is
already present.

The validated real cache must also be available in the GPU workspace. After
copying/uploading it, rerun the split command and verify the fold report is
identical before training.

## GPU execution workflow (completed)

The full experiments were completed following this protocol on the Academy A100 GPU (80 GB):

1. Cloned the frozen repository state.
2. Verified `data/cache/` was identical and fold report matched.
3. Verified CUDA / PyTorch environment on the NVIDIA A100-SXM4-80GB.
4. Ran deep models in FP32 (`--no-amp`) to guarantee numerical stability.
5. Trained all 12 deep model configurations:
   - GRU `real_only` (3 folds)
   - GRU `real_plus_sim` (3 folds)
   - TCN `real_only` (3 folds)
   - TCN `real_plus_sim` (3 folds)
6. Trained XGBoost baseline across all 3 folds on the identical splits.
7. Selected thresholds and alarm persistence on validation data only.
8. Froze policies and evaluated the test sets once.
9. Generated publication figures and summary tables.
10. Assembled the final IEEE report, presentation slides, and contribution report.

## Generated artifacts that must not be committed

Keep these out of Git:

```text
data/3W/
data/cache/
data/cache_smoke/
data/fake/
checkpoints/smoke/
checkpoints/smoke_tcn/
results/smoke_results.csv
results/smoke_tcn_results.csv
results/smoke_outputs/
results/smoke_tcn_outputs/
```

The repository should contain code and exact reproduction commands, not the raw
dataset, generated cache, smoke outputs, or credentials.

## Tools & Acknowledgements

Before submission, disclose substantial AI assistance in the report according
to the course brief and team policy. All generated code/text must be reviewed
and validated by the team.

## Submission Checklist

### GitHub
- [ ] All code committed and pushed to `origin/m5-eval-pipeline-and-report`
- [ ] Branch merged into `main`
- [ ] Tag `v1.0-final` created and pushed (`git tag v1.0-final && git push origin v1.0-final`)
- [ ] `contribution_report.tex` (compile to `contribution_report.pdf` in repository root)
- [ ] `README.md` up to date (this file)
- [ ] All 177 tests passing (`pytest -q --tb=no`)

### Report
- [ ] `report/report.tex` compiled to `report/report.pdf` (run `pdflatex` twice)
- [ ] No `\placeholder{}` commands remaining in the PDF
- [ ] Abstract ends with GitHub URL tagged `v1.0-final`
- [ ] All author names ordered from Member 1 to Member 5
- [ ] All team member emails correct

### Slides
- [ ] `report/slides.tex` compiled to `presentation/presentation.pdf`
- [ ] Slides reviewed by all members

### Moodle (ONE member submits)
- [ ] `report/report.pdf` uploaded
- [ ] `presentation/presentation.pdf` uploaded
- [ ] Other members do NOT submit duplicates
