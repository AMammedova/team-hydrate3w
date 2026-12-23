# Early Warning for Hydrate Formation in Offshore Wells

Hydrates are ice-like solids that can block an offshore well's service line.
This project tests whether sensor data can warn operators **before** a hydrate
starts to form. We compare XGBoost with two deep learning models (TCN and GRU)
on real well recordings from Petrobras'
[3W Dataset](https://github.com/petrobras/3W) 2.0.0, Event 9.

*Team Enigma, 5 members. Course project, AI Academy Baku (DLE-AI-202), 2026.*

[Report (PDF)](report/report.pdf) · [Slides (PDF)](presentation/presentation.pdf) · [Data findings](DATA_FINDINGS.md) · [Development notes](docs/DEVELOPMENT.md)

![Sensor readings from one well as a hydrate forms](figures/annotated_trace.png)

*One real recording: normal operation (white), hydrate forming (yellow), line blocked (red).*

## Results

| Model | Training data | Events caught | Event recall (mean of 3 folds) | Lead time | False alarms per 100 h |
|---|---|---|---|---|---|
| **XGBoost** | real | **3 of 14** | **23.3% ± 25.2%** | **43.4 min** | 7.9 |
| XGBoost | real + simulated | 2 of 14 | 16.7% ± 28.9% | 209.9 min (1 fold) | 1.8 |
| TCN | real | 1 of 14 | 8.3% ± 14.4% | 89.3 min (1 fold) | 3.2 |
| GRU | real | 0 of 14 | 0.0% | n/a | 3.7 |

Lead time is measured to the start of hydrate formation, and only for the events
a model caught.

**What we learned**

- XGBoost caught the most events, but it is not ready for real use: it misses
  most events, and no fold met our target of 1 false alarm per 100 hours.
- Data is the main limit. Only 14 real recordings show a hydrate starting to
  form, and only 3 reach a full blockage.
- The false-alarm target matters a lot. Allowing 1 alarm per 4 hours would let
  XGBoost catch up to 92% of events. This is an upper bound, because the
  threshold was chosen on the test data.

## How it works

1. **Prepare the data:** clean the raw sensor signals and cut them into 30-minute windows.
2. **Split by well:** no well appears in both training and test data.
3. **Train:** XGBoost on 95 features; TCN and GRU on the windows directly.
4. **Evaluate:** choose the alarm threshold on validation data, then test once.

## Team

| Member | Main work |
|---|---|
| Aisel Mamedova | Data preparation (windowing and cache pipeline), data quality and sensor availability analysis, report Sec. I and III |
| Shamistan Huseynov | Grouped cross-validation design, fold report, report Sec. V |
| Rahima Karimova | Feature extraction, XGBoost baseline, calibration, ablation, report Sec. IV-A and VI-A |
| Gulnur Mammadova | TCN and GRU models, training loop, GPU experiments, report Sec. II and VI-B |
| Saida Arabova | Evaluation pipeline, alarm logic, `run_all.sh`, abstract, report Sec. IV-C, VI-C, VII and VIII |

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / JupyterLab terminal

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If the Academy GPU environment already provides a CUDA-enabled PyTorch build,
verify it before reinstalling anything.

## Get the real 3W data

The real dataset is downloaded locally under `data/3W/` and is intentionally
ignored by Git.

Windows-compatible download used successfully in this project:

```powershell
python -c "from src.data.download import download; download('data/3W')"
```

Verify the dataset:

```powershell
python -m src.data.inventory `
  --root data/3W/dataset `
  --event 9 `
  --verify
```

The inventory should detect real Normal-operation instances and both real and
simulated Event-9 instances.

Fake data remains available for fast regression/integration tests:

```powershell
python src/data/make_fake_data.py --out data/fake/ --n_instances 40
```

`data/fake/` is not a substitute for the real cache; it exists only for
development/testing.

## Reproduce the results

`run_all.sh` is the single-command reproduction script that executes the complete end-to-end pipeline:

1. **Cache Verification**: Ensures the frozen 5-channel cache exists (or builds it if absent).
2. **Split Verification**: Generates and checks the 3-fold leak-free grouped split.
3. **Model Execution**: Runs the XGBoost baseline and deep models (TCN and GRU) across folds.
4. **Validation-Only Tuning**: Performs causal alarm threshold search and smoothing on validation sets only.
5. **Frozen Test Evaluation**: Applies the tuned thresholds to test folds under the matched FAR budget ($\le 1.0\%$/h).
6. **Artifact Generation**: Produces the final results summary (`results/summary.csv`), LaTeX tables (`results/tables/*.tex`), and publication figures (`figures/*.png`).

Run full reproduction:
```bash
bash run_all.sh
```

## Repository layout

```text
src/
|-- contract.py
|-- data/              # inventory, windowing, cache, splits, fake data
|-- baselines/         # XGBoost baseline, features, tuning, calibration
|-- models/            # TCN, GRU, dataset, training loop, profiling
`-- eval/              # metrics, alarms, thresholds, aggregation, plots

tools/
|-- train_xgb.py
|-- train_deep_models.py
`-- ...

run_all.sh              # end-to-end integration entry point
results/                # generated outputs; not hand-edited
report/
presentation/
```

## Tests

```bash
pytest tests -q
```

## Dataset & licensing

3W Dataset 2.0.0 (Petrobras). Dataset files are distributed under CC BY 4.0;
toolkit code is under Apache 2.0.

Source repository: `https://github.com/petrobras/3W`

Use the formal references already maintained in `report/report.tex`.
