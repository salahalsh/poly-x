# POLY-X: Multi-Tier Polymer Property Prediction Platform

POLY-X returns three independent estimates of a polymer's glass transition
temperature (Tg) for the same query, each with a reliability assessment
calibrated against observed error.

| Tier | Method | Representation |
|------|--------|----------------|
| 1 | Van Krevelen group contribution | 25 SMARTS-defined groups, atom-exclusive matching |
| 2 | Random Forest + Gradient Boosting ensemble | Morgan fingerprints (ECFP4, 2048-bit) |
| 3 | Frozen polyBERT embeddings + RF/GB heads | 600-dimensional embeddings (deployed head: CLS; mean pooling benchmarked) |

This archive is the source code, analysis scripts and archived outputs that
accompany the manuscript describing POLY-X.

## Headline results

All values below are read from `paper/outputs/s10_tokens.json`, the file the
manuscript tables are built from.

| Quantity | Value |
|---|---|
| Collection size | 7,367 polymers |
| Tier 1 MAE, eight canonical homopolymers (calibration set) | 3.9 K |
| Tier 1 MAE, full collection | 96 K (R2 = -0.27) |
| Tier 1 MAE at full structural coverage | 57 K |
| Tier 1 MAE below three quarters coverage | 226 K |
| Tier 2 R2, randomised scaffold split | 0.747 +/- 0.020 |
| Tier 2 R2, leave-clusters-out split | 0.438 +/- 0.015 |
| Tier 2 R2, random split | 0.863 +/- 0.009 |
| Tier 3 R2 (mean-pooled), scaffold split | 0.716 +/- 0.015 |
| Tier 3 R2 (mean-pooled), cluster split | 0.563 +/- 0.002 |
| Count-based fingerprint gain in R2 | +0.036 |
| Reliability index against error, Spearman | -0.165 |
| Conformal coverage at a nominal 80% | 73.7% |

The ranking of ECFP4 against frozen polyBERT embeddings depends on the
evaluation protocol: ECFP4 leads under the randomised scaffold split
(difference +0.031, 95% CI [-0.003, 0.065]) and polyBERT leads under the
Butina leave-clusters-out split (0.563 against 0.438). A single number quoted
without its protocol is not interpretable.

Machine-learning validation covers Tg only. The platform's other
thermophysical outputs are exploratory group contribution estimates.

## Reproducing every table and figure

```bash
pip install -r requirements.txt
python reproduce.py            # runs all analysis steps in order
python reproduce.py --list     # show step status without running anything
```

`reproduce.py` is resumable: a step whose outputs already exist is skipped.
The archived outputs of a complete run are included under `paper/outputs/`, so
every table and figure can be audited without re-running the pipeline.

## Tests

```bash
pip install -r requirements-ci.txt
pytest -q -m "not slow" tests/   # unit tests, under a second
pytest -q -m slow tests/         # reproduces the deployed-model metrics to 9 dp
```

| Suite | Covers |
|---|---|
| `tests/test_psmiles.py` | PSMILES parsing, canonicalisation, the three capping conventions, and the invariance properties including the ones that fail |
| `tests/test_group_matching.py` | Atom-exclusive matching, cap-methyl decrement, determinism, coverage reporting, the fallback path, structural corrections |
| `tests/test_regression_reported_numbers.py` | Reproduction of the deployed-model metrics, and agreement between the reported values and their source files |

Continuous integration runs the import check and the test suite across
Python 3.11, 3.12 and 3.13 (`.github/workflows/ci.yml`). Tests that compare a
built manuscript against the archived outputs skip when the manuscript source
is absent, as it is here.

## Layout

```
poly-x/
  poly_x/services/            prediction modules: group contribution,
                              fingerprints, polyBERT, applicability domain,
                              reliability, aggregator
  poly_x/training/            code that produced the Tier 2 and Tier 3 heads
  poly_x/data/                the CC BY 4.0 training extract, with attribution
  poly_x/scaffold_split.py    Bemis-Murcko scaffold partitioning
  paper/analysis/             the numbered analysis scripts
  paper/outputs/              archived outputs of a complete run: split index
                              files for every protocol and seed, per-run model
                              results, per-polymer predictions
  tests/                      unit and regression suites
  reproduce.py                one-command reproduction entry point
  environment.lock.txt        exact versions behind every reported number
  requirements-ci.txt         minimal dependency set for the tests
```

## Data

The training collection is the published PolyMetriX curated Tg dataset,
[DOI: 10.5281/zenodo.14980914](https://doi.org/10.5281/zenodo.14980914),
released under CC BY 4.0. No new experimental data were generated. A
two-column extract of 7,367 polymers is vendored at
`poly_x/data/tg_training_data.csv` with attribution, so that the regression
test runs in a bare checkout. See `poly_x/data/README.md`.

SHA-256 of the tracked inputs, split assignments and archived outputs is in
`CHECKSUMS.txt`; verify with `sha256sum -c CHECKSUMS.txt`.

## Quick start

```bash
python examples/predict_example.py
```

## Provenance note on polyBERT weights

The original `kuelumbus/polyBERT` repository was no longer resolvable on the
Hugging Face Hub at the time of writing. A public mirror was used and verified
before use: its CLS vectors reproduce the embedding matrix stored with the
deployed models to a mean cosine of 1.000000 and a maximum absolute
elementwise difference of 0. See `environment.lock.txt`.

## Licence

[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/).
Research, teaching, and use by educational, public research, charitable and
government institutions are permitted purposes. Commercial use is not granted
by these terms; the copyright holders retain all commercial rights and can be
contacted for a commercial licence. See `LICENSE` for the full text.
