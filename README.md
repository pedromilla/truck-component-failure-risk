# FleetHealth — which trucks to inspect before an engine component fails

[![CI](https://github.com/pedromilla/truck-component-failure-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/pedromilla/truck-component-failure-risk/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![License: MIT](https://img.shields.io/badge/license-MIT-A4521B)

*[Versión en español](README.es.md)*

> **Disclaimer.** Real Scania data that its authors anonymized and perturbed: the component, the
> variables and the time unit are hidden. Results describe patterns, not physical causes, and
> costs are the relative units of the IDA 2024 Industrial Challenge.

![Animated demo: the app ranks trucks by the expected saving of an inspection, recomputes the fleet cost with other prices and workshop capacity, explains one truck's risk and shows the component's survival curve.](reports/figures/demo.gif)

## TL;DR

<!-- results:tldr:start -->
- **Pain:** a failure of the component on the road costs 200 to 500 units of Scania's challenge, against 7 to 10 for an unnecessary check; inspecting by age does not help (fleet Weibull: 57,836, more than never inspecting: 56,100).
- **Model:** a landmark Cox model on sensor features up to the cut point, chosen on validation and tested once on 5,045 unseen vehicles: cost **36,867** (34.3% below never inspecting; logistic baseline 44,453). The best published result on the same test set is 36,724. The component wears out (Weibull beta = 2.40).
- **Decision:** inspect when the expected cost of not inspecting exceeds the cost of the check: 49.5% of the fleet (2,498 of 5,045 vehicles), 111 of 142 failures caught; if the workshop cannot cope, inspect the riskiest up to its capacity (in the app, as a share of the fleet and checks a day).
<!-- results:tldr:end -->

## In plain words

<!-- results:plain:start -->
**The problem.** If the component fails on the road, the truck stops and the transport has to be replanned: in Scania's challenge that costs 200 to 500 units, against 7 to 10 for a check that turns out unnecessary. Calendar maintenance replaces healthy parts or comes too late.

**The usual method** is to inspect by age or mileage, or not at all until something fails.

**What FleetHealth does.** From each truck's sensor readouts it estimates the probability that the component fails within the next 6, 12, 24 or 48 time units, and recommends a check when the expected cost of skipping it exceeds the cost of the check.

**Result on 5,045 trucks the model never saw.** The total cost falls from 56,100 (never inspect) to **36,867** (34.3% less), inspecting 2,498 trucks and catching 111 of 142 failures. Inspecting by age alone costs 57,836, more than never inspecting. The best published result on the same test set and cost table is 36,724.
<!-- results:plain:end -->

## Live demo

- **App (Streamlit Community Cloud):** https://fleethealth.streamlit.app/
- **Static backup (Quarto report on GitHub Pages):**
  https://pedromilla.github.io/truck-component-failure-risk/

Both read precomputed results from `data/app/` and never train; the interface is in Spanish.
Deployment steps (in Spanish): [`docs/deploy.md`](docs/deploy.md).

### Using the demo (5 minutes, no expertise needed)

1. Read the **«Guía rápida»** (quick guide): the problem, why the approach pays off, key words.
2. **1. Qué camiones revisar** (which trucks to inspect): the ranking by expected saving and a
   heatmap of when each truck's component would fail.
3. **2. Costos y capacidad del taller** (costs and workshop capacity): set your own costs and
   capacity as a share of the fleet; the fleet cost curve and the optimum are recomputed, and
   «Llevarlo a tu taller» turns the share into checks a day for a given fleet.
4. **3. Por qué este camión** (why this truck): the features that raise or lower its risk.
5. **4–5. Component life and results:** Kaplan-Meier and Weibull curves, and the comparison
   with baselines and published results.

Each section opens with its conclusion in one sentence. Next to each chart, «Cómo leerlo» (how
to read it) sums it up in three points and «Más detalle» (more detail) explains it in full.

## Data and license

| Source | License | Use |
|---|---|---|
| SCANIA Component X Dataset, v3 (Scania CV AB and Stockholm University; SND, DOI [10.5878/bnh5-ka77](https://doi.org/10.5878/bnh5-ka77)) | CC BY 4.0 | Readouts, specifications, repairs, labels |
| IDA 2024 Industrial Challenge (T. Lindgren) | CC BY 4.0 | Window classes and cost matrix |

23,550 training trucks (2,272 repairs of Component X), 5,046 validation and 5,045 test trucks;
14 anonymized variables (8 counters, 6 histograms) and 8 categorical specifications. Every file
is pinned to its published SHA-256. Sources, checksums, classes, costs and dictionary:
[`data/README.md`](data/README.md). Dataset paper: Kharazian et al., *Scientific Data* 12:493
(2025).

## Approach

```mermaid
flowchart LR
  A[Readouts, specs<br/>and repairs] --> B[Features at a cut point<br/>past readouts only]
  B --> C[Survival: Kaplan-Meier,<br/>Weibull, landmark Cox]
  B --> D[LightGBM, XGBoost AFT,<br/>Random Survival Forest]
  C --> E[GroupKFold by vehicle,<br/>calibration on validation]
  D --> E
  E --> F[Window probabilities:<br/>6, 12, 24, 48 time units]
  F --> G[Lowest expected cost<br/>and workshop capacity]
  G --> H[Test, scored once]
```

1. **Features** (`features.py`): counters' level, rate, slopes and acceleration; histogram
   moments and recent conditions; age and specifications, from readouts up to the cut only.
2. **Survival** (`survival.py`): Kaplan-Meier by specification with log-rank tests; fleet
   Weibull; landmark Cox on weighted cut points.
3. **Models** (`models.py`): fixed settings, 5-fold GroupKFold by vehicle (Uno's C, integrated
   Brier score, time-dependent AUC, challenge cost), prior-shift calibration on validation
   (whose cut points favor readouts near the failure), SHAP and exact Cox contributions.
4. **Decision** (`decision.py`): inspect when the expected cost of not inspecting exceeds the
   cost of the check, capped by the workshop's capacity. Each test truck is seen once, at its
   own moment, so capacity is a share of the fleet (checked when trucks come in for service),
   not trucks a day.

## Results vs baseline

<!-- results:tables:start -->
### Test: 5,045 unseen vehicles

IDA 2024 challenge cost (lower is better); each vehicle gets the decision with the lowest expected cost from probabilities calibrated on validation; test scored once.

| Model | Test cost | Inspections | AUC imminent | Uno's C (CV) |
|---|--:|--:|--:|--:|
| Landmark Cox PH (chosen on validation) | **36,867** | 2,498 | 0.698 | 0.641 |
| Random Survival Forest | 40,955 | 2,421 | 0.660 | 0.489 |
| Baseline: logistic regression on the last readout | 44,453 | 1,585 | 0.633 | 0.499 |
| XGBoost survival:aft | 49,726 | 1,127 | 0.580 | 0.524 |
| LightGBM multiclass | 51,344 | 964 | 0.581 | 0.503 |
| Baseline: fleet Weibull (age only) | 57,836 | 2,416 | 0.434 | 0.265 |
| Never inspect | 56,100 | 0 | — | — |

Published results on the same test set and cost table ([Dimidov et al., 2026](https://arxiv.org/abs/2606.12486); not recomputed here, protocols not identical):

- Dimidov et al. 2026, CatBoost (best on test): 36,724.
- Dimidov et al. 2026, XGBoost (chosen on validation): 37,733.
- Zhong and Wang 2024, Bi-LSTM (as cited by Dimidov et al.): 39,123.
- Parton et al. 2024, GNN (as cited by Dimidov et al.): 47,612.
- Carpentier et al. 2024, XGBoost (as cited by Dimidov et al.): 49,671.
<!-- results:tables:end -->

Full reports: [`reports/models.md`](reports/models.md),
[`reports/decision.md`](reports/decision.md), [`reports/survival.md`](reports/survival.md) and
the [model card](reports/model_card.md).

**Honest comparison with the literature.** The published numbers come from Dimidov,
Jafarnejad and Frank (arXiv:2606.12486, 2026), who also cite the IDA 2024 entries. Their best
test cost (CatBoost, 36,724) belongs to a model they did not select on validation; the one they
selected (XGBoost) scores 37,733. This project's Cox model, selected and calibrated on
validation and scored once on test, lands at the same level. The protocols differ (features,
calibration, model choice), so this is a sanity check, not a leaderboard. One finding goes
against the usual expectation: here the gradient-boosted trees did not beat a linear survival
model; `reports/models.md` explains what was and was not checked.

## Reproduce

```bash
make setup     # Python 3.11/3.12
make data      # download the dataset (~1.6 GB, checksums) and build Parquet tables
make features  # features at cut points
make train     # survival analysis and baselines
make evaluate  # models (~30 min on 4 cores), decision, app tables, generated docs
make figures   # PNG charts for the README (needs Chrome or Chromium)
make app       # Streamlit app on data/app/
make test lint
```

`make all` runs data, features, train and evaluate. Seeds are fixed (42).

## How I would do it with real signals

The variables are anonymized, so the project describes patterns (a counter growing faster than
usual, a histogram shifting to its upper bins) and never claims a physical cause. With a fleet's
own data:

- **Named signals:** oil temperature and pressure, hours at full load, fault codes; review each
  pattern with engineers and drop those without physical sense.
- **Own costs:** the real price of a check, a tow, a day off the road and a late delivery, in
  place of the challenge's matrix; the app already recomputes the decision with other costs.
- **Monitoring:** recompute the risk at every readout, measure monthly whether alerts preceded
  real failures, and retrain when the fleet or the duty cycle changes.

## Limitations, bias and ethics

- **Perturbed data:** values were scaled and frequencies modified by the data owners;
  absolute rates and time units are not interpretable.
- **One snapshot:** each test vehicle is scored at one (random) readout; a fleet in service would
  be scored repeatedly.
- **Cut-point shift:** validation and test cut vehicles closer to the failure than a uniform cut;
  calibrating on validation assumes a deployed fleet looks like them.
- **Modest discrimination:** the AUC for an imminent failure is about 0.70; the value comes from
  the asymmetric costs, so most inspections find a healthy component (as the cost matrix
  intends).
- **No people involved:** vehicles are anonymous; decisions affect maintenance, not drivers.

## Next steps

- Score every readout of a vehicle (risk over time) and alert on changes, not only levels.
- Cost-sensitive training (the challenge cost as the loss) and conformal intervals.
- An stlite calculator of the decision rule.

Code under the [MIT License](LICENSE) © Pedro Milla. Data keeps its original license.
