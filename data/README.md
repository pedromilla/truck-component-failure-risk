# Data

## Layout

| Folder | In git | Content |
|---|---|---|
| `raw/` | no | The 11 dataset files as downloaded (about 1.6 GB), each checked against its SHA-256. |
| `interim/` | no | Intermediate tables. |
| `processed/` | no | Parquet tables that pass the data contracts (`make data`). |
| `app/` | **yes** (< 5 MB total) | Precomputed artifacts the app reads (step 5.6). |

## Source and license

| Dataset | Source | License |
|---|---|---|
| SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance, version 3 | Swedish National Data Service (SND), <https://researchdata.se/en/catalogue/dataset/2024-34>, DOI [10.5878/bnh5-ka77](https://doi.org/10.5878/bnh5-ka77) | CC BY 4.0 |

Described in Z. Kharazian, T. Lindgren, S. Magnússon, O. Steinert and O. Andersson Reyna,
"SCANIA Component X dataset: a real-world multivariate time series dataset for predictive
maintenance", *Scientific Data* 12:493 (2025), <https://doi.org/10.1038/s41597-025-04802-6>
(CC BY 4.0). The paper cites the dataset as DOI 10.5878/jvb5-d390, an earlier version.

### Files and checksums

Pinned in `src/fleethealth/ingest.py` (SHA-256 published on researchdata.se); `make data` fails
on a mismatch.

| File | Size | SHA-256 |
|---|--:|---|
| `train_operational_readouts.csv` | 1.14 GiB | `e01cb0bd87dfab4c9dbad215d51d81282fc0d413be96d6f819ea872fb7a3c715` |
| `train_tte.csv` | 337 KiB | `d8c2379ed7c95a575dd869730b2b3b96d660317f49e57de300518ff3b08d53a5` |
| `train_specifications.csv` | 1.03 MiB | `47cc9a67aee19d5e2ee8620fe8e467490b2125bacc7787ce781ce9f3c1f0c38f` |
| `validation_operational_readouts.csv` | 206 MiB | `1e1597eec866588c2ad95eb923555ad719c64b3697d9140f9cec6809349809af` |
| `validation_labels.csv` | 38 KiB | `ad876c95c3696f4cfca2d76212ad6bb3cac6b2d2950a4aeaf218ee8b1548d08c` |
| `validation_specifications.csv` | 226 KiB | `a31e832846538dd7a1829108b69420d9377dcd05d6446d8ac1270a974fc58ae2` |
| `test_operational_readouts.csv` | 205 MiB | `81f2709cd339e0ff561f5fd3188d7f431680e32400bd788814880d7759615ba1` |
| `test_labels.csv` | 38 KiB | `60f923051d4ba1bef4c81166cf9e8ca01daf3b7a29c73016c6f48a23dcfa0223` |
| `test_specifications.csv` | 226 KiB | `40ac8a111f6d5b416107ec1786f639766ecf1293a1c9c0c0dbf24f14c1c5d0e7` |
| `2024_IDA_challenge_v2.pdf` | 226 KiB | `b4261fe713811c9f3c02fe95d01b56f756c181ebec7b1277df36f7fdaeffb87f` |
| `Scania_Component_X.pdf` | 3.13 MiB | `b8450509bc4b11c6a47a70e56cc37b4aaf1a40e6ebcaeef67477c79691123610` |

## Attribution

Data: Scania CV AB and Stockholm University, SCANIA Component X Dataset (SND, CC BY 4.0). Cost
matrix and class windows: IDA 2024 Industrial Challenge (T. Lindgren, CC BY 4.0). This project
converts the CSV files to Parquet and adds window classes for training readouts (below); it does
not change any value.

## What the data is (and is not)

- **One anonymized engine component (Component X)** on Scania trucks in heavy-duty use; 70 / 15 /
  15 % of vehicles at random in train, validation and test.
- **Anonymized and perturbed by the authors:** variable names hidden, values scaled, repair and
  readout frequencies modified, times relative to the start of operation (in anonymous "time
  units"). Patterns are meaningful; physical units and absolute rates are not.
- **Train** has each vehicle's full sequence of readouts and its time to event; **validation and
  test** stop at a randomly chosen readout (the present, for a model in service) and give the
  class of that last readout.

Counts after `make data` (they match the dataset paper):

| Split | Readouts | Vehicles | Labels |
|---|--:|--:|---|
| Train | 1,122,452 | 23,550 | 2,272 repaired (9.6 %), 21,278 censored |
| Validation | 196,227 | 5,046 | class 0: 4,910; 1: 16; 2: 14; 3: 30; 4: 76 |
| Test | 198,140 | 5,045 | class 0: 4,903; 1: 26; 2: 15; 3: 41; 4: 60 |

Missing values are at most 0.86 % of any column; no value is negative. A training vehicle has a
median of 43 readouts (5 to 303).

## Window classes and cost (IDA 2024 challenge)

The class of a readout is the time window before the failure (repair) of Component X:

| Class | Time units before failure |
|--:|---|
| 0 | more than 48 (or no failure) |
| 1 | 48 to 24 |
| 2 | 24 to 12 |
| 3 | 12 to 6 |
| 4 | 6 to 0 |

The challenge evaluates one prediction per vehicle (its last readout) with this cost matrix,
defined by Scania's experts; `src/fleethealth/costs.py` copies it:

| Actual \ Predicted | 0 | 1 | 2 | 3 | 4 |
|---|--:|--:|--:|--:|--:|
| 0 | 0 | 7 | 8 | 9 | 10 |
| 1 | 200 | 0 | 7 | 8 | 9 |
| 2 | 300 | 200 | 0 | 7 | 8 |
| 3 | 400 | 300 | 200 | 0 | 7 |
| 4 | 500 | 400 | 300 | 200 | 0 |

Above the diagonal (an alarm too early or without failure) is an unnecessary workshop check;
below it (a failure missed or flagged too late) is a breakdown or a replanned transport mission.

**Assumptions made here** (`costs.readout_class`): the challenge does not say which side of each
edge is closed, so a window includes its upper edge (6 belongs to class 4, 12 to class 3, …).
Training readouts of censored vehicles are class 0 when more than 48 units remain to the end of
the study and unknown otherwise, since the component may fail right after the study ends:
203,137 of the 1,122,452 training readouts are unknown, 893,575 are class 0 and 25,740 fall in
classes 1 to 4.

## Data dictionary

`processed/{train,validation,test}_readouts.parquet`: one row per vehicle and readout, sorted.

| Column | Type | Description |
|---|---|---|
| `vehicle_id` | int | Anonymous vehicle id, shared by all files of a split. |
| `time_step` | float | Time units since the start of operation with Component X. |
| `171_0`, `666_0`, `427_0`, `837_0`, `309_0`, `835_0`, `370_0`, `100_0` | float | Eight numerical counters, mostly cumulative. |
| `167_0`…`167_9`, `272_0`…`272_9`, `291_0`…`291_10`, `158_0`…`158_9`, `459_0`…`459_19`, `397_0`…`397_35` | float | Six histograms (10, 10, 11, 10, 20 and 36 bins): each bin accumulates a quantity under a range of conditions, open-ended at both ends. |

`processed/train_tte.parquet`: `vehicle_id`, `length_of_study_time_step` (float, time units
observed) and `in_study_repair` (1 if Component X was repaired, for the first time, at that time;
0 if not repaired during the study: censored).

`processed/{split}_specs.parquet`: `vehicle_id` and `Spec_0`…`Spec_7`, anonymized categorical
specifications (engine type, wheel configuration and others) with values `Cat0`, `Cat1`, ….

`processed/{validation,test}_labels.parquet`: `vehicle_id` and `class_label` (0 to 4) of the
vehicle's last readout.

Contracts live in `src/fleethealth/schemas.py` (pandera on Polars): unique ids, one readout per
vehicle and time step, classes 0 to 4, repairs 0 or 1, specifications `Cat<n>`.

### Features at a cut point (`make features`)

A cut point is a readout taken as "the present". Every feature uses only the vehicle's readouts up
to it (`src/fleethealth/features.py`; a test changes all later readouts and checks that the
features do not move). Missing values are carried forward within the vehicle, since the
variables are cumulative.

| Group | Features (per variable) |
|---|---|
| 8 counters | last value; average rate (value / age); slope over the last 10 and 40 time units; acceleration (slope of the last 40 minus the 40 before, per unit) |
| 6 histograms | total; mean and standard deviation of the normalized bin index (0 to 1); upper-tail share (top fifth of bins); mean bin and upper tail of the increments over the last 40 units |
| History | age (`time_step`), readouts so far, time since the previous readout |
| Specifications | `spec_0`…`spec_7` as integer codes (`Cat12` → 12) |

87 model inputs in all. Look-backs that reach before the first readout are null (for example the
acceleration needs 80 units of history); tree models use nulls as such.

`processed/features_train.parquet`: 315,932 cut points of the 23,550 training vehicles: every
readout of the 2,272 repaired vehicles (they carry the rare classes) and up to 10 random readouts
of each censored vehicle. Targets: `duration` (time units from the cut to the repair or the end of
the study), `event` (1 repaired), `window_class` (0 to 4, null when unknown) and `weight`
(1 / cut points of the vehicle, so each vehicle weighs 1, as in validation and test). Known
classes: 0: 233,148; 1: 12,503; 2: 6,179; 3: 3,200; 4: 3,858; unknown: 57,044.

`processed/features_{validation,test}.parquet`: one row per vehicle at its last readout, with the
published `window_class`.

**The validation and test cut points are not uniform over readouts.** If the last readout had
been drawn uniformly, class 1 (a 24-unit window) would be about three times as common as class 4
(a 6-unit window): training readouts are about as dense in both (12,503 in class 1 and 3,858 in
class 4). Validation has 16 vehicles in class 1 and 76 in class 4 (test: 26 and 60), so the
organizers favored readouts close to the failure. Training weights reproduce a uniform cut;
probabilities will be calibrated on validation (step 5.4) and test stays untouched until the end.

### Survival outputs (`make train`)

`processed/km_curves.parquet`: Kaplan-Meier survival of time to repair on a grid of 5 time units
(`t`, `survival`, `lower`, `upper`) for the fleet and for each specification category with 200+
vehicles (`spec`, `category`, `vehicles`, `repairs`).
`processed/predictions_validation_baselines.parquet`: for each validation vehicle, the five
window-class probabilities of the fleet Weibull (`weibull_p0`…`weibull_p4`), the logistic
regression (`logistic_p*`) and the landmark Cox model (`cox_p*`). Summary:
[`reports/survival.md`](../reports/survival.md).

### Model outputs (`make evaluate`)

`processed/predictions_{validation,test}.parquet`: per vehicle, `window_class` and the five
calibrated class probabilities of each model (`{model}_p0`…`{model}_p4`, models `lightgbm`,
`xgboost_aft`, `rsf`, `cox`, `logistic`, `weibull`). Calibration is a prior shift (one bias per
class on the log-probabilities) fitted on validation, because validation and test cut vehicles
closer to the failure than the training cut points.

`processed/cox_contributions.parquet`: per validation and test vehicle, the contribution of each
covariate to the Cox log hazard (coefficient x standardized value, the exact SHAP value of a
linear model). `processed/shap_lightgbm.parquet`: TreeSHAP contributions of LightGBM to the
log-odds of class 4 versus class 0, with `base`. Summary: [`reports/models.md`](../reports/models.md).

### Decision outputs (`make evaluate`)

`processed/decision_threshold_curve.parquet`: for the Cox and logistic models, validation and
test, and each `threshold` on P(failure within 48 time units): `inspections`, `expected_cost`
(from the calibrated probabilities), `realized_cost` (challenge cost with the labels),
`failures_caught`, `failures` and `false_alarms`.
`processed/decision_capacity_curve.parquet`: the same per workshop `capacity` (at most k
inspections, highest expected saving first). Summary: [`reports/decision.md`](../reports/decision.md).

### App tables (`data/app/`, versioned)

| File | Content |
|---|---|
| `fleet.parquet` | The 5,045 test vehicles at their last readout: calibrated Cox probabilities `p0`…`p4`, expected `saving` of an inspection, suggested `alarm_class`, `inspect` (positive saving), `rank`, `window_class` (what happened), age, readouts and specification codes. |
| `contributions.parquet` | Per test vehicle, its 10 largest contributions to the Cox log hazard (`feature`, `value`) and the sum of the rest (`feature` = `rest`). |
| `km.parquet` | Kaplan-Meier curves of the fleet and of each specification category. |
| `metrics.json` | Figures from `reports/*.json` and the published comparison numbers (Dimidov et al., arXiv:2606.12486, not recomputed). |

The app recomputes decisions for other costs and capacities from `fleet.parquet`; it never
trains.

## Synthetic data and assumptions

- No synthetic data.
- The test labels are public: test is kept for the final evaluation only; model choices use
  cross-validation on train and the validation set.
