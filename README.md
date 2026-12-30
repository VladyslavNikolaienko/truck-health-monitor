# Truck Health Monitor

**Українською:** незалежний демонстраційний проєкт на реальних відкритих даних Scania. Показує, як можна визначити пріоритети перевірки вантажівок за обмежених ресурсів. Це не готовий продукт і не підтвердження економії на реальному автопарку. Інтерфейс українською; у калькуляторі початкові 1 000 грн за перевірку — умовний приклад, а не ринкова ціна.

**Independent predictive-maintenance research using real heavy-duty vehicle readouts.**

This browser-based application analyses the official historical test set of the SCANIA Component X Dataset and runs a fitted five-class model on compatible CSV inputs. It requires no paid API, server, or backend. It is not affiliated with Scania or any employer.

**Live application:** https://vladyslavnikolaienko.github.io/truck-health-monitor/

## What it does

The interface starts with a business decision: how many trucks can you inspect, and which should be checked first? Technical research and model details are available separately.

- Fleet-level summary and inspection priorities for 5,045 test vehicles.
- Vehicle-level history: 198,140 actual observations, all 105 numeric source columns, eight anonymised specifications, and point-in-time model scores.
- Interactive inspection-capacity simulation using ranking alone (reference labels evaluate, never select). At 20% capacity, the ranking includes 78 of 142 reference events in 1,009 selected vehicles, compared with 28.4 events expected from a random selection of the same size. This is a historical comparison, not a measured operational or financial benefit.
- Fleet scenario calculator: adjustable fleet size, inspection count and cost assumptions (EUR, USD, UAH or GBP). Observed historical event rates are scaled to the hypothetical inspection count; results are not financial projections, verified savings or real diagnosis counts.
- Interactive replay of three actual test cases (final alert with a repair, alert without a recorded repair, missed repair). Scores use observations only up to the selected step; the reference label is revealed only after the final step. Cases are intentionally chosen to demonstrate strengths and errors, not estimate performance.
- Truck-level score history and a local sensitivity view showing how masking anonymous signal families changes the score; this does not establish a physical cause.
- Transparent model performance, 105-parameter audit, grouped permutation importance and source links.
- Local CSV inference and downloadable results. No uploads to a server.

## Model and evidence

The deployed V1 is a histogram gradient boosting classifier, with 522 point-in-time features. Models and decision penalty scales were selected on the official validation data; the test set was then scored. The cost-optimal action is different from the most likely class. Anonymised units do not correspond to hours, days or mileage.

| Official test metric | Value |
|---|---:|
| Test vehicles | 5,045 |
| Recorded near-term repair/replacement events | 142 |
| ROC AUC | 0.757 |
| Average precision | 0.0875 |
| Alert precision | 8.1% |
| Event recall | 54.2% |
| True alerts / alerts without a reference event / missed events | 77 / 877 / 65 |
| Abstract benchmark penalty | 35,036 vs 56,100 for never alert |
| Relative penalty reduction | 37.55% |

V2 explored additional temporal features, alternative models, and ensembles. On a locked internal holdout (4,710 vehicles), V1 refit and the validation-selected ensemble each detected 68 of 116 reference events when selecting the top 707 vehicles; the ensemble did not improve on that baseline. We retain V1 rather than claim a false improvement. See `research/v2-results.json`.

The JavaScript model is an actual inference implementation of the fitted Python model. On all 5,045 official test vehicles, numeric output agreed within 4.44e-16 with saved Python scores, with zero changed priorities. Two real sample CSV vehicles also matched. Run `node tests/verify.mjs` to reproduce. Scenario calculations also have independent assertions in `node tests/business_test.mjs`.

**Limitations:** recorded repairs are not necessarily failures; class zero is not proof of health; model outputs are uncalibrated scores, not real-world probabilities. The component and sensor identities are anonymised. The benchmark cost is an abstract penalty, not monetary savings. No external validation or real-world roadworthiness inference. This is research, not an operational safety or maintenance recommendation.

## Data and attribution

Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z., & Magnússon, S. SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance, version 3. Scania CV AB / Swedish National Data Service. [DOI 10.5878/bnh5-ka77](https://doi.org/10.5878/bnh5-ka77). [Dataset catalogue](https://researchdata.se/en/catalogue/dataset/2024-34/3). [Data descriptor](https://doi.org/10.1038/s41597-025-04802-6).

Source data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo data are the official test readouts/specifications, transformed to compressed float32 chunks, associated with reference labels and computed scores. The two sample CSVs are unmodified selected vehicle records in re-exported CSV form. All derived data retain the attribution. The source anonymises vehicle and component identifiers; no private employer data is included.

## Local use

Serve the repository from its root:

```sh
python -m http.server 8000
```

Open http://localhost:8000. A modern browser needs support for ES modules and DecompressionStream. GitHub Pages serves the static files without a build.

To regenerate browser data, download the original `test_operational_readouts.csv` and `test_specifications.csv` from the catalogue into a local folder, install the pinned packages in `research/requirements.txt`, and run:

```sh
python scripts/build_data.py /path/to/scania-data
node tests/verify.mjs
```

The recovered training scripts under `research/` are historical research sources; they expect the original nine CSVs in `scania-data` and a working directory with `vhi-research/` and `vhi-research/benchmark/`. They are provided for auditability, not needed for use of the site. The selected fitted model is included as a Python joblib file (only load trusted joblib files). The original training data are not redistributed here.

## Project

Maintained by **Vladyslav Nikolaienko**. Independent research. All data sources and experimental limitations are explicitly identified.
