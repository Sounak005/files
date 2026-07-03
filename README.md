# Transaction Anomaly Detection

A small end-to-end anomaly detection project on synthetic payment-transaction
data, comparing four detection methods.

## Structure

```
data_generator.py   - builds synthetic transactions with injected anomalies
detectors.py         - Z-Score, IQR, Isolation Forest, Local Outlier Factor
main.py              - runs the pipeline: generate -> detect -> evaluate -> plot
outputs/             - generated CSVs and comparison plot
```

## Data

2000 normal transactions + 60 injected anomalies (~3% contamination rate),
across 4 features:

- `amount` — transaction value
- `hour_of_day` — time of transaction
- `txn_velocity_1h` — transactions by the account in the last hour
- `merchant_risk_score` — merchant category risk (0-1)

Anomalies are injected as three realistic fraud archetypes: large unusual-value
transactions, card-testing bursts (many small txns, high velocity, odd hour),
and high-risk-merchant transactions at odd hours. Ground truth labels exist
only for evaluation — no detector sees them while fitting.

## Methods

| Method | Type | Idea |
|---|---|---|
| Z-Score | Statistical | Flags rows where any feature is >3 std devs from the mean |
| IQR (Tukey fence) | Statistical | Flags rows outside 1.5×IQR of the interquartile range |
| Isolation Forest | Tree ensemble | Anomalies isolate in fewer random splits |
| Local Outlier Factor | Density-based | Flags points in locally sparse neighborhoods |

## Results (this run)

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Z-Score | 0.92 | 0.98 | 0.95 |
| IQR | 0.35 | 1.00 | 0.52 |
| Isolation Forest | 0.97 | 1.00 | 0.98 |
| Local Outlier Factor | 0.40 | 0.42 | 0.41 |

Isolation Forest wins here because it naturally handles multivariate
interactions (e.g., "high velocity AND odd hour together" — not any single
feature in isolation), while Z-Score/IQR only look at one feature at a time.
LOF underperforms because it's density-based and sensitive to differing
feature scales/neighbor count — worth tuning `n_neighbors` if you extend this.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

## Extending this

- Swap in real transaction data (same 4-column schema, or adapt `FEATURE_COLS`)
- Add `IsolationForestDetector.scores()` (already implemented) to rank
  transactions by anomaly severity rather than a hard 0/1 cutoff
- Add an autoencoder-based detector for comparison on higher-dimensional data
- Wrap the winning detector in a FastAPI endpoint for real-time scoring
