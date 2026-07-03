"""
Generates synthetic payment-transaction data with injected anomalies.

Features:
    amount              - transaction amount ($)
    hour_of_day         - hour transaction occurred (0-23)
    txn_velocity_1h     - number of transactions by same account in last hour
    merchant_risk_score - 0-1 risk score of merchant category

Ground truth label `is_anomaly` is kept aside for evaluation only —
detectors never see it during fitting.
"""

import numpy as np
import pandas as pd


def generate_transactions(n_normal: int = 2000, n_anomalies: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Normal transactions ----
    normal_amount = rng.lognormal(mean=3.5, sigma=0.6, size=n_normal)          # ~$30-$100 typical
    normal_hour = rng.normal(loc=14, scale=4, size=n_normal).clip(0, 23)        # daytime-heavy
    normal_velocity = rng.poisson(lam=1.2, size=n_normal)                       # low transaction velocity
    normal_risk = rng.beta(a=2, b=8, size=n_normal)                             # mostly low-risk merchants

    normal_df = pd.DataFrame({
        "amount": normal_amount,
        "hour_of_day": normal_hour,
        "txn_velocity_1h": normal_velocity,
        "merchant_risk_score": normal_risk,
        "is_anomaly": 0,
    })

    # ---- Anomalies (mix of anomaly patterns, like real fraud) ----
    n_a = n_anomalies
    types = rng.integers(0, 3, size=n_a)  # 3 anomaly archetypes

    amounts, hours, velocities, risks = [], [], [], []
    for t in types:
        if t == 0:
            # Large, unusual-value transaction
            amounts.append(rng.uniform(1500, 5000))
            hours.append(rng.normal(14, 4))
            velocities.append(rng.poisson(1.2))
            risks.append(rng.beta(2, 8))
        elif t == 1:
            # Card-testing burst: many small txns, high velocity, odd hour
            amounts.append(rng.uniform(1, 15))
            hours.append(rng.uniform(1, 5))
            velocities.append(rng.integers(8, 20))
            risks.append(rng.beta(2, 8))
        else:
            # High-risk merchant, odd hour, moderately large amount
            amounts.append(rng.uniform(200, 900))
            hours.append(rng.uniform(0, 4))
            velocities.append(rng.poisson(2))
            risks.append(rng.beta(8, 2))

    anomaly_df = pd.DataFrame({
        "amount": amounts,
        "hour_of_day": np.clip(hours, 0, 23),
        "txn_velocity_1h": velocities,
        "merchant_risk_score": risks,
        "is_anomaly": 1,
    })

    df = pd.concat([normal_df, anomaly_df], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle
    df["txn_id"] = [f"TXN{i:05d}" for i in range(len(df))]
    return df[["txn_id", "amount", "hour_of_day", "txn_velocity_1h", "merchant_risk_score", "is_anomaly"]]


if __name__ == "__main__":
    data = generate_transactions()
    data.to_csv("transactions.csv", index=False)
    print(f"Generated {len(data)} transactions ({data['is_anomaly'].sum()} anomalies)")
