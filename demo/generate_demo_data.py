from pathlib import Path

import numpy as np
import pandas as pd


def create_demo_data(rows=1500, random_state=42, vintage_shift=0.0):
    rng = np.random.default_rng(random_state)
    age = rng.integers(21, 70, rows)
    income = rng.lognormal(
        mean=10.8 - 0.1 * vintage_shift, sigma=0.55, size=rows
    )
    loan_amount = rng.lognormal(
        mean=9.5 + 0.15 * vintage_shift, sigma=0.65, size=rows
    )
    utilization = np.clip(
        rng.beta(2.2, 3.5, rows) + 0.08 * vintage_shift,
        0,
        1,
    )
    late_payments = rng.poisson(0.8, rows)
    employment = np.maximum(
        0, age - rng.integers(20, 45, rows)
    )
    home = rng.choice(
        ["rent", "mortgage", "own"],
        rows,
        p=[0.42, 0.43, 0.15],
    )
    purpose = rng.choice(
        ["debt_consolidation", "home", "auto", "education"],
        rows,
        p=[0.48, 0.2, 0.2, 0.12],
    )
    notes = np.asarray(
        [
            f"{purpose_value.replace('_', ' ')} applicant "
            f"{'stable employment' if years >= 3 else 'new employment'} "
            f"{'previous payment delay' if late else 'clean payment history'}"
            for purpose_value, years, late in zip(
                purpose, employment, late_payments
            )
        ]
    )

    risk = (
        -4.0
        + 3.2 * utilization
        + 0.5 * late_payments
        + 0.000025 * loan_amount
        - 0.000008 * income
        - 0.025 * employment
        + 0.45 * (home == "rent")
        + 0.3 * (purpose == "debt_consolidation")
        + 0.4 * vintage_shift
    )
    probability = 1 / (1 + np.exp(-risk))
    target = rng.binomial(1, probability)
    frame = pd.DataFrame(
        {
            "customer_id": np.arange(100_001, 100_001 + rows),
            "age": age,
            "annual_income": income.round(2),
            "loan_amount": loan_amount.round(2),
            "credit_utilization": utilization.round(4),
            "late_payments": late_payments,
            "employment_years": employment,
            "home_ownership": home,
            "loan_purpose": purpose,
            "application_notes": notes,
            "default_flag": target,
        }
    )
    missing_rows = rng.choice(rows, size=max(1, rows // 25), replace=False)
    frame.loc[missing_rows, "annual_income"] = np.nan
    return frame


if __name__ == "__main__":
    output_directory = Path(__file__).parent / "data"
    output_directory.mkdir(parents=True, exist_ok=True)
    datasets = {
        "demo_credit_data.csv": create_demo_data(1500, 42, 0.0),
        "demo_otv1.csv": create_demo_data(500, 43, -0.15),
        "demo_otv2.csv": create_demo_data(500, 44, 0.35),
    }
    for filename, data in datasets.items():
        output = output_directory / filename
        data.to_csv(output, index=False)
        print(f"Created: {output}")
        print(
            f"  Rows: {len(data):,} | Columns: {data.shape[1]} | "
            f"Target: {data['default_flag'].value_counts().to_dict()}"
        )
