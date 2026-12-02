from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
SIZES = [10_000, 100_000, 500_000, 1_000_000]
OUTPUT_DIR = Path("dataset/synthetic")

def generate_dataset(n, rng):
    proportions = [0.35, 0.30, 0.20, 0.15]
    groups = rng.choice(4, size=n, p=proportions)

    parameters = [
        ((3.4, 0.45), (1.0, 0.55), (3.2, 0.55)),
        ((2.6, 0.50), (2.0, 0.60), (4.0, 0.60)),
        ((4.0, 0.40), (0.5, 0.45), (2.4, 0.50)),
        ((2.2, 0.55), (2.8, 0.50), (4.8, 0.65)),
    ]

    rfm = np.zeros((n, 3), dtype=np.float64)

    for group, (r_param, f_param, m_param) in enumerate(parameters):
        mask = groups == group
        count = mask.sum()
        if count:
            rfm[mask, 0] = rng.lognormal(*r_param, count)
            rfm[mask, 1] = rng.lognormal(*f_param, count)
            rfm[mask, 2] = rng.lognormal(*m_param, count)

    rfm = np.log1p(rfm)
    rfm = (rfm - rfm.mean(axis=0)) / rfm.std(axis=0)

    return rfm

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for n in SIZES:
        rng = np.random.default_rng(SEED)
        data = generate_dataset(n, rng)

        df = pd.DataFrame(
            data,
            columns=["Recency", "Frequency", "Monetary"]
        )
        df.insert(0, "CustomerID", range(1, n + 1))

        output_file = OUTPUT_DIR / f"customer_rfm_{n}.csv"
        df.to_csv(output_file, index=False, float_format="%.8f")

        print(f"Created: {output_file} | rows={n} | columns=4")

    print("\nSynthetic dataset generation completed.")

if __name__ == "__main__":
    main()
