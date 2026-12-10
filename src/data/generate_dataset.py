import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def generate_synthetic(n_rows: int, fraud_rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, size=(n_rows, 28))
    for i in range(28):
        data[:, i] += i * 0.015
    latent = np.abs(data[:, 0]) + 1.2 * data[:, 12] - 0.8 * data[:, 22]
    fraud_count = int(n_rows * fraud_rate)
    fraud_idx = np.argpartition(latent, -fraud_count)[-fraud_count:]
    target = np.zeros(n_rows, dtype=int)
    target[fraud_idx] = 1
    data[fraud_idx] += rng.normal(1.5, 0.8, size=(fraud_count, 28))
    frame = pd.DataFrame(data, columns=[f"V{i}" for i in range(1, 29)])
    frame.insert(0, "Time", rng.integers(0, 172800, n_rows))
    frame["Amount"] = np.round(rng.lognormal(3.5, 1.1, n_rows), 2)
    frame["Class"] = target
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-kaggle", action="store_true")
    args = parser.parse_args()
    params = yaml.safe_load(Path("params.yaml").read_text())
    output = Path("data/raw/creditcard.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.use_kaggle:
        raise SystemExit("Run: kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip")
    frame = generate_synthetic(
        params["data"]["synthetic_rows"], params["fraud_rate"], params["seed"]
    )
    frame.to_csv(output, index=False)
    print(f"Wrote {len(frame):,} rows to {output}")


if __name__ == "__main__":
    main()
