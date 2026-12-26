import argparse
import os
import time

import numpy as np

from src.data import load
from src.monitoring import log_prediction, monitor
from src.predict import inputs_for, predict


def main(count, seed, shifted):
    os.environ["TRAFFIC_SOURCE"] = "test"
    rng = np.random.default_rng(seed)
    rows = load("forecast_rows")
    size = rows["athletes"] ** 2 if shifted else np.ones(len(rows))
    weights = np.asarray(size / size.sum())
    for _ in range(count):
        row = rows.iloc[rng.choice(len(rows), p=weights)]
        values = inputs_for(row["noc"], row["sport"])
        values["athletes"] = max(1, int(round(values["athletes"] * (3 if shifted else rng.uniform(0.8, 1.2)))))
        start = time.perf_counter()
        result = predict(row["noc"], row["sport"], values)
        log_prediction(row["noc"], row["sport"], values, result, (time.perf_counter() - start) * 1000)
    monitor.close(timeout=600)
    print(f"Sent {count} test queries" if monitor.enabled and monitor.thread else "W&B is not available: nothing sent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shifted", action="store_true", help="large teams only, to show drift detection")
    args = parser.parse_args()
    main(args.count, args.seed, args.shifted)
