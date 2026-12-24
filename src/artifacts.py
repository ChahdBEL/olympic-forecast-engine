import shutil
import tempfile
from pathlib import Path

import wandb

from src.data import PROCESSED, RAW, ROOT

PROJECT = "olympic-forecast"


def log_datasets():
    with tempfile.TemporaryDirectory() as folder, wandb.init(project=PROJECT, job_type="data") as run:
        processed = wandb.Artifact("processed-data", type="dataset")
        processed.add_dir(str(PROCESSED))
        processed.add_file(str(ROOT / "data" / "noc_countries.csv"))
        run.log_artifact(processed)

        archive = shutil.make_archive(str(Path(folder) / "raw-data"), "zip", RAW)
        raw = wandb.Artifact("raw-data", type="dataset")
        raw.add_file(archive)
        run.log_artifact(raw)


if __name__ == "__main__":
    log_datasets()
