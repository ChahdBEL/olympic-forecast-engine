import wandb

from src.data import PROCESSED, ROOT, RAW

PROJECT = "olympic-forecast"


def log_datasets():
    with wandb.init(project=PROJECT, job_type="data") as run:
        raw = wandb.Artifact("raw-data", type="dataset")
        raw.add_dir(str(RAW))
        run.log_artifact(raw)

        processed = wandb.Artifact("processed-data", type="dataset")
        processed.add_dir(str(PROCESSED))
        processed.add_file(str(ROOT / "data" / "noc_countries.csv"))
        run.log_artifact(processed)


if __name__ == "__main__":
    log_datasets()
