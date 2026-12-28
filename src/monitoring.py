import atexit
import hashlib
import netrc
import os
import queue
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import PROJECT
from src.data import ROOT, load
from src.features import model_table
from src.predict import MODEL_FILE, bundle

MODEL_NAME = "medal-model"
LOGS_PER_MINUTE = 30
INPUTS = ["athletes", "delegation", "events", "medals_prev1", "medals_prev2", "medals_prev3", "gold_prev1", "host"]
PREDICTION_COLUMNS = ["time", "id", "source", "noc", "sport"] + INPUTS + [
    "probability", "expected", "latency_ms", "model_version", "status"]
FEEDBACK_COLUMNS = ["time", "prediction_id", "source", "noc", "sport", "probability", "vote"]
BINS = {
    "athletes": [0, 1, 2, 4, 8, 16, np.inf],
    "delegation": [0, 10, 30, 80, 200, 400, np.inf],
    "events": [0, 4, 8, 12, 18, 30, np.inf],
    "medals_prev1": [0, 1, 2, 3, 5, np.inf],
    "probability": [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.001],
}
WINDOW = 100
MINIMUM_FOR_DRIFT = 20


def traffic_source():
    return os.environ.get("TRAFFIC_SOURCE") or ("live" if os.environ.get("RENDER") else "test")


def model_version():
    if not MODEL_FILE.exists():
        return "missing"
    return f"{MODEL_NAME}+{hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:8]}"


def known_noc(noc):
    code = str(noc or "").strip().upper()
    codes = set(pd.read_csv(ROOT / "data" / "noc_countries.csv")["noc"]) | set(load("panel")["noc"])
    return code if code in codes else "OTHER"


def known_sport(sport):
    name = str(sport or "").strip()
    return name if name in bundle()["sports"] else "OTHER"


class RateLimit:
    def __init__(self, limit, seconds):
        self.limit, self.seconds = limit, seconds
        self.times = deque()
        self.lock = threading.Lock()

    def allow(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            while self.times and now - self.times[0] >= self.seconds:
                self.times.popleft()
            if len(self.times) >= self.limit:
                return False
            self.times.append(now)
            return True


limiter = RateLimit(LOGS_PER_MINUTE, 60)


def has_credentials():
    if os.environ.get("WANDB_API_KEY") or os.environ.get("WANDB_MODE") == "offline":
        return True
    for name in [".netrc", "_netrc"]:
        path = Path.home() / name
        if path.exists():
            try:
                hosts = netrc.netrc(path).hosts
            except (netrc.NetrcParseError, OSError):
                continue
            if any("wandb" in host or "coreweave" in host for host in hosts):
                return True
    return False


def shares(values, edges):
    counts = np.histogram(np.asarray(values, dtype=float), bins=edges)[0].astype(float)
    return np.clip(counts / max(counts.sum(), 1), 1e-4, None)


def psi(reference, current, edges):
    expected, actual = shares(reference, edges), shares(current, edges)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def reference_data():
    table = model_table(load("panel"))
    reference = {name: table[name].to_numpy() for name in BINS if name != "probability"}
    reference["probability"] = load("forecast_rows")["probability"].to_numpy()
    return reference


def drift(reference, recent):
    scores = {f"drift/psi_{name}": psi(reference[name], [row[name] for row in recent], edges)
              for name, edges in BINS.items()}
    scores["drift/psi_max"] = max(scores.values())
    return scores


class Monitor:
    def __init__(self):
        self.events = queue.Queue(maxsize=1000)
        self.thread = None
        self.lock = threading.Lock()
        self.enabled = True

    def send(self, kind, payload):
        try:
            if os.environ.get("MONITORING") == "off" or not self.enabled or not has_credentials():
                return False
            with self.lock:
                if self.thread is None:
                    self.thread = threading.Thread(target=self.work, daemon=True)
                    self.thread.start()
                    atexit.register(self.close)
            self.events.put_nowait((kind, payload))
            return True
        except Exception as error:
            print(f"Monitoring skipped: {error}")
            return False

    def close(self, timeout=60):
        if self.thread and self.thread.is_alive():
            self.events.put(None)
            self.thread.join(timeout)

    def work(self):
        try:
            import wandb

            run = wandb.init(
                project=PROJECT, job_type="inference", name=f"inference-{traffic_source()}-{uuid.uuid4().hex[:6]}",
                config={"model_version": model_version(), "source": traffic_source()},
                settings=wandb.Settings(console="off", save_code=False, disable_git=True, x_disable_stats=True,
                                        init_timeout=60),
            )
            predictions = wandb.Table(columns=PREDICTION_COLUMNS, log_mode="INCREMENTAL")
            feedback = wandb.Table(columns=FEEDBACK_COLUMNS, log_mode="INCREMENTAL")
            reference = reference_data()
        except Exception as error:
            print(f"Monitoring disabled: {error}")
            self.enabled = False
            return

        recent = deque(maxlen=WINDOW)
        counts = {"ok": 0, "error": 0, "up": 0, "down": 0}
        while True:
            event = self.events.get()
            if event is None:
                break
            try:
                kind, payload = event
                if kind == "prediction":
                    predictions.add_data(*[payload.get(column) for column in PREDICTION_COLUMNS])
                    ok = payload["status"] == "ok"
                    counts["ok" if ok else "error"] += 1
                    row = {"predictions": predictions, "latency_ms": payload["latency_ms"],
                           "monitoring/predictions": counts["ok"], "monitoring/errors": counts["error"]}
                    if ok:
                        recent.append(payload)
                        row.update({"probability": payload["probability"], "expected_medals": payload["expected"]})
                        if len(recent) >= MINIMUM_FOR_DRIFT:
                            row.update(drift(reference, recent))
                else:
                    feedback.add_data(*[payload.get(column) for column in FEEDBACK_COLUMNS])
                    counts[payload["vote"]] += 1
                    row = {"feedback": feedback, "feedback/up": counts["up"], "feedback/down": counts["down"],
                           "feedback/approval_rate": counts["up"] / (counts["up"] + counts["down"])}
                run.log(row)
            except Exception as error:
                print(f"Monitoring event skipped: {error}")
        try:
            run.finish()
        except Exception as error:
            print(f"Monitoring did not close cleanly: {error}")


monitor = Monitor()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_prediction(noc, sport, values, result, latency_ms, send=True):
    record = {
        "time": now(), "id": uuid.uuid4().hex[:12], "source": traffic_source(),
        "noc": known_noc(noc), "sport": known_sport(sport),
        **{name: None if values.get(name) is None else float(values[name]) for name in INPUTS},
        "probability": result["probability"] if result else None,
        "expected": result["expected"] if result else None,
        "latency_ms": round(latency_ms, 1), "model_version": model_version(),
        "status": "ok" if result else "error",
    }
    if send:
        monitor.send("prediction", record)
    return record


def log_feedback(record, vote):
    return monitor.send("feedback", {
        "time": now(), "prediction_id": record["id"], "source": record["source"], "noc": record["noc"],
        "sport": record["sport"], "probability": record["probability"], "vote": vote,
    })
