"""Experiment E3: fixed retry delay vs exponential backoff with jitter against a recovering source."""
import random
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.logger import get_logger
from src.reliability import run_with_retries

log = get_logger("lab6.experiment")


class RecoveringSource:
    """Raises ConnectionError until recover_after seconds have passed since t0, then answers."""

    def __init__(self, recover_after: float, t0: float):
        self.recover_after = recover_after
        self.t0 = t0
        self.calls = []

    def __call__(self):
        now = time.perf_counter() - self.t0
        self.calls.append(now)
        if now < self.recover_after:
            raise ConnectionError(f"source unavailable for {self.recover_after - now:.2f} s more")
        return "ok"


def one_run(setting: str, params: dict, run: int, exp: dict, seed: int, t0: float) -> dict:
    """One client calls the source with the given retry policy."""
    source = RecoveringSource(exp["recover_after_seconds"], t0)
    rng = random.Random(seed * 1000 + run)
    try:
        _, attempts = run_with_retries(source, retries=exp["max_retries"], delay=params["delay"],
                                       backoff=params["backoff"], jitter=params["jitter"], rng=rng)
        success = True
    except ConnectionError as exc:
        attempts, success = exc.attempts, False
    return {"setting": setting, "run": run, "attempts": attempts,
            "duration_s": round(time.perf_counter() - t0, 3), "success": success, "calls": source.calls}


def run_e3(cfg: dict):
    """Run all settings in parallel against one shared outage; return runs, calls and summary."""
    exp = cfg["experiment"]
    seed = cfg["project"]["seed"]
    jobs = [(s, p, r) for s, p in exp["settings"].items() for r in range(exp["runs_per_setting"])]
    log.info("E3: %d settings x %d runs, source recovers after %.1f s",
             len(exp["settings"]), exp["runs_per_setting"], exp["recover_after_seconds"])

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(lambda j: one_run(*j, exp, seed, t0), jobs))

    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "calls"} for r in results])
    calls = pd.DataFrame([{"setting": r["setting"], "run": r["run"], "t": t}
                          for r in results for t in r["calls"]])
    summary = runs.groupby("setting").agg(
        success_rate=("success", "mean"),
        attempts_mean=("attempts", "mean"),
        attempts_min=("attempts", "min"),
        attempts_max=("attempts", "max"),
        duration_mean=("duration_s", "mean"),
        duration_std=("duration_s", "std"),
        duration_max=("duration_s", "max"),
        total_calls=("attempts", "sum"),
    ).round(3)
    log.info("E3 summary:\n%s", summary.to_string())
    return runs, calls, summary
