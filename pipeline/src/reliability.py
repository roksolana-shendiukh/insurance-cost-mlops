import hashlib
import inspect
import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src import ml


def run_with_retries(fn, *args, retries: int = 0, delay: float = 0.0, backoff: float = 1.0,
                     jitter: float = 0.0, retry_on=(ConnectionError,), rng=None, **kwargs):
    """Call fn and repeat it after a retryable error; return (result, attempts).

    The delay before attempt n + 1 is delay * backoff ** (n - 1), optionally scaled by a random
    factor in [1 - jitter, 1 + jitter]. On final failure the exception gets an `attempts` field.
    """
    rng = rng or random
    attempts = 0
    while True:
        attempts += 1
        try:
            return fn(*args, **kwargs), attempts
        except retry_on as exc:
            if attempts > retries:
                exc.attempts = attempts
                raise
            wait = delay * backoff ** (attempts - 1)
            if jitter:
                wait *= 1 + rng.uniform(-jitter, jitter)
            time.sleep(wait)


def flaky_step(name: str, fail_rate: float, rng: random.Random, step_seconds: float) -> str:
    """A step that fails with probability fail_rate, imitating an unreliable data source."""
    if rng.random() < fail_rate:
        raise ConnectionError(f"{name}: data source is temporarily unavailable")
    time.sleep(step_seconds)
    return name


def chaos_run(cfg: dict, retries: int, rng: random.Random) -> dict:
    """One flow run: K flaky steps in sequence; the flow fails at the first step that runs out of retries."""
    rel = cfg["reliability"]
    attempts, ok = 0, True
    start = time.perf_counter()
    for i in range(1, rel["k_steps"] + 1):
        try:
            _, n = run_with_retries(flaky_step, f"step{i}", rel["fail_rate"], rng, rel["step_seconds"],
                                    retries=retries, delay=rel["retry_delay_seconds"], rng=rng)
            attempts += n
        except ConnectionError as exc:
            attempts += exc.attempts
            ok = False
            break
    return {"retries": retries, "ok": ok, "attempts": attempts, "seconds": time.perf_counter() - start}


def chaos_experiment(cfg: dict) -> pd.DataFrame:
    """Repeat the chaos flow for every number of retries; the generator is seeded with the variant."""
    rel = cfg["reliability"]
    rng = random.Random(cfg["project"]["seed"])
    rows = [{**chaos_run(cfg, r, rng), "run": i}
            for r in rel["retries"] for i in range(rel["runs_per_setting"])]
    return pd.DataFrame(rows)


def theory_success(p: float, retries: int, k: int) -> float:
    """P(success) = (1 - p^(r+1))^K."""
    return (1 - p ** (retries + 1)) ** k


def cache_key(family: str, params: dict, train: pd.DataFrame, valid: pd.DataFrame) -> str:
    """Key from the inputs and the source code of training, like INPUTS + TASK_SOURCE in Prefect."""
    h = hashlib.sha256()
    for df in (train, valid):
        h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    h.update(json.dumps({"family": family, "params": params}, sort_keys=True).encode())
    h.update(inspect.getsource(ml.train_candidate).encode())
    h.update(inspect.getsource(ml.build_pipeline).encode())
    return h.hexdigest()[:16]


def cached_train_candidate(family: str, params: dict, train: pd.DataFrame, valid: pd.DataFrame,
                           cfg: dict, refresh: bool = False) -> tuple[dict, bool]:
    """Return (result, cache_hit): take the result from the cache or train and store it."""
    cache_dir = Path(cfg["paths"]["cache"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_key(family, params, train, valid)}.joblib"
    if path.exists() and not refresh:
        return joblib.load(path), True
    result = ml.train_candidate(family, params, train, valid, cfg)
    joblib.dump(result, path)
    return result, False


def cache_demo_run(cfg: dict, refresh: bool = False, valid_seed: int | None = None) -> dict:
    """Train the whole grid in parallel threads with the cache and measure the run time."""
    start = time.perf_counter()
    from src.data_prep import data_columns
    from src.lakehouse import read_table
    ref = read_table(cfg, "silver_reference")[data_columns(cfg)]
    seed = cfg["project"]["seed"] if valid_seed is None else valid_seed
    train, valid = train_test_split(ref, test_size=0.25, random_state=seed)
    grid = ml.make_grid(cfg)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(
            lambda g: cached_train_candidate(g["family"], g["params"], train, valid, cfg, refresh), grid))
    return {"seconds": time.perf_counter() - start, "cache_hits": sum(hit for _, hit in outputs),
            "candidates": len(grid)}


def cache_experiment(cfg: dict) -> pd.DataFrame:
    """Cold run, two repeated runs and a run with a different data split, starting from an empty cache."""
    shutil.rmtree(cfg["paths"]["cache"], ignore_errors=True)
    seed = cfg["project"]["seed"]
    runs = [("cold (refresh)", {"refresh": True}), ("repeated", {}), ("again", {}),
            ("different split", {"valid_seed": seed + 1})]
    return pd.DataFrame([{"run": name, **cache_demo_run(cfg, **kw)} for name, kw in runs])

def latest_run_id(client, job_name: str) -> int:
    """ID of the latest completed run of the job with the given name."""
    job = next(j for j in client.jobs.list(name=job_name))
    run = next(client.jobs.list_runs(job_id=job.job_id, completed_only=True, limit=1))
    return run.run_id


def job_run_timeline(client, run_id: int) -> pd.DataFrame:
    """Start and duration of every task and For each iteration of a job run, from the Jobs API."""
    run = client.jobs.get_run(run_id)
    rows = []
    for task in run.tasks:
        if task.for_each_task:
            iterations = client.jobs.get_run(task.run_id).iterations or []
            for i, it in enumerate(sorted(iterations, key=lambda x: x.start_time), start=1):
                rows.append((f"{task.task_key} #{i}", it.start_time, it.end_time, it.state))
        else:
            rows.append((task.task_key, task.start_time, task.end_time, task.state))

    t0 = run.start_time
    table = pd.DataFrame([{
        "task": name,
        "start_s": (start - t0) / 1000,
        "duration_s": (end - start) / 1000,
        "state": state.result_state.value if state and state.result_state else "",
    } for name, start, end, state in rows])
    return table.sort_values("start_s").reset_index(drop=True)
