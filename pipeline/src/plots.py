from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#2a78d6"
ORANGE = "#eb6834"
NEUTRAL = "#8a8f98"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def _finish(fig, save_as=None) -> None:
    fig.tight_layout()
    if save_as:
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_as, dpi=150, bbox_inches="tight")
    plt.show()


def plot_data_profile(parts: dict[str, pd.DataFrame], target: str, drift_feature: str,
                      drift_value: str, title: str, save_as=None) -> None:
    labels = list(parts)
    fig, (ax_target, ax_drift) = plt.subplots(1, 2, figsize=(11, 4))

    ax_target.boxplot([p[target] for p in parts.values()], showfliers=False, patch_artist=True,
                      boxprops={"facecolor": BLUE, "alpha": 0.35}, medianprops={"color": BLUE})
    ax_target.set_xticks(range(1, len(labels) + 1), labels)
    ax_target.set_xlabel("batch")
    ax_target.set_ylabel(f"{target} (USD)")
    ax_target.set_title("Target by batch")

    shares = [(p[drift_feature] == drift_value).mean() for p in parts.values()]
    ax_drift.plot(labels, shares, marker="o", color=ORANGE, label="batch share")
    ax_drift.axhline(shares[0], color=NEUTRAL, linestyle="--", label="reference share")
    ax_drift.set_ylim(0, 1)
    ax_drift.set_xlabel("batch")
    ax_drift.set_ylabel(f"share of {drift_feature} = {drift_value}")
    ax_drift.set_title(f"Drift feature: {drift_feature}")
    ax_drift.legend()

    fig.suptitle(title, fontweight="bold")
    _finish(fig, save_as)

def plot_grid_search(table: pd.DataFrame, metric: str, dummy_value: float, title: str,
                     save_as=None) -> None:
    """Validation metric of every candidate by model family, with the Dummy level."""
    families = table["family"].unique()
    fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4), squeeze=False)
    for ax, family in zip(axes[0], families):
        part = table[table["family"] == family].reset_index(drop=True)
        ax.bar(range(len(part)), part[metric], color=BLUE)
        ax.set_xticks(range(len(part)), part["label"], fontsize=8)
        ax.axhline(dummy_value, color=ORANGE, linestyle="--", label=f"Dummy {dummy_value:,.0f}")
        ax.set_title(family)
        ax.set_ylabel(f"{metric.upper()} (USD)")
        ax.legend()
    fig.suptitle(title, fontweight="bold")
    _finish(fig, save_as)

def plot_retries(summary: pd.DataFrame, runs: int, title: str, save_as=None) -> None:
    """Experimental vs theoretical success share and the mean run time by number of retries."""
    fig, (ax_ok, ax_time) = plt.subplots(1, 2, figsize=(11, 4))
    err = 1.96 * (summary["success"] * (1 - summary["success"]) / runs) ** 0.5
    ax_ok.errorbar(summary["retries"], summary["success"], yerr=err, fmt="o", capsize=4,
                   color=BLUE, label=f"experiment ({runs} runs)")
    ax_ok.plot(summary["retries"], summary["theory"], "--", color=ORANGE, label="theory (1 - p^(r+1))^K")
    ax_ok.set_xticks(summary["retries"])
    ax_ok.set_ylim(0, 1.05)
    ax_ok.set_xlabel("retries")
    ax_ok.set_ylabel("share of successful runs")
    ax_ok.legend()

    ax_time.bar(summary["retries"], summary["seconds"], color=BLUE)
    ax_time.set_xticks(summary["retries"])
    ax_time.set_xlabel("retries")
    ax_time.set_ylabel("mean run time, s")

    fig.suptitle(title, fontweight="bold")
    _finish(fig, save_as)


def plot_cache(table: pd.DataFrame, title: str, save_as=None) -> None:
    """Duration of the same training run with and without the cache."""
    colors = [NEUTRAL if hits == 0 else BLUE for hits in table["cache_hits"]]
    colors[-1] = ORANGE
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(table["run"], table["seconds"], color=colors)
    ax.bar_label(bars, labels=[f"{s:.2f} s\n{h}/{n} cached" for s, h, n in
                               zip(table["seconds"], table["cache_hits"], table["candidates"])], fontsize=8)
    ax.set_ylabel("run time, s")
    ax.set_title(title, fontweight="bold")
    _finish(fig, save_as)


def plot_gantt(timeline: pd.DataFrame, title: str, save_as=None) -> None:
    """Gantt chart of tasks and For each iterations of a job run."""
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(timeline) + 1.2))
    colors = [BLUE if s == "SUCCESS" else ORANGE for s in timeline["state"]]
    ax.barh(range(len(timeline)), timeline["duration_s"], left=timeline["start_s"], color=colors)
    ax.set_yticks(range(len(timeline)), timeline["task"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("seconds from the start of the run")
    ax.set_title(title, fontweight="bold")
    _finish(fig, save_as)

ALERT_RED = "#C0392B"


def plot_monitoring(df, ref_score, cfg, path):
    """Graph 06: MAE per batch (top) and max PSI with degradation (bottom)."""
    import matplotlib.pyplot as plt

    mon = cfg["monitoring"]
    metric = cfg["training"]["metric"]
    d = df[df["status"] == "processed"].sort_values("batch")
    batches = d["batch"].astype(int)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.2]})

    ax1.plot(batches, d["mae"], marker="o", color=BLUE, lw=2, label=f"{metric.upper()} on batch")
    ax1.axhline(ref_score, color=NEUTRAL, ls="--", lw=1, label=f"reference {ref_score:.0f}")
    ax1.axhline(ref_score * (1 + mon["degradation"]), color=ALERT_RED, ls=":", lw=1,
                label=f"degradation limit +{mon['degradation']:.0%}")
    ax1.set_ylabel(metric.upper())
    ax1.set_title("Champion quality per batch (no retraining)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    colors = [ALERT_RED if a else BLUE for a in d["alert"]]
    ax2.bar(batches, d["max_psi"], color=colors, width=0.6, label="max PSI")
    ax2.axhline(mon["psi_threshold"], color=ALERT_RED, ls="--", lw=1,
                label=f"PSI threshold {mon['psi_threshold']}")
    for b, v, f in zip(batches, d["max_psi"], d["top_feature"]):
        ax2.annotate(f"{v:.2f}\n{f}", (b, v), ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("max PSI")
    ax2.set_xlabel("batch")
    ax2.set_xticks(batches)
    ax2.grid(alpha=0.3, axis="y")

    ax3 = ax2.twinx()
    ax3.plot(batches, 100 * d["degradation"], marker="s", color=ORANGE, lw=2, label="degradation, %")
    ax3.axhline(100 * mon["degradation"], color=ORANGE, ls=":", lw=1)
    ax3.set_ylabel("degradation, %")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)

    skipped = df[df["status"] == "quarantined"]["batch"].astype(int).tolist()
    if skipped:
        ax2.set_title(f"Quarantined batches: {skipped}", fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

APPROVED_GREEN = "#2E8B57"


def plot_retrain(static, retrain, cfg, path):
    """Graph 07: champion metric per batch without and with retraining, plus human decisions."""
    import matplotlib.pyplot as plt

    metric = cfg["training"]["metric"]
    s = static[static["status"] == "processed"].sort_values("batch")
    r = retrain.sort_values("batch")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(s["batch"], s["mae"], "o--", color=NEUTRAL, lw=1.5, label="without retraining (v1)")
    ax.plot(r["batch"], r["mae"], "o-", color=BLUE, lw=2, label="with retraining and approval")
    for b, v, m in zip(r["batch"], r["model_version"], r["mae"]):
        ax.annotate(f"v{int(v)}", (b, m), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=BLUE)

    for _, row in r[r["decision"].notna()].iterrows():
        approved = row["decision"] == "approved"
        ax.axvline(row["batch"] + 0.5, color=APPROVED_GREEN if approved else ORANGE,
                   ls="--" if approved else ":", lw=1.5)
        ax.text(row["batch"] + 0.45, 0.97, f"v{int(row['challenger_version'])} {row['decision']}",
                transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="right", fontsize=8,
                color=APPROVED_GREEN if approved else ORANGE)

    ax.set_xlabel("batch")
    ax.set_ylabel(metric.upper())
    ax.set_xticks(sorted(set(s["batch"]) | set(r["batch"])))
    ax.set_title("Green line: approved challenger serves from the next batch; orange: rejected")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_experiment(runs, calls, cfg, path):
    """Graph 08: attempts, duration and load on the source for each retry policy."""
    import matplotlib.pyplot as plt
    import numpy as np

    exp = cfg["experiment"]
    T = exp["recover_after_seconds"]
    settings = list(exp["settings"])
    colors = {"fixed": BLUE, "exponential": ORANGE}
    labels = {"fixed": "fixed 1 s", "exponential": "exponential(1) + jitter 0.5"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    values = sorted(runs["attempts"].unique())
    width = 0.8 / len(settings)
    for i, s in enumerate(settings):
        counts = runs[runs["setting"] == s]["attempts"].value_counts()
        shift = (i - (len(settings) - 1) / 2) * width
        ax.bar([v + shift for v in values], [counts.get(v, 0) for v in values], width=width,
               color=colors.get(s, NEUTRAL), label=labels.get(s, s))
    ax.set_xticks(values)
    ax.set_xlabel("attempts until success")
    ax.set_ylabel("runs")
    ax.set_title("Attempts")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, s in enumerate(settings):
        d = runs[runs["setting"] == s]["duration_s"]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, color=colors.get(s, NEUTRAL), alpha=0.7, s=25)
        ax.hlines(d.mean(), i - 0.25, i + 0.25, color="black", lw=2)
        ax.annotate(f"mean {d.mean():.1f} s", (i + 0.28, d.mean()), va="center", fontsize=8)
    ax.axhline(T, color=NEUTRAL, ls=":", lw=1)
    ax.set_xticks(range(len(settings)), [labels.get(s, s) for s in settings], fontsize=8)
    ax.set_xlim(-0.5, len(settings) - 0.2)
    ax.set_ylabel("duration, s")
    ax.set_title(f"Duration of {exp['runs_per_setting']} runs")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    bins = np.arange(0, calls["t"].max() + 0.25, 0.25)
    for s in settings:
        ax.hist(calls[calls["setting"] == s]["t"], bins=bins, histtype="step", lw=2,
                color=colors.get(s, NEUTRAL), label=labels.get(s, s))
    ax.axvline(T, color=NEUTRAL, ls=":", lw=1, label=f"source recovers ({T:.0f} s)")
    ax.set_xlabel("time since outage start, s")
    ax.set_ylabel("calls to the source per 0.25 s")
    ax.set_title("Load on the source")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
