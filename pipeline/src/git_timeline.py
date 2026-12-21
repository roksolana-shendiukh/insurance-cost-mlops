"""Git history: commits with minutes since the first one, total duration and timeline graph 09."""
import logging
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
log = logging.getLogger("git_timeline")
TZ = ZoneInfo("Europe/Kiev")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def step_label(msg: str) -> str:
    m = re.search(r"step-(\d+)", msg)
    return f"step {m.group(1)}" if m else msg.split(":")[0]


def main() -> None:
    root = Path(git("rev-parse", "--show-toplevel").strip())
    reports = root / "reports"
    rows = [line.split("|", 2) for line in git("log", "--reverse", "--pretty=format:%h|%at|%s").splitlines()]
    t0 = int(rows[0][1])
    minutes = [(int(t) - t0) / 60 for _, t, _ in rows]

    lines = [f"{h} {datetime.fromtimestamp(int(t), TZ):%Y-%m-%d %H:%M} +{m:6.0f} min  {msg}"
             for (h, t, msg), m in zip(rows, minutes)]
    total = f"Total duration: {minutes[-1] / 60:.1f} h, commits: {len(rows)}"
    for line in lines + [total]:
        log.info(line)
    (reports / "git_history.txt").write_text("\n".join(lines + [total]) + "\n", encoding="utf-8")
    (reports / "git_log_stat.txt").write_text(
        git("log", "--reverse", "--stat", "--date=format:%d.%m.%Y %H:%M"), encoding="utf-8")

    numbers = range(1, len(rows) + 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.step(minutes, numbers, where="post", marker="o", ms=3, lw=1.2, color="#2B6CB0")
    prev = None
    for m, y, (_, _, msg) in zip(minutes, numbers, rows):
        label = step_label(msg)
        if label != prev:
            ax.annotate(label, (m, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
            prev = label
    ax.set_xlabel("minutes since the first commit")
    ax.set_ylabel("commit number")
    ax.set_title(f"Commit timeline: {len(rows)} commits, {minutes[-1] / 60:.1f} h from first to last")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = reports / "figures" / "09_git_timeline.png"
    fig.savefig(out, dpi=150)
    log.info("Saved %s, git_history.txt, git_log_stat.txt", out.relative_to(root))


if __name__ == "__main__":
    main()
