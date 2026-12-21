from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TARGETS = ("dev", "prod")


def load_config(target: str = "dev", path: Path = ROOT / "config.yaml") -> dict:
    if target not in TARGETS:
        raise ValueError(f"Unknown target '{target}', expected one of {TARGETS}")

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env = cfg["environments"][target]
    storage = cfg["storage"]
    lake = cfg["lakehouse"]
    volume_root = Path("/Volumes") / storage["catalog"] / env["schema"] / storage["volume"]

    cfg["target"] = target
    cfg["env"] = env
    cfg["tables"] = {key: f"{storage['catalog']}.{env['schema']}.{name}"
                     for key, name in lake["tables"].items()}
    cfg["paths"] = {
        "volume_root": str(volume_root),
        "raw": str(volume_root / storage["raw_file"]),
        "raw_dir": str(volume_root / lake["raw_dir"]),
        "batches_landing": str(volume_root / lake["batches_landing"]),
        "checkpoints": str(volume_root / lake["checkpoints_dir"]),
        "cache": str(volume_root / storage["cache_dir"]),
        "figures": str(REPO_ROOT / "reports" / "figures"),
    }
    return cfg
