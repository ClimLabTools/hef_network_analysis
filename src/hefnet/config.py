"""Configuration handling: one YAML file, paths relative to the repository root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    """Read config.yaml and resolve all entries of ``paths`` to absolute paths."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (ROOT / v) for k, v in cfg["paths"].items()}
    for p in cfg["paths"].values():
        p.mkdir(parents=True, exist_ok=True)
    return cfg


def experiments(cfg, selection=None):
    """Experiment names in manuscript order, optionally restricted to ``selection``."""
    names = list(cfg["experiments"])
    if selection:
        unknown = set(selection) - set(names)
        if unknown:
            raise ValueError(f"Unknown experiment(s) {sorted(unknown)}; choose from {names}")
        names = [n for n in names if n in selection]
    return names


def processed_file(cfg, kind, exp):
    """Path of an intermediate file, e.g. processed_file(cfg, 'anomalies', 'Current')."""
    return cfg["paths"]["processed"] / f"{kind}_{exp}.nc"
