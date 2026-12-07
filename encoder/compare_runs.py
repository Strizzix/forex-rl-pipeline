"""
compare_runs.py — side-by-side comparison of encoder training runs (A/B tests).

Reads the results folders of two or more bootstraps / retrains (pretrain_history_*.json and
best_score.json) and prints, per run: epochs trained, mean time per epoch, best epoch and
score, and the main validation metrics at the best epoch.

    python -m encoder.compare_runs D:/Models/AB/simclr2 D:/Models/AB/simclr4

A difference smaller than what two runs of the same setting give (another seed) is noise.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# validation metrics shown, in this order
METRICS = (
    "v28_score",
    "v28_session_side_auc",
    "v28_pdhl_side_auc",
    "v28_session_hit_auc",
    "v28_pdhl_hit_auc",
    "v28_regime_quality_auc",
    "tmomentum_1h_dir_acc",
    "tmomentum_4h_dir_acc",
    "di_direction_mean_corr",
)


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def load_run(folder: str | Path) -> dict:
    """Summary of one results folder."""
    folder = Path(folder)
    hist_files = sorted(folder.glob("pretrain_history_*.json"))
    if not hist_files:
        raise FileNotFoundError(f"{folder}: no pretrain_history_*.json")
    hist = json.loads(hist_files[-1].read_text(encoding="utf-8"))
    val = hist.get("val", [])
    train = hist.get("train", [])
    scores = [_num(v.get("score")) for v in val]
    finite = [(s, i) for i, s in enumerate(scores) if math.isfinite(s)]
    best_i = max(finite)[1] if finite else None
    secs = [_num(t.get("epoch_seconds")) for t in train if "epoch_seconds" in t]
    row = {
        "run": folder.name,
        "epochs": len(val),
        "s_per_epoch": sum(secs) / len(secs) if secs else math.nan,
        "best_epoch": (
            int(train[best_i].get("epoch", best_i + 1))
            if best_i is not None and best_i < len(train)
            else (best_i + 1 if best_i is not None else None)
        ),
        "best_score": scores[best_i] if best_i is not None else math.nan,
    }
    metrics = val[best_i].get("metrics", {}) if best_i is not None else {}
    for key in METRICS:
        row[key] = _num(metrics.get(key))
    return row


def format_table(rows: list[dict]) -> str:
    keys = ["epochs", "s_per_epoch", "best_epoch", "best_score", *METRICS]
    width = max(len(k) for k in keys) + 2
    cols = [r["run"][:18] for r in rows]
    lines = [" " * width + "".join(f"{c:>20}" for c in cols)]
    for k in keys:
        cells = []
        for r in rows:
            v = r.get(k)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                cells.append(f"{'-':>20}")
            elif isinstance(v, float):
                cells.append(f"{v:>20.4f}" if k != "s_per_epoch" else f"{v:>20.0f}")
            else:
                cells.append(f"{v!s:>20}")
        lines.append(f"{k:<{width}}" + "".join(cells))
    return "\n".join(lines)


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Compare encoder training runs (A/B)")
    p.add_argument("runs", nargs="+", help="results folders (with pretrain_history_*.json)")
    args = p.parse_args(argv)
    rows = [load_run(r) for r in args.runs]
    print(format_table(rows))
    return rows


if __name__ == "__main__":
    main()
