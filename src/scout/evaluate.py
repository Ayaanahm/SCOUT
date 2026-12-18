"""Walk-forward evaluation.

Each fold trains on every row whose label was already known before the fold starts, then scores the
next 21 days. The first two folds (tuning weeks) were used to choose the model; the last two (holdout
weeks) were not looked at until the choice was made. Everything is compared on the same rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .features import FEATURES, HORIZON
from .model import RiskModel, fit_boosted

TUNING_FOLDS = (120, 141)    # days 120..161 (2 May to 11 Jun 2023)
HOLDOUT_FOLDS = (162, 183)   # days 162..203 (12 Jun to 22 Jul 2023)
FOLD_LEN = 21
MODELS = ["scout", "boosted", "persistence", "base_rate"]


def persistence(rows: pd.DataFrame) -> np.ndarray:
    """'Last week predicts next week': risk = how far the last 7 days fell below 100% fill."""
    f = rows["fill_7"].to_numpy(dtype=float)
    return np.where(np.isfinite(f), np.clip(1 - f, 0, 1), 0.5)


def walk_forward(p: pd.DataFrame, starts=TUNING_FOLDS + HOLDOUT_FOLDS, features: list[str] | None = None) -> pd.DataFrame:
    """Out-of-sample scores for every labelled row in the chosen test windows."""
    features = list(features or FEATURES)
    out = []
    for start in starts:
        train = p[(p["t"] <= start - HORIZON - 1) & p["y"].notna()]
        test = p[(p["t"] >= start) & (p["t"] < start + FOLD_LEN) & p["y"].notna()].copy()
        if test.empty:
            continue
        test["fold"] = start
        test["part"] = "tuning" if start in TUNING_FOLDS else "holdout"
        test["scout"] = RiskModel.fit(train, features).predict(test)
        test["boosted"] = fit_boosted(train, features).predict(test[features].to_numpy(dtype=float))
        test["persistence"] = persistence(test)
        test["base_rate"] = train["y"].mean()
        out.append(test)
    return pd.concat(out, ignore_index=True)


def top_k_precision(df: pd.DataFrame, col: str, k: int = 5) -> float:
    """Each day, flag the k riskiest SKUs; the share of flags that really fell short next week."""
    hits = df.sort_values(col, ascending=False, kind="stable").groupby("t").head(k)
    return float(hits["y"].mean())


def metrics(df: pd.DataFrame, col: str) -> dict:
    y = df["y"].astype(int).to_numpy()
    s = df[col].to_numpy(dtype=float)
    flat = col == "base_rate" or np.ptp(s) == 0  # a constant score carries no ranking
    return {
        "roc_auc": 0.5 if flat else float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
        # a flat score picks SKUs at random, whose expected hit rate is the shortfall rate itself
        "top5_precision": float(y.mean()) if flat else top_k_precision(df, col),
    }


def bootstrap_gap(df: pd.DataFrame, a: str, b: str, n: int = 1000, seed: int = 0) -> dict:
    """95% interval for a-minus-b gaps, resampling whole days (rows on one day are not independent)."""
    rng = np.random.default_rng(seed)
    by_day = [g for _, g in df.groupby("t")]
    gaps: dict[str, list[float]] = {"roc_auc": [], "pr_auc": [], "top5_precision": []}
    for _ in range(n):
        smp = pd.concat([by_day[i] for i in rng.integers(0, len(by_day), len(by_day))])
        if smp["y"].nunique() < 2:
            continue
        ma, mb = metrics(smp, a), metrics(smp, b)
        for k in gaps:
            gaps[k].append(ma[k] - mb[k])
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in gaps.items()}


def calibration(df: pd.DataFrame, col: str = "scout") -> list[dict]:
    bins = pd.cut(df[col], [0, .1, .2, .3, .4, .5, .6, .8, 1.0], include_lowest=True)
    g = df.groupby(bins, observed=True).agg(n=("y", "size"), predicted=(col, "mean"), actual=("y", "mean")).reset_index()
    g[col] = g[col].astype(str)
    return g.rename(columns={col: "bin"}).round(3).to_dict("records")


def report(df: pd.DataFrame) -> dict:
    out: dict = {"fold_len_days": FOLD_LEN, "tuning_folds": list(TUNING_FOLDS), "holdout_folds": list(HOLDOUT_FOLDS)}
    for part in ("tuning", "holdout"):
        d = df[df["part"] == part]
        out[part] = {
            "rows": int(len(d)), "skus": int(d["sku"].nunique()), "days": int(d["t"].nunique()),
            "shortfall_rate": round(float(d["y"].mean()), 3),
            "metrics": {m: {k: round(v, 3) for k, v in metrics(d, m).items()} for m in MODELS},
        }
    h = df[df["part"] == "holdout"]
    out["holdout"]["gap_95ci"] = {
        "scout_vs_base_rate": bootstrap_gap(h, "scout", "base_rate"),
        "scout_vs_persistence": bootstrap_gap(h, "scout", "persistence"),
        "scout_vs_boosted": bootstrap_gap(h, "scout", "boosted"),
    }
    out["holdout"]["calibration"] = calibration(h)
    return out
