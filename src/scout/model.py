"""The risk model.

SCOUT scores with a logistic regression on standardised features. It was chosen over a gradient-boosted
challenger on the tuning weeks (see evaluate.py and reports/). A linear model also makes every explanation
exact: each feature's push on the score is its coefficient times its standardised value, in log-odds.
The fitted model is stored as plain JSON (no pickle), so the service never unpickles anything.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import FEATURES, LABELS

BOOSTED_PARAMS = dict(
    n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=80,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=7, verbose=-1, deterministic=True, force_row_wise=True,
)


@dataclass
class RiskModel:
    features: list[str]
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, rows: pd.DataFrame, features: list[str] | None = None) -> RiskModel:
        features = list(features or FEATURES)
        rows = rows[rows["y"].notna()]
        x = rows[features].to_numpy(dtype=float)
        median = np.nanmedian(x, axis=0)
        median = np.where(np.isfinite(median), median, 0.0)
        x = np.where(np.isfinite(x), x, median)
        mean, scale = x.mean(0), x.std(0)
        scale = np.where(scale > 1e-9, scale, 1.0)
        lr = LogisticRegression(max_iter=5000)  # L2, strength 1.0
        lr.fit((x - mean) / scale, rows["y"].astype(int))
        return cls(features, median, mean, scale, lr.coef_[0].copy(), float(lr.intercept_[0]))

    def _z(self, rows: pd.DataFrame) -> np.ndarray:
        x = rows[self.features].to_numpy(dtype=float)
        x = np.where(np.isfinite(x), x, self.median)
        return (x - self.mean) / self.scale

    def contributions(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Exact log-odds push of each feature on each score. `_base` is the score for an average row."""
        c = self._z(rows) * self.coef
        df = pd.DataFrame(c, columns=self.features, index=rows.index)
        df["_base"] = self.intercept
        return df

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self._z(rows) @ self.coef + self.intercept)))

    def to_dict(self) -> dict:
        return {"kind": "logistic", "features": self.features, "median": self.median.tolist(), "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "coef": self.coef.tolist(), "intercept": self.intercept}

    @classmethod
    def from_dict(cls, d: dict) -> RiskModel:
        return cls(list(d["features"]), np.array(d["median"]), np.array(d["mean"]), np.array(d["scale"]),
                   np.array(d["coef"]), float(d["intercept"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> RiskModel:
        return cls.from_dict(json.loads(Path(path).read_text()))


def fit_boosted(rows: pd.DataFrame, features: list[str] | None = None) -> lgb.Booster:
    """Gradient-boosted challenger, used only in the evaluation."""
    features = list(features or FEATURES)
    rows = rows[rows["y"].notna()]
    clf = lgb.LGBMClassifier(**BOOSTED_PARAMS)
    clf.fit(rows[features], rows["y"].astype(int))
    return clf.booster_


def _fmt(feature: str, value: float) -> str:
    if value is None or not np.isfinite(value):
        return "no data"
    if feature == "fill_trend":
        return f"{value * 100:+.0f} points"
    if feature.startswith(("fill_", "plant_peer", "group_peer", "prod_cover", "issue_cover", "zero_delivery")):
        return f"{value:.0%}"
    if feature == "order_surge":
        return f"{value:.1f}x"
    if feature == "pipeline_28":
        return f"{value:+.0%} of orders"
    if feature.startswith("days_since") or feature == "n_plants":
        return f"{value:.0f}"
    if feature == "orders_log_28":
        return f"{np.expm1(value):,.0f} units"
    return f"{value:.2f}"


def explain(model: RiskModel, row: pd.Series, top: int = 4) -> list[dict]:
    """Top drivers of one score, largest push first."""
    frame = row[model.features].to_frame().T.astype(float)
    z = dict(zip(model.features, model._z(frame)[0], strict=True))
    contrib = model.contributions(frame).iloc[0].drop("_base")
    parts = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top)
    out = []
    for feat, c in parts.items():
        v = float(row[feat])
        out.append({
            "feature": feat, "label": LABELS[feat],
            "value": v if np.isfinite(v) else None, "shown": _fmt(feat, v),
            "log_odds": round(float(c), 3), "direction": "raises" if c > 0 else "lowers",
            "vs_typical": "above typical" if z[feat] > 0 else "below typical",
        })
    return out


def _phrase(d: dict) -> str:
    label = d["label"][:1].lower() + d["label"][1:]
    label = label.replace("sKUs", "SKUs")
    return f"{label} at {d['shown']}, {d['vs_typical']}"


def sentence(drivers: list[dict]) -> str:
    up = [d for d in drivers if d["direction"] == "raises"][:2]
    down = [d for d in drivers if d["direction"] == "lowers"][:2]
    bits = []
    if up:
        bits.append("raised by " + " and ".join(_phrase(d) for d in up))
    if down:
        bits.append("lowered by " + " and ".join(_phrase(d) for d in down))
    s = "; ".join(bits)
    return (s[:1].upper() + s[1:] + ".") if s else ""
