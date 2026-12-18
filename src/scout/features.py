"""Features and labels for next-week shortfall risk.

Label: for SKU s on day t, a *shortfall* happens when deliveries to distributors over days t+1..t+7
cover less than 80% of the orders placed over the same days. Every feature uses data up to day t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Supply

HORIZON = 7          # days ahead
THRESHOLD = 0.80     # fill rate below this is a shortfall
WARMUP = 28          # days of history before the first score

# fill_14 and fill_trend are computed but left out of the model: with fill_7 and fill_28 they are
# collinear (fill_trend = fill_7 - fill_28), which split one effect across opposite-signed weights and
# made explanations contradict each other. Dropping them cost 0.02 PR-AUC on the tuning weeks.
FEATURES = [
    "fill_7", "fill_28",
    "order_surge", "order_cv_28", "orders_log_28",
    "prod_cover_14", "issue_cover_14", "pipeline_28",
    "days_since_production", "days_since_delivery", "zero_delivery_share_14",
    "plant_peer_fill_7", "group_peer_fill_7", "n_plants",
]

LABELS = {
    "fill_7": "Delivered vs ordered, last 7 days",
    "fill_14": "Delivered vs ordered, last 14 days",
    "fill_28": "Delivered vs ordered, last 28 days",
    "fill_trend": "Change in delivered vs ordered, 7 vs 28 days",
    "order_surge": "Orders, last 7 days vs usual week",
    "order_cv_28": "Day-to-day order swings",
    "orders_log_28": "Order volume, last 28 days",
    "prod_cover_14": "Production vs orders, last 14 days",
    "issue_cover_14": "Factory issue vs orders, last 14 days",
    "pipeline_28": "Stock built up at the plant, last 28 days",
    "days_since_production": "Days since last production run",
    "days_since_delivery": "Days since last delivery",
    "zero_delivery_share_14": "Days with no delivery, last 14",
    "plant_peer_fill_7": "Delivered vs ordered at SKUs sharing its plants",
    "group_peer_fill_7": "Delivered vs ordered in its product group",
    "n_plants": "Plants that make it",
}


def _ratio(a: pd.DataFrame, b: pd.DataFrame, cap: float = 3.0) -> pd.DataFrame:
    r = a / b.where(b > 0)
    return r.clip(upper=cap)


def _days_since(x: pd.DataFrame, cap: int = 60) -> pd.DataFrame:
    out = np.full(x.shape, float(cap))
    vals = x.to_numpy() > 0
    last = np.full(x.shape[1], -10**6)
    for i in range(x.shape[0]):
        last = np.where(vals[i], i, last)
        out[i] = np.minimum(i - last, cap)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def peer_matrix(supply: Supply, by: str) -> pd.DataFrame:
    """Row-normalised weights over *other* SKUs that share a plant (by='plant') or group (by='group')."""
    skus = supply.skus
    n = len(skus)
    w = np.zeros((n, n))
    for i, a in enumerate(skus):
        for j, b in enumerate(skus):
            if i == j:
                continue
            if by == "plant":
                w[i, j] = len(set(supply.plants[a]) & set(supply.plants[b]))
            else:
                w[i, j] = float(supply.group[a] == supply.group[b])
    rs = w.sum(1, keepdims=True)
    w = np.divide(w, rs, out=np.zeros_like(w), where=rs > 0)
    return pd.DataFrame(w, index=skus, columns=skus)


def _peer(values: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    v = values.to_numpy()
    mask = np.isfinite(v)
    vz = np.where(mask, v, 0.0)
    num = vz @ weights.to_numpy().T
    den = mask.astype(float) @ weights.to_numpy().T
    return pd.DataFrame(np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0),
                        index=values.index, columns=values.columns)


def build_features(supply: Supply, orders: pd.DataFrame | None = None, delivered: pd.DataFrame | None = None,
                   produced: pd.DataFrame | None = None, issued: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Return {feature: dates x skus frame}. Pass replacement series to score a what-if scenario."""
    o = supply.orders if orders is None else orders
    d = supply.delivered if delivered is None else delivered
    p = supply.produced if produced is None else produced
    q = supply.issued if issued is None else issued

    def s(x, w):
        return x.rolling(w, min_periods=w).sum()

    o7, o14, o28 = s(o, 7), s(o, 14), s(o, 28)
    f: dict[str, pd.DataFrame] = {}
    f["fill_7"] = _ratio(s(d, 7), o7)
    f["fill_14"] = _ratio(s(d, 14), o14)
    f["fill_28"] = _ratio(s(d, 28), o28)
    f["fill_trend"] = f["fill_7"] - f["fill_28"]
    f["order_surge"] = _ratio(o7, o28 / 4, cap=5)
    f["order_cv_28"] = (o.rolling(28).std() / o.rolling(28).mean().where(lambda x: x > 0)).clip(upper=5)
    f["orders_log_28"] = np.log1p(o28)
    f["prod_cover_14"] = _ratio(s(p, 14), o14, cap=5)
    f["issue_cover_14"] = _ratio(s(q, 14), o14, cap=5)
    f["pipeline_28"] = ((s(p, 28) - s(d, 28)) / o28.where(o28 > 0)).clip(-3, 3)
    f["days_since_production"] = _days_since(p)
    f["days_since_delivery"] = _days_since(d)
    f["zero_delivery_share_14"] = (d == 0).astype(float).rolling(14).mean()
    f["plant_peer_fill_7"] = _peer(f["fill_7"], peer_matrix(supply, "plant"))
    f["group_peer_fill_7"] = _peer(f["fill_7"], peer_matrix(supply, "group"))
    f["n_plants"] = pd.DataFrame({sku: float(len(supply.plants[sku])) for sku in supply.skus}, index=o.index)
    return f


def build_labels(supply: Supply) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(label, next-week fill rate) as dates x skus. NaN where the next week has no orders or runs past the data."""
    o_next = supply.orders.rolling(HORIZON).sum().shift(-HORIZON)
    d_next = supply.delivered.rolling(HORIZON).sum().shift(-HORIZON)
    fill_next = d_next / o_next.where(o_next > 0)
    y = (fill_next < THRESHOLD).astype(float).where(fill_next.notna())
    return y, fill_next


def panel(supply: Supply, feats: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Long table: one row per (date, sku) from WARMUP on, with features, label and next-week fill rate.

    Only SKUs with orders in the last 28 days are scored: a SKU nobody is ordering cannot fall short.
    """
    feats = feats or build_features(supply)
    y, fill_next = build_labels(supply)
    cols = {k: v.stack(future_stack=True) for k, v in feats.items()}
    cols["y"] = y.stack(future_stack=True)
    cols["fill_next"] = fill_next.stack(future_stack=True)
    df = pd.DataFrame(cols)
    df.index.names = ["date", "sku"]
    df = df.reset_index()
    df["t"] = df["date"].map({d: i for i, d in enumerate(supply.dates)})
    return df[(df["t"] >= WARMUP - 1) & (df["orders_log_28"] > 0)].reset_index(drop=True)
