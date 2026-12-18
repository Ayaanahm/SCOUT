"""Shared fixtures. Most tests run on a small synthetic supply chain, so they need no download."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scout.data import DEFAULT_ROOT, Supply, load


def make_supply(days: int = 230, n_skus: int = 8, seed: int = 0) -> Supply:
    """A toy supply chain with real structure: production gaps cause delivery shortfalls a few days later."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    skus = [f"SKU{i}" for i in range(n_skus)]
    orders = pd.DataFrame(rng.poisson(40, (days, n_skus)).astype(float), index=dates, columns=skus)
    running = rng.random((days, n_skus)) > 0.12                   # plant running on ~88% of days
    produced = orders.where(running, 0.0) * rng.uniform(0.9, 1.2, (days, n_skus))
    stock_ok = produced.rolling(5, min_periods=1).sum().shift(2).fillna(200) > orders.rolling(5, min_periods=1).sum() * 0.8
    delivered = orders.where(stock_ok, orders * rng.uniform(0.1, 0.5, (days, n_skus)))
    orders.iloc[:, -1] = 0.0                                       # one SKU nobody orders
    delivered.iloc[:, -1] = 0.0
    return Supply(
        orders=orders, delivered=delivered, produced=produced, issued=produced * 0.95,
        group=pd.Series({s: "AB"[i % 2] for i, s in enumerate(skus)}),
        subgroup=pd.Series({s: f"G{i % 3}" for i, s in enumerate(skus)}),
        plants={s: [1000 + i % 3, 1000 + (i + 1) % 3] for i, s in enumerate(skus)},
    )


@pytest.fixture(scope="session")
def supply() -> Supply:
    return make_supply()


@pytest.fixture(scope="session")
def real() -> Supply:
    root = Path(__file__).resolve().parents[1] / DEFAULT_ROOT
    if not (root / "Raw Dataset").exists():
        pytest.skip("SupplyGraph not downloaded (run scripts/fetch_data.sh)")
    return load(root)
