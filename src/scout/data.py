"""Load the SupplyGraph dataset (real daily data from an FMCG company in Bangladesh, Jan to Aug 2023).

Four daily series per SKU: sales orders, production, factory issue (stock sent from the plant)
and delivery to distributors. Static data: product group, sub-group and the plants that make each SKU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("data/supplygraph")
_HOMO = Path("Raw Dataset/Homogenoeus")  # spelling as in the dataset


@dataclass
class Supply:
    orders: pd.DataFrame      # dates x skus, units ordered by distributors
    delivered: pd.DataFrame   # units delivered to distributors
    produced: pd.DataFrame    # units produced
    issued: pd.DataFrame      # units issued from the factory
    group: pd.Series          # sku -> product group (A, E, M, P, S)
    subgroup: pd.Series       # sku -> product sub-group
    plants: dict[str, list[int]]          # sku -> plants that make it
    excluded: dict[str, str] = field(default_factory=dict)  # sku -> why it was left out

    @property
    def skus(self) -> list[str]:
        return list(self.orders.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.orders.index

    def plant_skus(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        for sku, ps in self.plants.items():
            for p in ps:
                out.setdefault(p, []).append(sku)
        return {p: sorted(v) for p, v in sorted(out.items())}


def _series(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "date"
    return df.astype(float).clip(lower=0)


def load(root: str | Path = DEFAULT_ROOT, min_delivery_share: float = 0.10) -> Supply:
    """Load and clean the dataset.

    SKUs whose deliveries add up to less than `min_delivery_share` of their orders over the whole
    period are left out: their deliveries are almost certainly booked under another code, so their
    "shortfall" is a bookkeeping artefact that any model would predict trivially.
    """
    base = Path(root) / _HOMO
    if not base.exists():
        raise FileNotFoundError(f"SupplyGraph not found at {base}. Run scripts/fetch_data.sh first.")
    t = base / "Temporal Data" / "Unit"
    orders = _series(t / "Sales Order.csv")
    delivered = _series(t / "Delivery To distributor.csv")
    produced = _series(t / "Production .csv")
    issued = _series(t / "Factory Issue.csv")
    for df in (delivered, produced, issued):
        if list(df.columns) != list(orders.columns) or not df.index.equals(orders.index):
            raise ValueError("SupplyGraph series are not aligned")

    groups = pd.read_csv(base / "Nodes" / "Node Types (Product Group and Subgroup).csv").drop_duplicates("Node").set_index("Node")
    pl = pd.read_csv(base / "Nodes" / "Nodes Type (Plant & Storage).csv").drop_duplicates(["Node", "Plant"])
    plants = {sku: sorted(int(p) for p in g["Plant"]) for sku, g in pl.groupby("Node")}

    excluded: dict[str, str] = {}
    share = delivered.sum() / orders.sum().replace(0, np.nan)
    for sku in orders.columns:
        if not np.isfinite(share[sku]) or share[sku] < min_delivery_share:
            excluded[sku] = f"deliveries are {0 if not np.isfinite(share[sku]) else share[sku]:.0%} of orders over the whole period"
        elif sku not in plants:
            excluded[sku] = "no plant listed"
    keep = [s for s in orders.columns if s not in excluded]
    return Supply(
        orders=orders[keep], delivered=delivered[keep], produced=produced[keep], issued=issued[keep],
        group=groups.loc[keep, "Group"], subgroup=groups.loc[keep, "Sub-Group"],
        plants={s: plants[s] for s in keep}, excluded=excluded,
    )
