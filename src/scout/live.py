"""The live service core: replays the real 2023 history one day at a time, as if each day were today.

SCOUT goes live on day GO_LIVE having been trained only on labels it could have known by then, then
retrains every 7 days on what it has seen since. A score's outcome is shown once 7 days have passed.
Nothing here knows about HTTP; server.py wraps it.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Supply
from .features import FEATURES, HORIZON, THRESHOLD, build_features, build_labels, panel
from .model import RiskModel, explain, sentence

GO_LIVE = 120          # 2 May 2023
RETRAIN_EVERY = 7
TOP_K = 5


@dataclass
class Snapshot:
    day: int
    scores: pd.DataFrame      # one row per sku: risk, rank and features for that day


@dataclass
class Live:
    supply: Supply
    go_live: int = GO_LIVE
    retrain_every: int = RETRAIN_EVERY
    day: int = 0
    feats: dict = field(default_factory=dict)
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    model: RiskModel | None = None
    trained_through: int = -1
    history: dict[int, pd.DataFrame] = field(default_factory=dict)  # day -> scores
    retrains: list[dict] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self):
        self.feats = build_features(self.supply)
        self.rows = panel(self.supply, self.feats).set_index(["t", "sku"]).sort_index()
        self.y, self.fill_next = build_labels(self.supply)
        self.reset()

    # ---- clock -------------------------------------------------------------
    @property
    def last_day(self) -> int:
        return len(self.supply.dates) - 1

    @property
    def date(self) -> pd.Timestamp:
        return self.supply.dates[self.day]

    def reset(self) -> None:
        with self.lock:
            self.history.clear()
            self.retrains.clear()
            self.model = None
            self.day = self.go_live
            self._score_day(self.day)

    def step(self, n: int = 1) -> int:
        with self.lock:
            for _ in range(n):
                if self.day >= self.last_day:
                    break
                self.day += 1
                self._score_day(self.day)
            return self.day

    def seek(self, day: int) -> int:
        with self.lock:
            day = int(np.clip(day, self.go_live, self.last_day))
            if day < self.day:
                self.reset()
            return self.step(day - self.day)

    # ---- model -------------------------------------------------------------
    def _train_if_due(self, day: int) -> None:
        if self.model is not None and (day - self.go_live) % self.retrain_every:
            return
        known = day - HORIZON - 1          # last day whose next-week outcome is already in
        rows = self.rows.loc[: known].reset_index()
        rows = rows[rows["y"].notna()]
        self.model = RiskModel.fit(rows, FEATURES)
        self.trained_through = known
        self.retrains.append({"day": day, "date": str(self.supply.dates[day].date()), "rows": int(len(rows)),
                              "trained_through": str(self.supply.dates[known].date())})

    def _score_day(self, day: int) -> None:
        self._train_if_due(day)
        today = self.rows.loc[day].copy()
        today["risk"] = self.model.predict(today)
        today["rank"] = today["risk"].rank(ascending=False, method="first").astype(int)
        self.history[day] = today

    # ---- views -------------------------------------------------------------
    def outcome(self, day: int, sku: str) -> dict | None:
        """Next-week result for a score made on `day`, once it is known by today."""
        if day + HORIZON > self.day:
            return None
        f = self.fill_next.iloc[day][sku]
        if not np.isfinite(f):
            return {"known": True, "fill": None, "shortfall": None}
        return {"known": True, "fill": round(float(f), 3), "shortfall": bool(f < THRESHOLD)}

    def sku_view(self, sku: str, row: pd.Series) -> dict:
        drivers = explain(self.model, row)
        return {
            "sku": sku, "group": str(self.supply.group[sku]), "subgroup": str(self.supply.subgroup[sku]),
            "plants": self.supply.plants[sku], "risk": round(float(row["risk"]), 4), "rank": int(row["rank"]),
            "fill_7": None if not np.isfinite(row["fill_7"]) else round(float(row["fill_7"]), 3),
            "orders_7": round(float(self.supply.orders[sku].iloc[self.day - 6: self.day + 1].sum()), 1),
            "drivers": drivers, "why": sentence(drivers),
        }

    def plants_view(self, scores: pd.DataFrame) -> list[dict]:
        """Plant risk = share of the plant's recent order volume sitting on SKUs that may fall short
        (order-weighted mean of SKU risk over the SKUs the plant makes)."""
        orders28 = self.supply.orders.iloc[max(0, self.day - 27): self.day + 1].sum()
        out = []
        for plant, all_skus in self.supply.plant_skus().items():
            skus = [s for s in all_skus if s in scores.index]
            if not skus:
                continue
            w = orders28[skus].to_numpy(dtype=float)
            r = scores.loc[skus, "risk"].to_numpy(dtype=float)
            risk = float((w * r).sum() / w.sum()) if w.sum() > 0 else float(r.mean())
            top = scores.loc[skus, "risk"].idxmax()
            out.append({"plant": plant, "risk": round(risk, 4), "skus": skus, "n_skus": len(skus),
                        "top_sku": top, "top_risk": round(float(scores.loc[top, "risk"]), 4)})
        return sorted(out, key=lambda p: -p["risk"])

    def track_record(self) -> dict:
        """How the daily top-5 alerts have done so far, on days whose outcome is now known."""
        hits = flags = 0
        days = 0
        for d, sc in self.history.items():
            if d + HORIZON > self.day:
                continue
            top = sc.sort_values("risk", ascending=False).head(TOP_K).index
            res = [self.outcome(d, s) for s in top]
            res = [r for r in res if r and r["shortfall"] is not None]
            flags += len(res)
            hits += sum(r["shortfall"] for r in res)
            days += 1
        base = self.y.iloc[self.go_live: max(self.go_live, self.day - HORIZON + 1)].stack().mean()
        return {"days": days, "flags": flags, "hits": hits,
                "hit_rate": round(hits / flags, 3) if flags else None,
                "random_hit_rate": None if not np.isfinite(base) else round(float(base), 3)}

    def state(self) -> dict:
        with self.lock:
            sc = self.history[self.day]
            skus = [self.sku_view(s, sc.loc[s]) for s in sc.sort_values("risk", ascending=False).index]
            recent = [self.history[d] for d in range(max(self.go_live, self.day - 20), self.day + 1)]
            for v in skus:
                v["spark"] = [round(float(h.loc[v["sku"], "risk"]), 3) for h in recent if v["sku"] in h.index]
            idle = [s for s in self.supply.skus if s not in sc.index]
            return {
                "day": self.day, "date": str(self.date.date()), "go_live": self.go_live, "last_day": self.last_day,
                "first_date": str(self.supply.dates[self.go_live].date()), "last_date": str(self.supply.dates[-1].date()),
                "horizon_days": HORIZON, "threshold": THRESHOLD, "top_k": TOP_K,
                "model": {"kind": "logistic regression", "features": len(FEATURES), "retrains": len(self.retrains),
                          "trained_through": str(self.supply.dates[self.trained_through].date())},
                "skus": skus, "idle": idle, "plants": self.plants_view(sc), "track_record": self.track_record(),
                "excluded": self.supply.excluded,
            }

    def sku_history(self, sku: str) -> dict:
        with self.lock:
            if sku not in self.supply.skus:
                raise KeyError(sku)
            pts = []
            for d in sorted(self.history):
                if sku not in self.history[d].index:
                    continue
                o = self.outcome(d, sku)
                pts.append({"day": d, "date": str(self.supply.dates[d].date()),
                            "risk": round(float(self.history[d].loc[sku, "risk"]), 4),
                            "fill_next": None if not o else o["fill"], "shortfall": None if not o else o["shortfall"]})
            today = self.history[self.day]
            if sku in today.index:
                view = self.sku_view(sku, today.loc[sku])
            else:
                view = {"sku": sku, "group": str(self.supply.group[sku]), "subgroup": str(self.supply.subgroup[sku]),
                        "plants": self.supply.plants[sku], "risk": None, "rank": None, "drivers": [],
                        "why": "Not scored today: no orders in the last 28 days."}
            past = self.supply.delivered[sku].iloc[: self.day + 1].tail(42)
            orders = self.supply.orders[sku].iloc[: self.day + 1].tail(42)
            view.update({"history": pts, "recent": [{"date": str(i.date()), "orders": float(orders[i]), "delivered": float(past[i])} for i in past.index]})
            return view
