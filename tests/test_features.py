import numpy as np
import pandas as pd

from scout.features import FEATURES, HORIZON, THRESHOLD, WARMUP, build_features, build_labels, panel


def test_features_use_only_the_past(supply):
    """Changing everything after day t must not change any feature on or before day t."""
    t = 150
    before = build_features(supply)
    o, d, p, q = (x.copy() for x in (supply.orders, supply.delivered, supply.produced, supply.issued))
    for frame in (o, d, p, q):
        frame.iloc[t + 1:] = frame.iloc[t + 1:] * 7 + 3
    after = build_features(supply, orders=o, delivered=d, produced=p, issued=q)
    for name in FEATURES:
        pd.testing.assert_frame_equal(before[name].iloc[: t + 1], after[name].iloc[: t + 1], check_names=False, obj=name)


def test_label_is_next_week_fill_below_threshold(supply):
    y, fill = build_labels(supply)
    day, sku = 60, "SKU0"
    o = supply.orders[sku].iloc[day + 1: day + 1 + HORIZON].sum()
    dl = supply.delivered[sku].iloc[day + 1: day + 1 + HORIZON].sum()
    assert np.isclose(fill[sku].iloc[day], dl / o)
    assert y[sku].iloc[day] == float(dl / o < THRESHOLD)
    assert y.iloc[-HORIZON:].isna().all().all()      # the last week has no outcome yet


def test_panel_skips_warmup_and_skus_nobody_orders(supply):
    p = panel(supply)
    assert p["t"].min() >= WARMUP - 1
    assert "SKU7" not in set(p["sku"])
    assert set(FEATURES) <= set(p.columns)
    assert p["y"].dropna().isin([0.0, 1.0]).all()
