import numpy as np
import pandas as pd

from scout.evaluate import metrics, top_k_precision, walk_forward
from scout.features import panel


def test_top_k_precision_counts_daily_flags():
    df = pd.DataFrame({"t": [0, 0, 0, 1, 1, 1], "y": [1, 0, 0, 0, 1, 0], "s": [0.9, 0.1, 0.2, 0.8, 0.7, 0.1]})
    assert top_k_precision(df, "s", k=1) == 0.5      # day 0 right, day 1 wrong
    assert top_k_precision(df, "s", k=2) == 0.5


def test_flat_score_counts_as_random_picking():
    df = pd.DataFrame({"t": np.repeat(range(10), 4), "y": [1, 0, 0, 0] * 10, "base_rate": 0.25})
    m = metrics(df, "base_rate")
    assert m["roc_auc"] == 0.5 and m["top5_precision"] == 0.25


def test_walk_forward_never_trains_on_the_test_window(supply):
    p = panel(supply)
    out = walk_forward(p, starts=(160, 181))
    assert set(out["fold"]) == {160, 181}
    assert out.groupby("fold")["t"].min().ge(pd.Series({160: 160, 181: 181})).all()
    for col in ("scout", "boosted", "persistence"):
        assert out[col].between(0, 1).all()
