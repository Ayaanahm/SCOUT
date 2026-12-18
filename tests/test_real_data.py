"""Checks on the real SupplyGraph data. Skipped when it has not been downloaded."""
from scout.data import load  # noqa: F401


def test_real_data_shape(real):
    assert len(real.dates) == 221
    assert len(real.skus) == 32 and len(real.excluded) == 9
    assert (real.orders >= 0).all().all() and (real.delivered >= 0).all().all()
    assert all(real.plants[s] for s in real.skus)
