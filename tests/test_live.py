import pytest

from scout.features import HORIZON
from scout.live import Live


@pytest.fixture()
def live(supply):
    return Live(supply, go_live=120)


def test_clock_moves_and_resets(live):
    assert live.day == 120
    assert live.step(5) == 125
    assert live.seek(130) == 130
    assert live.seek(121) == 121 and len(live.history) == 2      # going back replays from the start
    live.reset()
    assert live.day == 120 and len(live.history) == 1
    assert live.seek(10_000) == live.last_day


def test_model_only_knows_outcomes_already_in(live):
    for _ in range(20):
        live.step()
        assert live.trained_through <= live.day - HORIZON - 1
    assert len(live.retrains) == 3                                 # days 120, 127, 134


def test_outcomes_stay_hidden_until_a_week_has_passed(live):
    live.seek(140)
    assert live.outcome(140, "SKU0") is None
    assert live.outcome(133, "SKU0")["known"] is True


def test_state_has_board_plants_and_track_record(live):
    live.seek(150)
    s = live.state()
    risks = [x["risk"] for x in s["skus"]]
    assert risks == sorted(risks, reverse=True)
    assert "SKU7" in s["idle"]
    assert {p["plant"] for p in s["plants"]} == {1000, 1001, 1002}
    tr = s["track_record"]
    assert tr["flags"] > 0 and 0 <= tr["hit_rate"] <= 1
