import numpy as np

from scout.features import panel
from scout.model import RiskModel, explain, sentence


def _fit(supply):
    p = panel(supply)
    return RiskModel.fit(p[p["t"] < 150]), p[p["t"] >= 150].head(40)


def test_contributions_add_up_to_the_score(supply):
    model, rows = _fit(supply)
    c = model.contributions(rows)
    logit = c.sum(axis=1).to_numpy()
    assert np.allclose(1 / (1 + np.exp(-logit)), model.predict(rows))


def test_json_round_trip(tmp_path, supply):
    model, rows = _fit(supply)
    path = tmp_path / "m.json"
    model.save(path)
    again = RiskModel.load(path)
    assert np.allclose(model.predict(rows), again.predict(rows))


def test_explanation_reads_as_a_sentence(supply):
    model, rows = _fit(supply)
    drivers = explain(model, rows.iloc[0])
    assert 1 <= len(drivers) <= 4
    assert all({"feature", "label", "value"} <= set(d) for d in drivers)
    text = sentence(drivers)
    assert text.startswith(("Raised", "Lowered")) and text.endswith(".")


def test_model_learns_the_toy_signal(supply):
    """Production gaps drive shortfalls in the toy data, so the model must beat a coin flip there."""
    from sklearn.metrics import roc_auc_score
    p = panel(supply)
    train, test = p[(p["t"] < 150) & p["y"].notna()], p[(p["t"] >= 160) & p["y"].notna()]
    assert roc_auc_score(test["y"], RiskModel.fit(train).predict(test)) > 0.55
