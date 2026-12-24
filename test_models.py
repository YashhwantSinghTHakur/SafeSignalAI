import json
from pathlib import Path

import numpy as np

from labels import LEVELS, TYPES, normalize
from model import VERSION, models, predict
from train import calgary_label, metrics, partition


def test_saved_models_match_report():
    report = json.loads(Path("evaluation.json").read_text())
    assert report["version"] == VERSION
    for name, model, labels in zip(("category", "severity"), models, (TYPES, LEVELS)):
        assert set(model.classes_) == set(labels)
        result = report[name]["test"]
        matrix = np.array(result["confusion_matrix"])
        assert matrix.sum() == result["n"]
        assert np.isclose(matrix.trace()/matrix.sum(), result["accuracy"])
    assert "crashes only" in " ".join(predict("Stalled vehicle blocking the right lane")["flags"])


def test_grouping_and_ambiguous_labels():
    assert partition(normalize("Crash on Route 25.")) == partition(normalize("ACCIDENT on Route 12"))
    assert calgary_label("Traffic incident.") is None
    assert calgary_label("A stalled vehicle near debris") is None


def test_error_direction():
    truth = np.array(["Low", "Medium", "High", "Critical"])
    pred = np.array(["High", "Medium", "Medium", "Low"])
    result = metrics(truth, pred, LEVELS, "Medium")
    assert (result["under"], result["over"], result["critical_missed"]) == (2, 1, 1)
    assert result["under_by_2plus"] == result["over_by_2plus"] == 1
    assert result["mae"] == 1.5


def test_validation_selection_and_runtime_decision():
    report = json.loads(Path("evaluation.json").read_text())["severity"]
    for pair in report["selection"]["validation_checks"].values():
        assert pair["current"]["medium_to_high"] < pair["v4"]["medium_to_high"]
        assert pair["current"]["high_correct"] >= pair["v4"]["high_correct"]
    for text in ["Road closed due to accident", "Accident on a highway", "At exit 14 accident"]:
        row = normalize(text)
        label = models[1].predict([row])[0]
        score = models[1].predict_proba([row])[0, list(models[1].classes_).index(label)]
        output = predict(text)
        assert output["severity"] == label
        assert output["severity_score"] == round(float(score), 4)


def test_cost_sensitive_decision_keeps_original_scores():
    from severity import ImpactModel
    from types import SimpleNamespace
    weights = dict.fromkeys(LEVELS, 1)
    weights["Critical"] = 4
    model = ImpactModel(SimpleNamespace(classes_=np.array(LEVELS)), weights)
    scores = np.array([[.05, .6, .1, .25]])
    assert model.decide(scores).tolist() == ["Critical"]
    assert scores[0, 3] == .25


def test_critical_decision_is_independent_of_high_tuning():
    from severity import context, decisions
    scores = np.tile([.02, .66, .28, .04], (3, 1))
    contexts = np.array([context(t) for t in (
        "all lanes closed", "road closed", "accident")])
    settings = dict(all_closed=.25, disruption=1.1, other=1.75, high=2)
    assert decisions(scores, contexts, settings).tolist() == [3, 1, 1]
    settings["high"] = 3
    assert decisions(scores, contexts, settings).tolist() == [3, 2, 2]


def test_benchmark_constraints():
    original = json.loads(Path("evaluation_v4.json").read_text())["severity"]["test"]
    main = json.loads(Path("evaluation.json").read_text())["severity"]["test"]
    extra = json.loads(Path("impact_check.json").read_text())
    assert extra["version"] == VERSION
    for old, new in [(original, main), (extra["v4"], extra["current"]),
                     (extra["new_test"]["v4"], extra["new_test"]["current"])]:
        a, b = (np.array(d["confusion_matrix"]) for d in (old, new))
        assert np.array_equal(a.sum(axis=1), b.sum(axis=1))
        assert b[1, 2] < a[1, 2]
        assert b[2, 2] >= a[2, 2]
        assert np.array_equal(b[:, 3], a[:, 3])
        assert b[3, 3] >= a[3, 3]
        assert b.trace() > b.sum(axis=1).max()


def test_reviewers_cannot_change_low_or_critical():
    from severity import ReviewedImpact, V4_SETTINGS
    from types import SimpleNamespace
    pipeline = SimpleNamespace(classes_=np.array(LEVELS))
    scores = np.array([[.98, .01, .01, 0], [0, .01, .01, .98],
                       [0, .8, .2, 0], [0, .4, .6, 0]])
    def vote(margin):
        return SimpleNamespace(decision_function=lambda texts: np.full(len(texts), margin))
    for margins, expected in [([9, 9], ["High", "High"]), ([-9, -9], ["Medium", "Medium"]),
                              ([9, -9], ["Medium", "High"])]:
        model = ReviewedImpact(pipeline, [vote(n) for n in margins])
        assert model.settings == V4_SETTINGS
        assert model.decide(scores, ["example"] * 4).tolist() == ["Low", "Critical", *expected]
