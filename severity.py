"""Text features, validation search and cost-sensitive decisions for crash impact."""
import re
from boundary import features

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from labels import LEVELS


def impact_text(text):
    # normalize() already lowercases and removes punctuation.
    tags = []
    if re.search(r"\b(road(?:way)? (?:is )?(?:closed|blocked)|all (?:\w+ ){0,2}lanes (?:are )?(?:closed|blocked)|closed (?:at|between)|full closure)\b", text):
        tags.append("fullclosure")
    if re.search(r"\b(?:left|right|one|single) lane (?:closed|blocked)\b", text):
        tags.append("partialclosure")
    return " ".join(["startreport", text, "endreport", *tags])


class ImpactModel:
    """Return original scores for display, and use explicit costs for the decision."""
    def __init__(self, pipeline, multipliers):
        self.pipeline = pipeline
        self.classes_ = pipeline.classes_
        self.weights = np.array([multipliers[label] for label in self.classes_])

    def predict_proba(self, reports):
        return self.pipeline.predict_proba(reports)

    def decide(self, scores):
        return self.classes_[(scores * self.weights).argmax(axis=1)]

    def predict(self, reports):
        return self.decide(self.predict_proba(reports))


def summarize(cm):
    tp = cm.diagonal()
    totals = cm.sum(1)
    calls = cm.sum(0)
    return dict(accuracy=float(tp.sum()/cm.sum()),
                macro_f1=float(np.mean(2*tp/np.maximum(totals+calls, 1))),
                high_recall=float(tp[2]/max(1, totals[2])),
                low_recall=float(tp[0]/max(1, totals[0])),
                critical_recall=float(tp[3]/max(1, totals[3])),
                critical_precision=float(tp[3]/max(1, calls[3])),
                critical_missed=int(totals[3]-tp[3]),
                false_critical=int(calls[3]-tp[3]))


V3_WEIGHTS = dict(Low=2, Medium=1, High=2.5, Critical=16)
ALL_CLOSED = re.compile(r"\ball (?:\w+ ){0,2}lanes (?:are )?closed\b")
DISRUPTION = re.compile(r"\b(closed|closure|lanes blocked|overturned|jackknifed|serious|fatal|trapped|fire)\b")


def context(text):
    if ALL_CLOSED.search(text):
        return 0
    return 1 if DISRUPTION.search(text) else 2


def decisions(scores, contexts, settings):
    """Input and output in ordinal LEVELS order. Keep High tuning independent of Critical."""
    low, medium, high, critical = scores.T
    thresholds = np.choose(contexts, [settings["all_closed"], settings["disruption"], settings["other"]])
    reference = np.maximum.reduce([2 * low, medium, 2.5 * high])
    critical_call = 16 * critical >= reference * thresholds
    remaining = np.argmax([2 * low, medium, settings["high"] * high], axis=0)
    return np.where(critical_call, 3, remaining)


class TieredImpact(ImpactModel):
    def __init__(self, pipeline, settings):
        super().__init__(pipeline, V3_WEIGHTS)
        self.settings = settings

    def decide(self, scores, reports):
        ordered = scores[:, [list(self.classes_).index(k) for k in LEVELS]]
        contexts = np.array([context(text) for text in reports])
        return np.asarray(LEVELS)[decisions(ordered, contexts, self.settings)]

    def predict(self, reports):
        return self.decide(self.predict_proba(reports), reports)


def fit_reference(x, y):
    vectorizer = CountVectorizer(preprocessor=impact_text, binary=True, min_df=3,
                                 token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))
    classifier = LogisticRegression(C=.25, max_iter=500, random_state=42)
    return ImpactModel(make_pipeline(vectorizer, classifier).fit(x, y), V3_WEIGHTS)


V4_SETTINGS = dict(all_closed=.25, disruption=1.1, other=1.75, high=2.7)


class ReviewedImpact(TieredImpact):
    """Two independent feature representations must agree to revise a Medium/High call."""

    def __init__(self, pipeline, reviewers):
        super().__init__(pipeline, V4_SETTINGS)
        self.reviewers = reviewers

    def decide(self, scores, reports):
        result = super().decide(scores, reports)
        mask = np.isin(result, ["Medium", "High"])
        if not mask.any():
            return result
        columns = list(self.classes_)
        odds = (2.7 * scores[mask, columns.index("High")] /
                np.maximum(scores[mask, columns.index("Medium")], 1e-15))
        margin = .5 * np.log(np.maximum(odds, 1e-15))
        texts = np.asarray(reports)[mask]
        votes = np.array([lr.decision_function(texts) + 1 + margin for lr in self.reviewers])
        revised = result[mask]
        revised[votes.max(axis=0) < -.30] = "Medium"
        revised[votes.min(axis=0) > .25] = "High"
        result[mask] = revised
        return result


def select_impact(x, y, vx, vy, extra):
    base = fit_reference(x, y)
    previous = TieredImpact(base.pipeline, V4_SETTINGS)
    pairs = [(t, l) for t, l in zip(x, y) if l in ("Medium", "High")]
    pairs.extend(extra["train"])
    tx, ty = zip(*pairs)
    reviewers = []
    for preprocessor in (impact_text, features):
        vectorizer = CountVectorizer(preprocessor=preprocessor, binary=True, min_df=2,
                                     token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))
        lr = LogisticRegression(C=.5, max_iter=400, random_state=42)
        reviewers.append(make_pipeline(vectorizer, lr).fit(tx, np.asarray(ty) == "High"))
    model = ReviewedImpact(base.pipeline, reviewers)
    stats = dict(reviewer_training_rows=len(pairs), validation_checks={})
    sx, sy = map(np.array, zip(*extra["validation"]))
    for name, texts, truth in [("original", vx, vy), ("supplement", sx, sy)]:
        scores = model.predict_proba(texts)
        prior = previous.decide(scores, texts)
        revised = model.decide(scores, texts)
        if not np.array_equal(prior == "Critical", revised == "Critical"):
            raise ValueError("Critical decisions changed")
        def count(labels):
            return dict(medium_to_high=int(sum((truth == "Medium") & (labels == "High"))),
                        high_correct=int(sum((truth == "High") & (labels == "High"))),
                        accuracy=float(np.mean(labels == truth)))
        old, new = count(prior), count(revised)
        stats["validation_checks"][name] = dict(v4=old, current=new)
        if (new["medium_to_high"] >= old["medium_to_high"] or
                new["high_correct"] < old["high_correct"] or
                (name == "original" and new["accuracy"] <= np.mean(truth == "Medium"))):
            raise ValueError(f"Medium/High validation failed on {name}: {old}, {new}")
    print(stats)
    return model, stats
