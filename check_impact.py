"""Compare current and earlier impact models on reserved and supplemental ranges."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from labels import ARTIFACT, LEVELS, normalize
from sources import MB, WINDOWS, rows, name
from severity import ImpactModel, V3_WEIGHTS, TieredImpact
from boundary import supplement
from train import examples, metrics, partition


def group(text):
    return re.sub(r"\d+", "#", text)


def main():
    version, models = joblib.load(ARTIFACT)
    original = {}
    seen = set()
    for _, report, _, label in examples():
        text = normalize(report)
        seen.add(group(text))
        if label and partition(text) == "train":
            original[text, label] = None

    extra = {}
    for pos, size in WINDOWS.items():
        if size == 1:
            continue
        # Use complete lines strictly after the original byte window.
        end = 30 if pos == 0 else 3
        for row in rows(name(pos), (end-size)*MB, offset=size*MB):
            if len(row) != 47 or row[1] not in {"1", "2", "3", "4"} or not row[9].strip():
                raise ValueError(f"Unexpected row in {pos}")
            text = normalize(row[9])
            if group(text) not in seen:
                extra[text, LEVELS[int(row[1])-1]] = None

    x, y = zip(*original)
    old = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(C=4, class_weight="balanced", max_iter=400, random_state=42))
    old.fit(x, y)
    vx, vy = map(np.array, zip(*extra))
    result = {"version":version}
    previous = ImpactModel(models[1].pipeline, V3_WEIGHTS)
    ref = TieredImpact(models[1].pipeline, models[1].settings)
    for key, model in [("v1", old), ("v3", previous), ("v4", ref), ("current", models[1])]:
        m = metrics(vy, model.predict(vx), LEVELS, "Medium")
        result[key] = m
        print(key, m["n"], m["majority_accuracy"], m["accuracy"], m["confusion_matrix"])
    pairs = supplement((normalize(t) for _,t,_,l in examples() if l), partition)["test"]
    sx, sy = map(np.array, zip(*pairs))
    for sample, mask in [("new_test", np.ones(len(sy), dtype=bool)),
                         ("new_boundary_test", np.isin(sy, ["Medium", "High"]))]:
        result[sample] = {}
        for key, model in [("v4", ref), ("current", models[1])]:
            m = metrics(sy[mask], model.predict(sx[mask]), LEVELS, "Medium")
            result[sample][key] = m
            print(sample, key, m["n"], m["majority_accuracy"], m["accuracy"], m["confusion_matrix"])
    Path("impact_check.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
