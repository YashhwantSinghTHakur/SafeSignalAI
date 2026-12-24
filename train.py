"""Train and evaluate on cached incident descriptions only."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from labels import ARTIFACT, TYPES, LEVELS, normalize
from severity import select_impact
from boundary import supplement
from sources import MB, WINDOWS, name, rows


def calgary_label(text):
    rules = [r"\b(?:two|2|multi|three|3)[ -]?vehicle (?:incident|incidnet)\b",
             r"\bstalled\b",
             r"\b(?:signals?|debris|hazard|icy|flooding|pothole|downed|fallen tree|oil spill)\b"]
    matches = [i for i, pattern in enumerate(rules) if re.search(pattern, text, re.I)]
    return TYPES[matches[0]] if len(matches) == 1 else None


def examples():
    for pos, size in WINDOWS.items():
        for row in rows(name(pos), size*MB):
            if len(row) != 47 or row[1] not in {"1", "2", "3", "4"} or not row[9].strip():
                raise ValueError(f"Unexpected accident row in {pos}: {len(row)}")
            yield "US-Accidents", row[9], TYPES[0], LEVELS[int(row[1])-1]
    for row in rows(Path("congestion.csv"), 4*MB):
        if not row[0].startswith("C-") or not row[10].strip():
            raise ValueError("Unexpected congestion row")
        yield "US-Congestion", row[10], TYPES[3], None
    with open("calgary.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            text = row["description"]
            label = calgary_label(text)
            if label:
                yield "Calgary", text, label, None


def partition(text):
    group = re.sub(r"\d+", "#", text)
    n = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 70 else "validation" if n < 85 else "test"


def metrics(truth, pred, labels, majority):
    cm = confusion_matrix(truth, pred, labels=labels)
    scores = classification_report(truth, pred, labels=labels, output_dict=True, zero_division=0)
    result = dict(n=len(truth), accuracy=float(np.mean(pred == truth)),
                  majority_accuracy=float(np.mean(truth == majority)),
                  macro_f1=scores["macro avg"]["f1-score"], labels=labels,
                  confusion_matrix=cm.tolist(), per_class={k:scores[k] for k in labels})
    if labels == LEVELS:
        delta = np.arange(4)[None, :] - np.arange(4)[:, None]
        result.update(under=int(cm[delta < 0].sum()), over=int(cm[delta > 0].sum()),
                      under_by_2plus=int(cm[delta <= -2].sum()),
                      over_by_2plus=int(cm[delta >= 2].sum()),
                      mae=float((cm * abs(delta)).sum()/len(truth)),
                      critical_missed=int(cm[3,:3].sum()))
    return result


def main():
    digest = hashlib.sha256()
    datasets = {"category": {}, "severity": {}}
    counts = Counter()
    for source, report, category, severity in examples():
        counts[source] += 1
        text = normalize(report)
        digest.update(repr((source, text, category, severity)).encode())
        # Keep one observation per distinct description and label.
        datasets["category"][text, category] = source
        if severity:
            datasets["severity"][text, severity] = source
    version = "traffic-impact-v5-" + digest.hexdigest()[:10]
    results = dict(version=version, sklearn=sklearn.__version__, source_rows=counts)
    models = []
    for task, labels in [("category", TYPES), ("severity", LEVELS)]:
        data = datasets[task]
        x, y = map(np.array, zip(*data))
        split = np.array([partition(t) for t in x])
        source = np.array(list(data.values()))
        train, val = split == "train", split == "validation"
        majority = Counter(y[train].tolist()).most_common(1)[0][0]
        stats = {"train":Counter(y[train].tolist()), "majority":majority, "selection":{}}
        if task == "severity":
            extra = supplement(x, partition)
            for pair in extra["train"]:
                digest.update(repr(pair).encode())
            version = "traffic-impact-v5-" + digest.hexdigest()[:10]
            results["version"] = version
            model, stats["selection"] = select_impact(x[train], y[train], x[val], y[val], extra)
            stats["supplement"] = {k: dict(Counter(l for _, l in d)) for k,d in extra.items()}
        else:
            best = -1
            for weight in [None, "balanced"]:
                pipeline = make_pipeline(
                    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                    LogisticRegression(C=4, class_weight=weight, max_iter=400, random_state=42))
                pipeline.fit(x[train], y[train])
                score = f1_score(y[val], pipeline.predict(x[val]), average="macro")
                stats["selection"][str(weight)] = float(score)
                if score > best:
                    best, model, stats["class_weight"] = score, pipeline, weight
        models.append(model)
        for split_name in ["validation", "test"]:
            mask = split == split_name
            guesses = model.predict(x[mask])
            m = metrics(y[mask], guesses, labels, majority)
            m["by_source"] = {s:dict(n=int(sum(source[mask]==s)),
                accuracy=float(np.mean((guesses == y[mask])[source[mask]==s])))
                for s in sorted(set(source[mask].tolist()))}
            if task == "category" and split_name == "test":
                # Diagnostic only. Remove lexical cues used to assign weak labels.
                masked = [re.sub(r"\b(?:stalled|signals?|debris|hazard|icy|flooding|pothole|downed|fallen tree|oil spill|two|2|multi|three|3)\b", "", t)
                          for t in x[mask]]
                stats["masked_test"] = metrics(y[mask], model.predict(masked), labels, majority)
            stats[split_name] = m
            print(task, split_name, m["n"], m["accuracy"], m["macro_f1"], m["confusion_matrix"])
        results[task] = stats
    tmp = ARTIFACT.with_suffix(".tmp")
    joblib.dump((version, models), tmp, compress=3)
    tmp.replace(ARTIFACT)
    Path("evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
