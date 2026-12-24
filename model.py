import re

import joblib

from labels import ARTIFACT, LEVELS, TYPES, normalize

# Load only the locally generated artifact. Run python train.py to rebuild it.
VERSION, models = joblib.load(ARTIFACT)


def extract(report):
    patterns = {
        "location": r"\b(?:on|at|near|along)\s+([^,;.\n]+)",
        "conditions": r"\b(?:(?:one|two|all|left|right|single|multiple|\d+) lanes? (?:blocked|closed|open)|icy|wet|foggy|flooded|dry|debris|road clear|shoulder only)\b",
        "injuries": r"\b(?:(?:no|possible|suspected|reported|unknown|unconfirmed|not)\s+)?(?:injur(?:y|ies|ed)|hurt|trapped|unconscious|fatality)\b",
    }
    return {k: ", ".join(re.findall(p, report, re.I)) for k, p in patterns.items()}


def predict(report):
    facts = extract(report)
    result = {"model": VERSION, "facts": facts}
    flags = [f"Missing {k}" for k, v in facts.items() if not v]
    if re.search(r"\b(possible|possibly|suspected|unknown|maybe|unconfirmed|no|not)\b|\?", report, re.I):
        flags.append("Check uncertainty or negation")
    inputs = [normalize(report)]
    for key, model in zip(("category", "severity"), models):
        scores = model.predict_proba(inputs)
        label = model.decide(scores, inputs)[0] if key == "severity" else model.classes_[scores.argmax()]
        result[key] = str(label)
        chosen_score = scores[0, list(model.classes_).index(label)]
        result[key + "_score"] = round(float(chosen_score), 4)
        if chosen_score < .7:
            flags.append(f"Low {key} confidence")
    if result["category"] != "Collision":
        flags.append("Severity model trained on crashes only. Review impact manually.")
    if facts["injuries"]:
        flags.append("Traffic impact does not measure injury severity")
    result["flags"] = flags
    return result
