import re
from pathlib import Path

TYPES = ("Collision", "Stalled vehicle", "Road hazard", "Congestion")
LEVELS = ("Low", "Medium", "High", "Critical")
ARTIFACT = Path(__file__).with_name("traffic.joblib")


def normalize(text):
    text = re.sub(r"\b(?:collision|crash)\b", "accident", text.lower())
    text = re.sub(r"\b(?:disabled|broken down)\b", "stalled", text)
    text = re.sub(r"\b(?:congestion|traffic jam)\b", "delays", text)
    return " ".join(re.findall(r"[a-z]+|\d+", text))
