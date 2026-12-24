"""Additional split-safe samples and Medium/High text features."""
import re


from labels import normalize, LEVELS
from sources import EXTRA, MB, WINDOWS, name, rows


def group(text):
    return re.sub(r"\d+", "#", text)


def reserved_groups():
    seen = set()
    for pos, size in WINDOWS.items():
        if size == 1:
            continue
        end = 30 if pos == 0 else 3
        for row in rows(name(pos), (end-size)*MB, offset=size*MB):
            seen.add(group(normalize(row[9])))
    return seen


def supplement(original, partition, positions=EXTRA):
    """Reserve all four test labels, using only Medium/High for training and validation."""
    excluded = reserved_groups()
    excluded.update(group(t) for t in original)
    added = {k: {} for k in ("train", "validation", "test")}
    for pos in positions:
        for row in rows(name(pos), 2*MB):
            if len(row) != 47 or row[1] not in {"1", "2", "3", "4"} or not row[9].strip():
                raise ValueError(f"Unexpected row in {pos}")
            text = normalize(row[9])
            split = partition(text)
            if group(text) not in excluded and (split == "test" or row[1] in ("2", "3")):
                added[split][text, LEVELS[int(row[1])-1]] = None
    return added


def features(text):
    tokens = text.split()
    tags = ["start" + tokens[0]] if tokens else []
    tags.extend("route" + s for s in re.findall(r"\b([a-z]{1,2}) \d+\b", text))
    tags.extend("exitdigits" + str(len(d)) for d in re.findall(r"\bexit (\d+)", text))
    tags.append("numexit" + str(text.count("exit")))
    tags.append("length" + str(min(15,len(tokens))))
    tags.append("numbercount" + str(sum(t.isdigit() for t in tokens)))
    return " ".join([text, *tags])
