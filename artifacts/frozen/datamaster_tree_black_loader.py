import re
import unicodedata

def transform_training_rows(rows, rng):
    output = []
    seen = {}
    for row in rows:
        item = dict(row)
        item["text"] = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", item["text"])).strip()
        key = item["text"].casefold()
        prior = seen.get(key)
        if prior is None:
            seen[key] = item["label"]
            output.append(item)
        elif prior != item["label"]:
            output.append(item)
    return output
