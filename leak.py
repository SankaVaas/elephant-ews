import re
from pathlib import Path

data = Path("data/elephant_data")

def sources(split):
    return {re.split(r"[._]rf[._]", p.name)[0] for p in (data / split / "images").iterdir()}

train = sources("train")
for split in ["valid", "test"]:
    s = sources(split)
    print(split, f"{len(s & train)}/{len(s)} source names also in train")