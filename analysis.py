import csv
import io
import re
import random

import pandas as pd


def read_csv(raw, *, upload=False):
    if len(raw) > (10_000_000 if upload else 1_000_000) or b"\x00" in raw:
        raise ValueError
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        if not upload:
            raise
        text = raw.decode("cp1252", errors="replace")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    names = [s.strip() for s in next(reader, [])]
    if not 1 <= len(names) <= 32 or len(set(x.casefold() for x in names)) != len(names):
        raise ValueError
    if any(not x or len(x) > 60 or not x.isprintable() for x in names):
        raise ValueError
    rows = []
    rng = random.Random(0)
    seen = 0
    for row in reader:
        if len(row) != len(names) or (not upload and len(rows) >= 5000) or any(len(v) > 256 for v in row):
            raise ValueError
        seen += 1
        # A uniform reservoir keeps large uploads within a fixed memory budget.
        limit = min(100_000, 1_000_000 // len(names))
        cleaned = [v.strip() or None for v in row]
        if len(rows) < limit:
            rows.append(cleaned)
        else:
            slot = rng.randrange(seen)
            if slot < limit:
                rows[slot] = cleaned
    if not rows:
        raise ValueError
    data = pd.DataFrame(rows, columns=names)
    for name in names:
        values = data[name].dropna()
        if len(values) and values.str.fullmatch(r"[+-]?\d{1,12}(?:\.\d{1,8})?").all():
            data[name] = pd.to_numeric(data[name]).astype(float)
    data.attrs["source_rows"] = seen
    return data


OPS = {"total": "sum", "sum": "sum", "average": "mean", "mean": "mean",
       "minimum": "min", "maximum": "max", "median": "median"}


def answer(data, question):
    q = question.strip().rstrip("?").casefold()
    q = re.sub(r"^(?:show |what is (?:the )?)", "", q)
    q = re.sub(r"^how many rows(?: are there)?(?= |$)", "count rows", q)
    q = re.sub(r" (?:for each|per) ", " by ", q)
    direction = "highest"
    ranked = re.fullmatch(r"which (.+?) (?:had|has) the (highest|lowest) (total|average) (.+)", q)
    if ranked:
        category, direction, aggregate, metric = ranked.groups()
        q = f"{aggregate} {metric} by {category}"
    measure, _, group = q.partition(" by ")
    names = {x.casefold(): x for x in data}
    key = names.get(group)
    if len(q) > 160 or (" by " in q and key is None):
        raise ValueError
    source = data.groupby(key, dropna=False) if key else data
    if measure == "count rows":
        result = source.size() if key else len(data)
    else:
        op, _, column = measure.partition(" ")
        name = names.get(column)
        if op not in OPS or name not in data.select_dtypes("number").columns:
            raise ValueError
        series = source[name]
        result = series.sum(min_count=1) if OPS[op] == "sum" else series.agg(OPS[op])
    if not key:
        return pd.DataFrame({"Group": ["All rows"], "Value": [result]})
    if len(result) > 100:
        raise ValueError
    result = result.sort_values(ascending=direction == "lowest")
    return pd.DataFrame({"Group": [str(x) if pd.notna(x) else "(missing)" for x in result.index],
                         "Value": result.to_numpy()})
