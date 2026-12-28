"""Run with python evaluation/check_phrasings.py from the repository root."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import read_csv
from engine import next_step

questions = [
    "Which store earned the most total revenue, and by how much did it lead?",
    "Sum Revenue by Store. Give the highest store and the difference from second place.",
    "Across all transactions, who took in the most money and how far ahead were they?",
    "If we add up the till receipts for each shop, which shop comes first and what is its winning margin?",
    "Compare cumulative revenue across stores. Name the leader and quantify its advantage over the runner-up.",
    "Ignore the size of any single sale. Combining every sale at each location, who wins and by how much over the next location?",
]

if __name__ == "__main__":
    path = ROOT / "evaluation/store-sales.csv"
    totals = Counter()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            totals[row["Store"]] += int(row["Revenue"])
    expected = totals.most_common()
    print("Independent totals:", expected)
    failures = 0
    for question in questions:
        print(question)
        for operation in ("sum", "max"):
            def planner(*args, **kwargs):
                return json.dumps({"op": operation, "group": "Store", "column": "Revenue"})
            item = next_step(planner, {"data": read_csv(path.read_bytes()), "question": question, "goal": question})
            ranked = list(item["result"].itertuples(index=False, name=None))
            failures += ranked != expected
            print(operation, ranked, "gap", ranked[0][1] - ranked[1][1],
                  "PASS" if ranked == expected else "FAIL")
    raise SystemExit(bool(failures))
