from pathlib import Path

import pytest
from analysis import answer, read_csv

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.mark.parametrize("filename,rows,question,expected_groups", [
    ("retail_orders.csv", 120, "Total Sales by Region", 4),
    ("support_tickets.csv", 95, "Average ResolutionHours by Channel", 3),
])
def test_downloadable_examples(filename, rows, question, expected_groups):
    data = read_csv((SAMPLES / filename).read_bytes(), upload=True)
    assert len(data) == rows
    assert answer(data, "Count rows").Value.iloc[0] == rows
    assert len(answer(data, question)) == expected_groups
