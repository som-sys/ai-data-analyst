import pytest
from streamlit.testing.v1 import AppTest
from analysis import read_csv, answer


@pytest.mark.parametrize("raw", [b"", b"A,a\n1,2", b"x,y\n3", b"a\n" + b"x"*257,
                                  b"x\n"+b"1\n"*5001, b"\xff", b"A"*1000001])
def test_limits(raw):
    with pytest.raises(ValueError):
        read_csv(raw)


def test_questions():
    df = read_csv(b"City,Sales\nA,2\nA,4\nB,9")
    assert answer(df, "Average Sales by City").Value.tolist() == [9, 3]
    assert answer(df, "Count rows").Value.iloc[0] == 3
    for q in ["forecast tomorrow", "total City", "total Sales by Year"]:
        with pytest.raises(ValueError):
            answer(df, q)


def button(ui, label):
    return next(b for b in ui.button if b.label == label).click().run(timeout=20)


def test_ui(monkeypatch):
    import provider
    monkeypatch.setattr(provider, "secret", lambda name: "")
    ui = AppTest.from_file("../app.py").run(timeout=15)
    button(ui, "Try sample sales")
    assert not ui.exception
    button(ui, "Total Sales by Region")
    assert not ui.exception
    assert ui.session_state["history"][-1]["result"].Value.iloc[0] == 42200
    ui.session_state["pending_q"] = "Count rows"
    ui.run(timeout=15)
    assert ui.session_state["history"][-1]["result"].Value.iloc[0] == 8
    assert not ui.exception


def test_rank_and_count():
    data = read_csv(b"Region,Sales\nEast,5\nWest,7\nEast,1")
    assert answer(data, "Which region had the highest total sales?").Group.iloc[0] == "West"
    assert answer(data, "Which region has the lowest average sales?").Value.iloc[0] == 3
    assert answer(data, "How many rows per region?").Value.tolist() == [2, 1]
    with pytest.raises(ValueError):
        answer(data, "Which region had the highest total sales last week?")
