from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

import provider
from analysis import read_csv
from engine import calculate, next_step


def click(ui, label):
    next(b for b in ui.button if b.label == label).click().run(timeout=20)
    assert not ui.exception


def test_gemini_workflows(monkeypatch):
    monkeypatch.setattr(provider, "PROVIDER", "gemini")
    monkeypatch.setattr(provider, "secret", lambda name: "test-credential")
    proposed = '{"op":"sum","column":"Sales","group":"Region"}'
    replies = iter([proposed, "South leads at 42,200.", "Eight rows in the sample.",
                    proposed, '{"op":"done"}', "Draft", "Reviewed report"])
    calls = []

    def fake(url, **options):
        assert url.endswith(":generateContent") and "test-credential" not in url
        assert options["headers"]["x-goog-api-key"] == "test-credential"
        assert not options["allow_redirects"]
        calls.append(options["json"])
        response = Mock(status_code=200)
        response.json.return_value = {"candidates":[{"content":{"parts":[{"text":next(replies)}]}}]}
        return response

    monkeypatch.setattr(requests, "post", fake)
    ui = AppTest.from_file("../app.py").run(timeout=20)
    click(ui,"Try sample sales")
    click(ui,"Total Sales by Region")
    assert "42200" in str(calls[1])
    assert ui.session_state["history"][0]["stdout"] == "South leads at 42,200."
    click(ui,"Give me the short version")
    assert ui.session_state["summary"].startswith("Eight")
    ui.text_input[0].set_value("Compare regions")
    click(ui,"Run deep analysis")
    rec = ui.session_state["library"]["Sample sales"]
    assert rec["report"] == "Reviewed report" and len(rec["steps"]) == 1
    assert len(calls) == 7
    click(ui, "New chat")
    assert not ui.session_state["history"]


def test_plans():
    data = read_csv(b"day,group,units,sales\n2024-02-01,Tea,3,15\n2024-03-01,Coffee,9,45")
    assert calculate(data,dict(op="ratio", column="sales", other="units"))["result"].Value.iloc[0] == 5
    assert calculate(data,dict(op="trend", column="sales", group="day"))["result"].Value.tolist() == [15,45]
    assert calculate(data,dict(op="mean", column="units", filter="group", value="Tea"))["result"].Value.iloc[0] == 3
    for bad in [{"op":"unknown"}, {"op":"count","code":"unsupported"}, {"op":"sum","column":"unknown"},
                {"op":"sum", "column":"group"}, {"op":"count", "order":"invalid"}]:
        with pytest.raises(ValueError):
            calculate(data,bad)
    ask = Mock(side_effect=["invalid", '{"op":"count"}'])
    assert next_step(ask,{"question":"How many?", "data":data})["result"].Value.iloc[0] == 2


def test_provider_failure_redacted(monkeypatch):
    monkeypatch.setattr(provider,"secret",lambda name:"test-credential")
    monkeypatch.setattr(provider,"reserve",lambda:None)
    monkeypatch.setattr(requests,"post",Mock(side_effect=requests.Timeout("test-credential")))
    with pytest.raises(provider.LLMError) as exc:
        provider.ask("system","question")
    assert "test-credential" not in str(exc.value)



def test_large_upload_sample():
    raw = b"x\n" + b"12\n"*100001
    df = read_csv(raw, upload=True)
    assert len(df) == 100000 and df.attrs["source_rows"] == 100001
