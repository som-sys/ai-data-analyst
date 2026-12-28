from unittest.mock import Mock
import json
import pytest

import recovery
from analysis import read_csv
from engine import next_step, ranked_answer

STORES = b"Store,Revenue,Orders\nA,100,5\nB,200,8\nA,50,3\nB,75,2"
QUESTION = "Which store earned the most total revenue, and by how much did it lead?"


@pytest.mark.parametrize("deep", [False, True])
def test_highest_total_is_not_largest_transaction(deep):
    wrong = {"op":"max","column":"Revenue","group":"Store","order":"asc"}
    item = next_step(Mock(return_value=json.dumps(wrong)),
                     {"data":read_csv(STORES), "goal":QUESTION,
                      "question":QUESTION, "has_results":False}, deep=deep)
    assert item["result"].Value.tolist() == [275, 150]
    assert "125 ahead of Store A" in ranked_answer(item, QUESTION)
    assert ".sum(" in item["code"]


@pytest.mark.parametrize("question,op,expected", [
    ("Highest single Revenue by Store", "max", [200,100]),
    ("Average Revenue by Store", "mean", [137.5,75]),
    ("Which store had the lowest total revenue?", "min", [150,275]),
])
def test_separate_metric_and_order(question,op,expected):
    plan = {"op":op,"column":"Revenue","group":"Store"}
    item = next_step(Mock(return_value=json.dumps(plan)), {
        "data":read_csv(STORES),"goal":question,"question":question})
    assert item["result"].Value.tolist() == expected


def test_recovery_isolated_single_use_and_expires(monkeypatch):
    now = Mock(return_value=10)
    monkeypatch.setattr(recovery,"monotonic",now)
    cache = recovery.Recovery()
    record = {"report":"first", "history":["one"], "df":read_csv(STORES)}
    cache.put("first", ({"stores":record},"stores",3))
    record["history"].clear()
    cache.put("second", ({"stores":record},"stores",4))
    assert cache.take("unrelated") is None
    lib,name,calls = cache.take("first")
    assert lib[name]["history"] == ["one"] and lib[name]["report"] == "first"
    assert lib[name]["df"].equals(read_csv(STORES)) and calls == 3
    assert cache.take("first") is None
    now.return_value += recovery.TTL + 1
    assert cache.take("second") is None


def test_snapshot_does_not_include_keys(monkeypatch):
    from types import SimpleNamespace
    class State(dict):
        __getattr__ = dict.__getitem__
    state = State(ticket="test", library={"data":{"report":"result"}}, file_name="data",
                  user_key="fake-key", calls=3, pending_q="not replayed")
    cache = recovery.Recovery()
    monkeypatch.setattr(recovery,"st", SimpleNamespace(session_state=state))
    monkeypatch.setattr(recovery,"store",lambda:cache)
    recovery.checkpoint()
    assert cache.take("test") == (state.library,"data",3)
