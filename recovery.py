"""Short-lived, same-tab recovery. Never snapshot provider credentials or widgets."""
from collections import OrderedDict
from copy import deepcopy
from secrets import token_urlsafe
from threading import Lock, Timer
from time import monotonic

import pandas as pd
import streamlit as st

TTL = 900
MAX_BYTES = 96 * 1024 * 1024

# A refresh makes a new Streamlit session. Exchange the prior, single-use
# recovery handle for a fresh one. The browser never stores the actual CSV.
bridge = st.components.v2.component("analyst_recovery", js="""
export default function(component) {
  const {data, setStateValue, parentElement} = component;
  if (parentElement.dataset.ticket === data) return;
  parentElement.dataset.ticket = data;
  const name = "analyst.recovery.v1";
  let previous = "";
  try {
    previous = sessionStorage.getItem(name) || "";
    sessionStorage.setItem(name, data);
  } catch (_) { return; }
  if (previous && previous !== data) setStateValue("previous", previous);
}
""")


def size(value):
    if isinstance(value, pd.DataFrame):
        return int(value.memory_usage(index=True, deep=True).sum()) + 4096
    if isinstance(value, dict):
        return 128 + sum(size(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return 64 + sum(size(x) for x in value)
    return len(str(value)) * 4 + 64


class Recovery:
    def __init__(self):
        self.rows = OrderedDict()
        self.lock = Lock()
        self.timer = None

    def expire(self):
        with self.lock:
            self.timer = None
            self.prune()
            self.schedule()

    def schedule(self):
        if self.timer is None and self.rows:
            delay = max(1, next(iter(self.rows.values()))[0] + TTL - monotonic())
            self.timer = Timer(delay, self.expire)
            self.timer.daemon = True
            self.timer.start()

    def prune(self):
        cutoff = monotonic() - TTL
        while self.rows and next(iter(self.rows.values()))[0] <= cutoff:
            self.rows.popitem(last=False)

    def put(self, ticket, value):
        weight = size(value)
        with self.lock:
            self.prune()
            self.rows.pop(ticket, None)
            if weight > MAX_BYTES:
                return
            while self.rows and (len(self.rows) >= 64 or
                                 sum(row[1] for row in self.rows.values()) + weight > MAX_BYTES):
                self.rows.popitem(last=False)
            self.rows[ticket] = (monotonic(), weight, deepcopy(value))
            self.schedule()

    def take(self, ticket):
        with self.lock:
            self.prune()
            row = self.rows.pop(ticket, None)
            return row[2] if row else None


@st.cache_resource
def store():
    return Recovery()


def resume():
    state = st.session_state
    state.setdefault("ticket", token_urlsafe(32))
    result = bridge(key="recovery_bridge", data=state.ticket, height=1,
                    on_previous_change=lambda: None)
    previous = getattr(result, "previous", None)
    if not isinstance(previous, str) or len(previous) != 43 or state.get("checked_ticket"):
        return None
    state.checked_ticket = True
    if state.library or previous == state.ticket:
        return None
    snapshot = store().take(previous)
    if snapshot:
        state.library, name, state.calls = snapshot
        return name
    return None


def checkpoint():
    state = st.session_state
    if state.library and state.get("ticket"):
        store().put(state.ticket, (state.library, state.file_name, state.get("calls", 0)))
