"""Provider requests stay server-side. Never pass credentials to the model."""
from collections import deque
from threading import Lock
from time import monotonic
import re

import requests
import streamlit as st

MAX_FREE_CALLS = 15


class LLMError(Exception):
    pass


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


PROVIDER = "claude" if secret("PROVIDER") == "claude" else "gemini"
KEY = "GEMINI_API_KEY" if PROVIDER == "gemini" else "ANTHROPIC_API_KEY"
MODEL = secret("MODEL") or ("gemini-3.5-flash-lite" if PROVIDER == "gemini" else "claude-sonnet-5-5")
NAME = "Google Gemini" if PROVIDER == "gemini" else "Anthropic Claude"


@st.cache_resource
def budget():
    return Lock(), deque()


def reserve():
    lock, times = budget()
    with lock:
        now = monotonic()
        while times and now - times[0] >= 3600:
            times.popleft()
        if len(times) >= 120 or sum(t > now-60 for t in times) >= 12:
            raise LLMError("The shared demo is busy. Try again later or use your own key.")
        if st.session_state.get("calls", 0) >= MAX_FREE_CALLS:
            raise LLMError("Demo calls used up for this visit. You can add your own key.")
        times.append(now)
        st.session_state.calls = st.session_state.get("calls", 0) + 1


def ask(system, question, structured=False):
    own = st.session_state.get("user_key")
    key = own or secret(KEY)
    if not key:
        raise LLMError(f"Open API key to connect {NAME}. No shared key is configured.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", MODEL):
        raise LLMError("Check the configured model name.")
    if not own:
        reserve()
    if PROVIDER == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
        headers = {"x-goog-api-key": key}
        body = {"system_instruction":{"parts":[{"text": system}]},
                "contents":[{"role":"user","parts":[{"text":question[:30000]}]}],
                "generationConfig":{"maxOutputTokens":4096,
                                    "responseMimeType":"application/json" if structured else "text/plain"}}
    else:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key":key, "anthropic-version":"2023-06-01"}
        body = {"model":MODEL,"system":system,"max_tokens":2500,
                "messages":[{"role":"user","content":question[:30000]}]}
    try:
        response = requests.post(url, headers=headers, json=body, timeout=(5, 45), allow_redirects=False)
        if response.status_code == 429:
            raise LLMError("AI quota reached. Check the provider quota or try again later.")
        if response.status_code != 200:
            raise LLMError(f"{NAME} returned HTTP {response.status_code}. Check the key and model settings.")
        payload = response.json()
        parts = payload["candidates"][0]["content"]["parts"] if PROVIDER == "gemini" else payload["content"]
        text = "".join(part.get("text","") for part in parts if not part.get("thought")).strip()
        if not text or len(text) > 20000:
            raise LLMError("No usable response. Please rephrase your question.")
        return text
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise LLMError("The AI service could not complete the request. Please retry.") from None
