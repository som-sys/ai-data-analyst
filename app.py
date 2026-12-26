"""AI Data Analyst: upload a CSV, get an EDA overview, ask questions, run deep analysis."""
import ast
import builtins
import contextlib
from datetime import datetime
import html
import io
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------- Config ----------------
MAX_FREE_CALLS = 15      # AI calls per visitor session when using YOUR key
MAX_RETRIES = 3          # retries when generated code fails
MAX_AGENT_STEPS = 6
CODE_TIMEOUT = 10        # seconds per code run
MAX_ROWS = 100_000
MAX_DATASETS = 5        # datasets kept in the dashboard per session


class LLMError(Exception):
    pass


def secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


PROVIDER = secret("PROVIDER", "gemini")  # "gemini" or "claude"
MODEL = secret("MODEL", "gemini-3.5-flash-lite" if PROVIDER == "gemini" else "claude-sonnet-5-5")


# ---------------- LLM layer (the only provider-specific part) ----------------
def ask_llm(system, messages, max_tokens=1500):
    own_key = st.session_state.get("user_key", "").strip()
    key = own_key or secret("GEMINI_API_KEY" if PROVIDER == "gemini" else "ANTHROPIC_API_KEY")
    if not key:
        raise LLMError("No API key configured. Paste your own key in the sidebar.")
    if not own_key:
        used = st.session_state.get("calls", 0)
        if used >= MAX_FREE_CALLS:
            raise LLMError(f"Free limit of {MAX_FREE_CALLS} AI calls reached for this session. "
                           "Paste your own API key in the sidebar to continue.")
        st.session_state.calls = used + 1
    try:
        if PROVIDER == "gemini":
            from google import genai
            client = genai.Client(api_key=key)
            text = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages)
            resp = client.models.generate_content(
                model=MODEL, contents=text,
                config={"system_instruction": system, "max_output_tokens": 4096})
            return resp.text or ""
        from anthropic import Anthropic
        resp = Anthropic(api_key=key).messages.create(
            model=MODEL, max_tokens=max_tokens, system=system, messages=messages)
        return resp.content[0].text
    except Exception as e:
        raise LLMError(f"The AI service returned an error: {str(e)[:200]}")


# ---------------- Safe-ish code execution ----------------
SAFE_NAMES = ["abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
              "format", "int", "isinstance", "len", "list", "map", "max", "min", "pow", "print",
              "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
              "tuple", "zip", "True", "False", "None", "Exception", "ValueError", "KeyError",
              "TypeError", "ZeroDivisionError"]
SAFE_BUILTINS = {k: getattr(builtins, k) for k in SAFE_NAMES}
BAD_NAMES = {"open", "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals",
             "locals", "vars", "input", "breakpoint", "os", "sys", "subprocess", "st"}
BAD_ATTRS = {"to_csv", "to_pickle", "to_excel", "to_json", "to_parquet", "to_sql", "to_hdf",
             "to_feather", "to_clipboard", "savefig", "eval", "system", "popen"}


def validate(code):
    """Reject code with imports, dunder access, file/network helpers."""
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports are not allowed (pd, np, plt are already available).")
        if isinstance(n, ast.Attribute) and (n.attr.startswith("_") or n.attr in BAD_ATTRS
                                             or n.attr.startswith("read_")):
            raise ValueError(f"Blocked for safety: .{n.attr}")
        if isinstance(n, ast.Name) and (n.id in BAD_NAMES or n.id.startswith("__")):
            raise ValueError(f"Blocked for safety: {n.id}")


def run_code(code, ns):
    """Returns (stdout, result, list_of_png_bytes, error)."""
    try:
        validate(code)
        compiled = compile(code, "<analysis>", "exec")
    except Exception as e:
        return "", None, [], f"{type(e).__name__}: {e}"

    ns["__builtins__"] = SAFE_BUILTINS
    deadline = time.time() + CODE_TIMEOUT

    def tracer(frame, event, arg):
        if time.time() > deadline:
            raise TimeoutError(f"Code took longer than {CODE_TIMEOUT}s")
        return tracer

    buf = io.StringIO()
    try:
        sys.settrace(tracer)
        with contextlib.redirect_stdout(buf):
            exec(compiled, ns)
    except BaseException as e:
        plt.close("all")
        return buf.getvalue(), None, [], f"{type(e).__name__}: {e}"
    finally:
        sys.settrace(None)

    pngs = []
    for n in plt.get_fignums():
        b = io.BytesIO()
        plt.figure(n).savefig(b, format="png", bbox_inches="tight")
        pngs.append(b.getvalue())
    plt.close("all")
    return buf.getvalue(), ns.get("result"), pngs, None


def show_output(stdout, result, pngs):
    if stdout.strip():
        st.text(stdout[:5000])
    if isinstance(result, (pd.DataFrame, pd.Series)):
        st.dataframe(result)
    elif result is not None:
        st.write(result)
    for p in pngs:
        st.image(p)


# ---------------- Prompts ----------------
def schema_text(df):
    lines = [f"Rows: {len(df)}, Columns: {len(df.columns)}", "Columns:"]
    for c in list(df.columns)[:80]:
        lines.append(f"- {c} ({df[c].dtype}), missing={int(df[c].isna().sum())}")
    lines.append("\nFirst 5 rows:\n" + df.head().to_string(max_cols=20, max_colwidth=30))
    return "\n".join(lines)


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else None


ASK_SYSTEM = """You are a data analyst. A pandas DataFrame `df` is already loaded; pd, np and plt
(matplotlib.pyplot) are available. Write Python code that answers the user's question.
Rules: reply with ONE ```python block only. NO imports. No file, network or system access.
Store the final answer in a variable named `result` (number, string, Series or DataFrame).
If a chart helps, draw it with plt (never call plt.show() or savefig)."""

AGENT_SYSTEM = """You are an autonomous data analyst agent working on DataFrame `df`
(pd, np, plt available; variables persist between steps; NO imports; no file/network access).
Each turn do exactly ONE of:
1. Output ONE ```python block to run next (use print() to see values). You will get the output or error.
2. When you have enough evidence, output a report starting with the line FINAL: followed by Markdown
   with key findings, supporting numbers and recommendations.
Take small steps and fix errors you see."""


# ---------------- Tabs ----------------
def eda_tab(df):
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.subheader("Preview")
    st.dataframe(df.head(20))
    st.subheader("Column summary")
    st.dataframe(pd.DataFrame({
        "dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
        "missing %": (df.isna().mean() * 100).round(1), "unique": df.nunique()}))

    num = df.select_dtypes(include="number")
    if not num.empty:
        st.subheader("Numeric statistics")
        st.dataframe(num.describe().T)
        col = st.selectbox("Distribution of", num.columns)
        fig, ax = plt.subplots()
        ax.hist(num[col].dropna(), bins=30)
        ax.set_xlabel(col)
        st.pyplot(fig)
        plt.close(fig)
        if 1 < num.shape[1] <= 30:
            st.subheader("Correlations")
            fig, ax = plt.subplots()
            im = ax.imshow(num.corr(), cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(num.shape[1]))
            ax.set_xticklabels(num.columns, rotation=90)
            ax.set_yticks(range(num.shape[1]))
            ax.set_yticklabels(num.columns)
            fig.colorbar(im)
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("AI summary")
    if st.button("Generate AI summary"):
        with st.spinner("Analysing..."):
            prompt = ("Summarise this dataset for a non-technical reader: what it is about, data "
                      "quality issues, notable columns, and 3 interesting questions to explore.\n\n"
                      + schema_text(df) + "\n\nStats:\n" + num.describe().to_string()[:4000])
            st.session_state.summary = ask_llm("You are a helpful data analyst.",
                                               [{"role": "user", "content": prompt}])
    if st.session_state.get("summary"):
        st.markdown(st.session_state.summary)


# ---------------- UI helpers ----------------
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 7rem;}
.grad {background: linear-gradient(90deg,#7c5cff,#38bdf8); -webkit-background-clip: text;
       -webkit-text-fill-color: transparent; font-weight: 800;}
.hero {text-align: center; padding: 2.5rem 0 1rem;}
.hero h1 {font-size: 3rem; margin: 0;}
.hero p {font-size: 1.15rem; opacity: .75; margin-top: .5rem;}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin: 1.5rem 0;}
.card {background: rgba(124,92,255,.08); border: 1px solid rgba(124,92,255,.25); border-radius: 18px;
       padding: 1.25rem; box-shadow: 0 6px 24px rgba(0,0,0,.18);}
.card h3 {margin: .2rem 0 .4rem; font-size: 1.1rem;}
.card p {margin: 0; opacity: .75; font-size: .95rem;}
.hint {text-align: center; opacity: .85; margin-top: 1.5rem; font-size: 1.05rem;}
.badges {display: flex; flex-wrap: wrap; gap: .5rem; margin: .5rem 0 1rem;}
.badge {background: linear-gradient(90deg, rgba(124,92,255,.25), rgba(56,189,248,.25));
        border: 1px solid rgba(124,92,255,.35); border-radius: 999px; padding: .25rem .8rem; font-size: .85rem;}
[data-testid="stMetric"] {background: rgba(124,92,255,.08); border: 1px solid rgba(124,92,255,.2);
        border-radius: 16px; padding: 1rem; box-shadow: 0 4px 16px rgba(0,0,0,.15);}
.stButton > button {border-radius: 12px; border: 1px solid rgba(124,92,255,.4);}
.stTabs [data-baseweb="tab"] {font-size: 1rem; padding: .6rem 1rem;}
[data-testid="stChatMessage"] {border-radius: 16px;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(124,92,255,.2);}
@media (max-width: 640px) {.hero h1 {font-size: 2.1rem;}}

/* ---- Background ---- */
.stApp {
  background:
    radial-gradient(900px 520px at 8% -10%, rgba(124,92,255,.30), transparent 60%),
    radial-gradient(800px 520px at 96% 4%, rgba(56,189,248,.22), transparent 60%),
    radial-gradient(700px 600px at 50% 112%, rgba(236,72,153,.14), transparent 60%),
    #0b0e17;
  background-attachment: fixed;
}
.stApp::before {  /* faint grid that fades out toward the edges */
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 46px 46px;
  -webkit-mask-image: radial-gradient(ellipse at center, black 25%, transparent 75%);
  mask-image: radial-gradient(ellipse at center, black 25%, transparent 75%);
}
[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {background: rgba(18,22,34,.72); backdrop-filter: blur(12px);}
[data-testid="stBottom"] > div {background: linear-gradient(to top, rgba(11,14,23,.95), rgba(11,14,23,0));}
[data-testid="stChatInput"] {border-radius: 16px;
  box-shadow: 0 0 0 1px rgba(124,92,255,.45), 0 10px 34px rgba(124,92,255,.18);}
.card {backdrop-filter: blur(8px);}
</style>
"""

WELCOME = """
<div class="hero"><h1 class="grad">📊 AI Data Analyst</h1>
<p>Drop in a CSV and talk to your data in plain English.</p></div>
<div class="cards">
<div class="card"><h3>📋 Overview</h3><p>Instant stats, missing values, charts and an AI-written summary.</p></div>
<div class="card"><h3>💬 Ask your data</h3><p>Ask questions in plain English. See the answer, the chart and the code.</p></div>
<div class="card"><h3>🔬 Deep analysis</h3><p>An agent plans several steps, fixes its own errors and writes a report.</p></div>
</div>
<div class="hint">📎 Attach a CSV in the bar below to begin</div>
"""


def load_csv(file):
    """Try several encodings. Returns (df, error_message)."""
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            file.seek(0)
            return pd.read_csv(file, encoding=enc), None
        except UnicodeDecodeError as e:
            last = e
        except Exception as e:
            return None, f"Could not read this file as CSV: {e}"
    return None, f"Could not read this file as CSV: {last}"


def suggestions(df):
    num = list(df.select_dtypes(include="number").columns)
    third = f"Plot the distribution of {num[0]}" if num else "Show the first 10 rows"
    return ["Summarise this dataset", "Show missing values for each column", third]


def set_pending(q):
    st.session_state.pending_q = q


def chat_tab(df):
    pending = st.session_state.pop("pending_q", None)
    if not st.session_state.history and not pending:
        st.caption("Try one of these, or type your own question in the bar below:")
        for col, s in zip(st.columns(3), suggestions(df)):
            col.button(s, key=f"ex_{s}", on_click=set_pending, args=(s,), use_container_width=True)

    for h in st.session_state.history:
        with st.chat_message("user"):
            st.write(h["q"])
        with st.chat_message("assistant"):
            st.code(h["code"], language="python")
            if h["error"]:
                st.error(h["error"])
            else:
                show_output(h["stdout"], h["result"], h["pngs"])

    q = pending
    if not q:
        return
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        messages = [{"role": "user", "content": f"Data:\n{schema_text(df)}\n\nQuestion: {q}"}]
        code, stdout, result, pngs, err = "", "", None, [], None
        for attempt in range(MAX_RETRIES):
            with st.spinner(f"Thinking (attempt {attempt + 1})..."):
                reply = ask_llm(ASK_SYSTEM, messages)
            code = extract_code(reply)
            if not code:
                err = "The model did not return code. Try rephrasing."
                break
            ns = {"df": df.copy(), "pd": pd, "np": np, "plt": plt}
            stdout, result, pngs, err = run_code(code, ns)
            if not err:
                break
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That code failed: {err}\nFix it."}]
        st.code(code or "", language="python")
        if err:
            st.error(err)
        else:
            show_output(stdout, result, pngs)
        st.session_state.history.append({"q": q, "code": code or "", "stdout": stdout,
                                         "result": result, "pngs": pngs, "error": err})


def agent_tab(df):
    st.caption("For bigger questions: the AI plans, runs several steps, fixes errors, writes a report.")
    goal = st.text_input("What should the agent investigate?",
                         placeholder="e.g. What factors most influence the target column?")
    if not (st.button("Run deep analysis") and goal):
        return
    ns = {"df": df.copy(), "pd": pd, "np": np, "plt": plt}
    messages = [{"role": "user", "content": f"Data:\n{schema_text(df)}\n\nGoal: {goal}"}]
    report = None
    for step in range(1, MAX_AGENT_STEPS + 1):
        with st.spinner(f"Step {step}..."):
            reply = ask_llm(AGENT_SYSTEM, messages)
        if reply.strip().startswith("FINAL:"):
            report = reply.strip()[6:].strip()
            break
        code = extract_code(reply)
        if not code:
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": "Reply with a python block or FINAL: report."}]
            continue
        stdout, result, pngs, err = run_code(code, ns)
        with st.expander(f"Step {step}", expanded=True):
            st.code(code, language="python")
            st.error(err) if err else show_output(stdout, result, pngs)
        fb = f"ERROR: {err}" if err else f"OUTPUT:\n{stdout[:3000]}\nresult={str(result)[:1500]}"
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": fb}]
    if report is None:
        messages.append({"role": "user", "content": "Out of steps. Write the FINAL: report now."})
        report = ask_llm(AGENT_SYSTEM, messages).replace("FINAL:", "").strip()
    st.subheader("Report")
    st.markdown(report)
    st.download_button("Download report (.md)", report, file_name="analysis_report.md")


# ---------------- Dataset library + dashboard ----------------
def save_active():
    """Store the active dataset's AI summary back into the library."""
    lib, name = st.session_state.library, st.session_state.file_name
    if name in lib:
        lib[name]["summary"] = st.session_state.summary


def activate(name):
    rec = st.session_state.library[name]
    st.session_state.df = rec["df"]
    st.session_state.file_name = name
    st.session_state.history = rec["history"]  # same list object, so new questions are tracked
    st.session_state.summary = rec["summary"]


def open_dataset(name):
    save_active()
    activate(name)


def register_dataset(name, df):
    save_active()
    lib = st.session_state.library
    if name in lib:  # same file name uploaded again: refresh data, keep history
        lib[name]["df"] = df
    else:
        lib[name] = {"df": df, "added": datetime.now().strftime("%d %b, %H:%M"),
                     "history": [], "summary": None}
    while len(lib) > MAX_DATASETS:  # drop the oldest dataset that is not the new one
        del lib[next(k for k in lib if k != name)]
    activate(name)


def dashboard_tab(df):
    lib = st.session_state.library
    active = st.session_state.file_name
    all_q = [(n, h) for n, r in lib.items() for h in r["history"]]
    total = len(all_q)
    ok = sum(1 for _, h in all_q if not h["error"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Datasets", len(lib))
    c2.metric("Questions asked", total)
    c3.metric("Answered OK", f"{ok / total:.0%}" if total else "n/a")
    if st.session_state.get("user_key"):
        c4.metric("AI calls", "Own key")
    else:
        c4.metric("Demo AI calls", f"{st.session_state.get('calls', 0)}/{MAX_FREE_CALLS}")

    st.subheader("Your datasets")
    for name, rec in reversed(list(lib.items())):  # newest first
        with st.container(border=True):
            left, right = st.columns([5, 1.3])
            tag = "  ·  🟣 active" if name == active else ""
            left.markdown(f"**{name}**{tag}")
            left.caption(f"{len(rec['df']):,} rows × {len(rec['df'].columns)} columns  ·  "
                         f"added {rec['added']}  ·  {len(rec['history'])} questions")
            if name != active:
                right.button("Open", key=f"open_{name}", on_click=open_dataset, args=(name,),
                             use_container_width=True)

    if total:
        st.subheader("Question history")
        table = pd.DataFrame([{"Dataset": n, "Question": h["q"],
                               "Status": "✅ answered" if not h["error"] else "⚠️ failed"}
                              for n, h in all_q])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download history (.csv)", table.to_csv(index=False),
                           file_name="analysis_history.csv", mime="text/csv")
        st.caption("Questions per dataset")
        st.bar_chart(pd.Series({n: len(r["history"]) for n, r in lib.items()}))
    else:
        st.info("Questions you ask in the Chat tab will be listed here.")
    st.caption(f"Session only: closing or refreshing the page clears this dashboard. "
               f"Up to {MAX_DATASETS} datasets are kept; the oldest is dropped first.")


# ---------------- API key explainer (first screen) ----------------
def provider_name():
    return "Google Gemini" if PROVIDER == "gemini" else "Anthropic Claude"


def continue_demo():
    st.session_state.intro_done = True


def continue_own():
    key = (st.session_state.get("intro_key") or "").strip()
    if key:
        st.session_state["user_key"] = key
        st.session_state.intro_err = False
        st.session_state.intro_done = True
    else:
        st.session_state.intro_err = True


def intro_page():
    prov = provider_name()
    demo_ok = bool(secret("GEMINI_API_KEY" if PROVIDER == "gemini" else "ANTHROPIC_API_KEY"))
    st.markdown('<div class="hero"><h1 class="grad">🔑 Before you start</h1>'
                '<p>How the API key works in this app, in plain English.</p></div>',
                unsafe_allow_html=True)
    _, skip_col = st.columns([5, 1.6])
    skip_col.button("Skip this page →", on_click=continue_demo, key="skip_top",
                    help="Go straight to the app. You can add your own key later from the sidebar.",
                    use_container_width=True)
    st.markdown(f"""<div class="cards">
<div class="card"><h3>🤔 What is an API key?</h3><p>A password-like code that lets this app ask an AI model
({prov}) to write analysis code and summaries for you. Without a key, the AI part cannot run.</p></div>
<div class="card"><h3>🎟️ Two ways to use the app</h3><p><b>Free demo:</b> uses the app owner's key, limited to
{MAX_FREE_CALLS} AI calls per visit.<br><b>Your own key:</b> no app limit; usage is counted on your own {prov} account.</p></div>
<div class="card"><h3>🔒 What happens to your key</h3><p>It is only used to send your requests to {prov}. It is kept in this
session's memory and this app does not save it to a file or database. Closing the page ends the session.</p></div>
</div>""", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**📤 What gets sent to the AI**")
        st.markdown(
            "- Your questions and analysis goals\n"
            "- Column names, data types and missing-value counts\n"
            "- The first 5 rows of your file and summary statistics\n"
            "- The (trimmed) results of the code the AI runs\n\n"
            "Your **full file is never sent** to the AI. It is processed by pandas on the app's server "
            "and held in memory only during your session. Even so, **don't upload sensitive data.**")

    st.subheader("Choose how to continue")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("#### 🎟️ Free demo")
        if demo_ok:
            st.caption(f"{MAX_FREE_CALLS} AI calls, no key needed.")
            st.button("Start with the demo", on_click=continue_demo, key="go_demo",
                      use_container_width=True)
        else:
            st.warning("The demo key is not configured on this deployment. Use your own key.")
    with right.container(border=True):
        st.markdown("#### 🔑 Use my own key")
        st.text_input(f"{prov} API key", type="password", key="intro_key",
                      placeholder="Paste your key here", label_visibility="collapsed")
        st.caption("Tip: create a separate key for this app that you can delete afterwards.")
        st.button("Continue with my key", on_click=continue_own, key="go_own",
                  use_container_width=True)
        if st.session_state.get("intro_err"):
            st.error("Please paste a key first, or choose the free demo.")

    st.markdown('<div class="hint">Not sure yet? You can skip this page and add your own key '
                'any time from the sidebar.</div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([2, 2, 2])
    mid.button("Skip for now →", on_click=continue_demo, key="skip_bottom", use_container_width=True)


def key_faq():
    st.markdown(
        f"- Used only to send your requests to {provider_name()}.\n"
        "- Kept in this session's memory. This app does not save it to a file or database.\n"
        f"- Free demo = {MAX_FREE_CALLS} AI calls on the app owner's key.\n"
        "- Tip: use a key you can delete later.\n"
        "- Your full file is never sent to the AI, only column info, 5 sample rows, "
        "summary stats and your questions.")


# ---------------- Main ----------------
def clear_chat():
    st.session_state.history.clear()


def main():
    st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    for k, v in (("history", []), ("df", None), ("file_name", None), ("summary", None), ("library", {})):
        st.session_state.setdefault(k, v)

    if not st.session_state.get("intro_done"):
        intro_page()  # explainer shown before the app
        return

    with st.sidebar:
        st.markdown('<h2 class="grad">📊 AI Data Analyst</h2>', unsafe_allow_html=True)
        st.text_input("🔑 Your own API key (optional)", type="password", key="user_key",
                      help="Leave empty to use the free demo quota. Kept only in this session's memory.")
        with st.expander("🔑 How is my API key used?"):
            key_faq()
        if not st.session_state.get("user_key"):
            used = st.session_state.get("calls", 0)
            st.progress(min(used / MAX_FREE_CALLS, 1.0))
            st.caption(f"Demo AI calls used: {used}/{MAX_FREE_CALLS}")
        if st.session_state.df is not None:
            st.button("🧹 Clear chat", on_click=clear_chat, use_container_width=True)
        st.caption("🔒 Don't upload sensitive data: contents are sent to an AI provider.")

    # Bottom bar: question box + CSV attach (needs Streamlit >= 1.43)
    try:
        prompt = st.chat_input("Ask a question about your data, or attach a CSV 📎...",
                               accept_file=True, file_type=["csv"])
        files, text = (prompt["files"], (prompt["text"] or "").strip()) if prompt else ([], "")
    except TypeError:  # older Streamlit: fall back to sidebar upload
        up = st.sidebar.file_uploader("Upload a CSV", type="csv")
        files = [up] if up and up.name != st.session_state.file_name else []
        t = st.chat_input("Ask a question about your data...")
        text = (t or "").strip()

    if files:
        df, err = load_csv(files[0])
        if err:
            st.error(err)
        else:
            if len(df) > MAX_ROWS:
                df = df.sample(MAX_ROWS, random_state=0)
                st.warning(f"Large file: using a random sample of {MAX_ROWS:,} rows.")
            register_dataset(files[0].name, df)
    if text:
        if st.session_state.df is None:
            st.warning("Attach a CSV first using the 📎 in the bar below.")
        else:
            st.session_state.pending_q = text

    df = st.session_state.df
    if df is None:
        st.markdown(WELCOME, unsafe_allow_html=True)
        return

    st.markdown(
        f'<div class="badges"><span class="badge">📄 {html.escape(str(st.session_state.file_name))}</span>'
        f'<span class="badge">🧮 {len(df):,} rows</span>'
        f'<span class="badge">🏷️ {len(df.columns)} columns</span></div>', unsafe_allow_html=True)

    tabs = st.tabs(["💬 Chat", "📋 Overview", "🔬 Deep analysis", "📈 Dashboard"])
    for tab, fn in zip(tabs, (chat_tab, eda_tab, agent_tab, dashboard_tab)):
        with tab:
            try:
                fn(df)
            except LLMError as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
