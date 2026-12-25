"""AI Data Analyst: upload a CSV, get an EDA overview, ask questions, run deep analysis."""
import ast
import builtins
import contextlib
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


# ---------------- Main ----------------
def clear_chat():
    st.session_state.history = []


def main():
    st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    for k, v in (("history", []), ("df", None), ("file_name", None), ("summary", None)):
        st.session_state.setdefault(k, v)

    with st.sidebar:
        st.markdown('<h2 class="grad">📊 AI Data Analyst</h2>', unsafe_allow_html=True)
        st.text_input("🔑 Your own API key (optional)", type="password", key="user_key",
                      help="Leave empty to use the free demo quota. Your key is never stored.")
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
            st.session_state.df = df
            st.session_state.file_name = files[0].name
            st.session_state.history = []
            st.session_state.summary = None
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

    tabs = st.tabs(["💬 Chat", "📋 Overview", "🔬 Deep analysis"])
    for tab, fn in zip(tabs, (chat_tab, eda_tab, agent_tab)):
        with tab:
            try:
                fn(df)
            except LLMError as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
