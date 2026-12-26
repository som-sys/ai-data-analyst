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
        raise LLMError("I don't have an API key to work with yet. Tap API key at the top right to add yours or use the free demo.")
    if not own_key:
        used = st.session_state.get("calls", 0)
        if used >= MAX_FREE_CALLS:
            raise LLMError(f"You've used all {MAX_FREE_CALLS} free demo calls for this visit. "
                           "Add your own key with API key at the top right to keep going.")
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
        raise LLMError(f"The AI service ran into a problem: {str(e)[:200]}")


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
    """Build a compact, factual dataset description for the analysis model."""
    duplicate_rows = int(df.duplicated().sum())
    lines = [
        f"Rows: {len(df)}, Columns: {len(df.columns)}",
        f"Duplicate rows: {duplicate_rows}",
        "Columns (name, dtype, missing count, missing %, distinct values):",
    ]
    for c in list(df.columns)[:80]:
        missing = int(df[c].isna().sum())
        unique = int(df[c].nunique(dropna=True))
        missing_pct = (missing / len(df) * 100) if len(df) else 0
        lines.append(
            f"- {c} ({df[c].dtype}), missing={missing} ({missing_pct:.1f}%), "
            f"distinct={unique}"
        )
    if len(df.columns) > 80:
        lines.append(f"... {len(df.columns) - 80} additional columns omitted")
    lines.append("\nFirst 5 rows:\n" + df.head().to_string(max_cols=20, max_colwidth=30))
    return "\n".join(lines)


def dataset_analysis_context(df):
    """Add compact descriptive statistics to help the analyst choose sound next steps."""
    sections = [schema_text(df)]
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        sections.append("Numeric column summary (count, mean, std, min, quartiles, max):\n"
                        + numeric.describe().T.round(3).to_string()[:5000])
    categorical = df.select_dtypes(include=["object", "category", "bool"])
    if not categorical.empty:
        category_notes = []
        for column in list(categorical.columns)[:20]:
            counts = categorical[column].value_counts(dropna=False).head(5)
            category_notes.append(f"{column}: {counts.to_dict()}")
        sections.append("Most common categorical values (top 5 per column):\n"
                        + "\n".join(category_notes))
    return "\n\n".join(sections)


def format_analysis_evidence(evidence):
    """Render executed analysis steps for a grounded final report."""
    if not evidence:
        return "No analysis code completed successfully."
    blocks = []
    for index, item in enumerate(evidence, start=1):
        blocks.append(
            f"Step {index} question/intent: {item['intent']}\n"
            f"Executed code:\n{item['code'][:1800]}\n"
            f"Printed output:\n{item['stdout'][:2500]}\n"
            f"Returned result:\n{format_result_for_context(item['result'], limit=1800)}"
        )
    return "\n\n".join(blocks)


def format_result_for_context(value, limit=1800):
    """Convert a previous result into a bounded, readable conversation note."""
    if isinstance(value, pd.DataFrame):
        rendered = value.head(10).to_string(max_cols=12, max_colwidth=40)
        suffix = f"\n[{len(value)} rows × {len(value.columns)} columns; showing up to 10 rows]"
    elif isinstance(value, pd.Series):
        rendered = value.head(12).to_string()
        suffix = f"\n[{len(value)} values; showing up to 12]"
    elif value is None:
        return "No structured result was returned."
    else:
        rendered, suffix = str(value), ""
    was_truncated = len(rendered) > limit
    rendered = rendered[:limit]
    if was_truncated:
        rendered += "…"
    return rendered + suffix


def chat_context_messages(df, question, history, recent_turns=5):
    """Include recent successful analyses so follow-up questions have context."""
    notes = []
    for item in history[-recent_turns:]:
        if item.get("error"):
            continue
        notes.append(
            f"Earlier question: {item.get('q', '')}\n"
            f"Earlier result: {format_result_for_context(item.get('result'))}\n"
            f"Earlier printed output: {str(item.get('stdout', ''))[:800]}"
        )
    context = (
        "Dataset information:\n" + schema_text(df)
        + ("\n\nRecent analysis in this chat:\n" + "\n\n".join(notes) if notes else "")
        + "\n\nCurrent question: " + question
    )
    return [{"role": "user", "content": context}]



def business_analysis_guidance(df, goal):
    """Suggest a business-analysis approach without assuming the dataset's meaning."""
    numeric = list(df.select_dtypes(include="number").columns)
    categorical = list(df.select_dtypes(include=["object", "category", "bool"]).columns)
    date_like = [
        column for column in df.columns
        if any(token in str(column).lower() for token in
               ("date", "time", "month", "year", "day", "timestamp"))
    ]
    metric_like = [
        column for column in numeric
        if any(token in str(column).lower() for token in
               ("revenue", "sales", "amount", "price", "profit", "cost",
                "quantity", "units", "orders", "count", "rate", "churn"))
    ]
    candidates = [
        f"Numeric measures to inspect: {numeric[:25]}",
        f"Possible business metrics based on column names (verify meaning): {metric_like[:15]}",
        f"Categorical dimensions for comparisons: {categorical[:25]}",
        f"Possible time columns based on names (verify and parse before use): {date_like[:10]}",
    ]
    return (
        "Business-question analysis checklist:\\n"
        "- Translate the goal into a measurable outcome and identify relevant rows.\\n"
        "- For a decline or increase, compare equivalent periods where a valid time field exists; "
        "show absolute and percentage change and check period completeness.\\n"
        "- Separate volume, price/value, and mix effects only when columns support them.\\n"
        "- For product, customer, region, or channel comparisons, show group sizes and rates "
        "as well as totals when valid denominators exist.\\n"
        "- For churn or conversion, define the outcome, calculate rates with valid denominators, "
        "and inspect class balance and missing data.\\n"
        "- Quantify the largest contributors before discussing possible explanations.\\n"
        "- Do not infer causes from observational comparisons; distinguish facts, interpretations "
        "and questions the dataset cannot answer.\\n"
        "- If a metric or period is ambiguous, state the ambiguity instead of silently choosing one.\\n\\n"
        + "\\n".join(candidates) + f"\\n\\nBusiness question: {goal}"
    )



def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else None


ASK_SYSTEM = """You are a careful, practical data analyst. A pandas DataFrame `df` is already loaded;
pd, np and plt (matplotlib.pyplot) are available. Write Python code that answers the user's current
question using the supplied dataset information and recent conversation as context.
Use earlier findings when the user asks a follow-up, but recompute anything that needs verification
from the current DataFrame. Do not invent columns, values, trends or explanations. Distinguish
correlation from causation and state limitations when the data cannot support a conclusion.
Rules: reply with ONE ```python block only. NO imports. No file, network or system access.
Store the final answer in a variable named `result` (number, string, Series or DataFrame).
If a chart helps, draw it with plt (never call plt.show() or savefig)."""

AGENT_SYSTEM = """You are a careful autonomous data analyst working on DataFrame `df`
(pd, np, plt available; variables persist between steps; NO imports; no file/network access).
Base every finding on values returned by executed code. Never invent evidence or imply causation
from correlation. Check relevant assumptions, missing values and group sizes before recommending
actions. If the data cannot answer the goal, say so clearly.
Use the supplied business-question checklist to choose a measurable outcome and sensible analysis
sequence. For time comparisons, verify date parsing, period completeness and like-for-like windows.
For group comparisons, show group sizes and rates as well as totals when denominators are available.
For declines, identify the largest quantified contributors before discussing possible explanations.
Do not treat column-name guesses as confirmed business definitions.
Each turn do exactly ONE of:
1. Output ONE ```python block to run next (use print() to see values).
2. When you have enough evidence, output a report starting with the line FINAL: followed by Markdown
   with key findings, supporting numbers, caveats and practical recommendations.
Take small steps and fix errors you see."""


REPORT_SYSTEM = """You write concise, evidence-led data analysis reports for business readers.
Use only the dataset profile and executed analysis evidence supplied by the user. Do not add
statistics, causes, trends, or recommendations that are not supported by that evidence.
Separate observed facts from interpretations. Explain that correlation does not establish causation.
If evidence is incomplete or inconclusive, say so plainly. Do not claim an analysis was performed
unless its executed output is included. Return Markdown with these sections:
## Objective
## Key findings
## What the evidence supports
## Limitations and data-quality caveats
## Practical next steps
Use concrete figures and column names wherever available. If no reliable finding was established,
say that rather than filling the report with generic advice."""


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

    st.subheader("The short version")
    if st.button("Give me the short version"):
        with st.spinner("Reading through your data..."):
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
.block-container {max-width: 1100px; padding-top: 4rem; padding-bottom: 7rem;}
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
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {display: none !important;}
[data-testid="stBottomBlockContainer"] {max-width: 620px; margin: 0 auto; padding-bottom: 1.4rem;}
[data-testid="stChatInput"] {border-radius: 999px; border: none; min-height: 0;
  background: rgba(21,26,40,.82); backdrop-filter: blur(10px);
  box-shadow: 0 0 0 1px rgba(124,92,255,.4), 0 8px 28px rgba(124,92,255,.16);
  transition: box-shadow .2s ease;}
[data-testid="stChatInput"]:focus-within {
  box-shadow: 0 0 0 1.5px rgba(124,92,255,.85), 0 8px 32px rgba(124,92,255,.3);}
[data-testid="stChatInput"] textarea {font-size: .95rem;}
.card {backdrop-filter: blur(8px);}

/* ---- Floating buttons (top right) and floating windows ---- */
.st-key-floatbar {position: fixed; top: 3.6rem; right: 1.25rem; z-index: 1000;
  width: auto !important; display: flex; flex-direction: row; gap: .5rem;}
.st-key-floatbar > div {width: auto !important;}
.st-key-floatbar button {border-radius: 999px; padding: .3rem 1rem; background: rgba(18,22,34,.85);
  backdrop-filter: blur(10px); border: 1px solid rgba(124,92,255,.5);
  box-shadow: 0 6px 22px rgba(124,92,255,.28);}
div[role="dialog"] {border-radius: 20px; border: 1px solid rgba(124,92,255,.4);
  box-shadow: 0 24px 70px rgba(0,0,0,.55);}
@media (max-width: 640px) {.st-key-floatbar {top: 3.4rem; right: .5rem;}}
</style>
"""

WELCOME = """
<div class="hero"><h1><span class="grad">AI Data Analyst</span></h1>
<p>Got a spreadsheet? Drop it in and just ask it questions.</p></div>
<div class="cards">
<div class="card"><h3>Overview</h3><p>A quick look at your data: stats, gaps, charts and a plain-English summary.</p></div>
<div class="card"><h3>Ask your data</h3><p>Ask in everyday language. You get the answer, the chart and the code behind it.</p></div>
<div class="card"><h3>Deep analysis</h3><p>For bigger questions, it plans a few steps, fixes its own slip-ups and writes a report.</p></div>
</div>
<div class="hint">Attach a CSV with the bar below to get started</div>
<div class="hint" style="font-size:.85rem;opacity:.6;margin-top:.6rem;">Your file is read by an AI provider, so skip anything sensitive.</div>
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
            return None, f"I couldn't read that file as a CSV: {e}"
    return None, f"I couldn't read that file as a CSV: {last}"


def suggestions(df):
    num = list(df.select_dtypes(include="number").columns)
    third = f"Plot the distribution of {num[0]}" if num else "Show the first 10 rows"
    return ["Summarise this dataset", "Show missing values for each column", third]


def set_pending(q):
    st.session_state.pending_q = q


def chat_tab(df):
    pending = st.session_state.pop("pending_q", None)
    if not st.session_state.history and not pending:
        st.caption("Not sure where to start? Try one of these, or just type your own question below:")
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
        messages = chat_context_messages(df, q, st.session_state.history)
        code, stdout, result, pngs, err = "", "", None, [], None
        for attempt in range(MAX_RETRIES):
            with st.spinner(f"Working on it (try {attempt + 1})..."):
                reply = ask_llm(ASK_SYSTEM, messages)
            code = extract_code(reply)
            if not code:
                err = "I couldn't turn that into code. Could you try rewording the question?"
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
    st.caption("For the bigger questions. It plans a few steps, runs them, fixes any slip-ups and writes up what it finds.")
    goal = st.text_input("What should I dig into for you?",
                         placeholder="e.g. What seems to drive sales the most?")
    if not (st.button("Run deep analysis") and goal):
        return
    ns = {"df": df.copy(), "pd": pd, "np": np, "plt": plt}
    messages = [{"role": "user", "content": f"Dataset profile:\n{dataset_analysis_context(df)}\n\n"
                f"{business_analysis_guidance(df, goal)}"}]
    report = None
    evidence = []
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
        if not err:
            evidence.append({"intent": f"Step {step}", "code": code,
                             "stdout": stdout, "result": result})
        with st.expander(f"Step {step}", expanded=True):
            st.code(code, language="python")
            st.error(err) if err else show_output(stdout, result, pngs)
        fb = f"ERROR: {err}" if err else f"OUTPUT:\n{stdout[:3000]}\nresult={str(result)[:1500]}"
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": fb}]
    if report is None:
        messages.append({"role": "user", "content": "Out of steps. Write the FINAL: report now."})
        report = ask_llm(AGENT_SYSTEM, messages).replace("FINAL:", "").strip()

    evidence_text = format_analysis_evidence(evidence)
    report_input = (
        f"Analysis goal:\n{goal}\n\nDataset profile:\n{dataset_analysis_context(df)}"
        f"\n\nExecuted evidence:\n{evidence_text}"
        f"\n\nAgent's draft report (treat as a draft, not as evidence):\n{report}"
    )
    try:
        report = ask_llm(REPORT_SYSTEM, [{"role": "user", "content": report_input}])
    except LLMError as e:
        st.warning(f"Could not run the final evidence review, so showing the draft report. {e}")
    st.subheader("Your report")
    st.markdown(report)
    st.download_button("Save the report (.md)", report, file_name="analysis_report.md")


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


@st.dialog("Recent activity", width="large")
def recent_window():
    lib = st.session_state.library
    if not lib:
        st.info("Nothing here yet. Upload a CSV and ask something, and it'll show up in this window.")
        return
    active = st.session_state.file_name
    all_q = [(n, h) for n, r in lib.items() for h in r["history"]]
    total = len(all_q)
    ok = sum(1 for _, h in all_q if not h["error"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Datasets", len(lib))
    c2.metric("Questions", total)
    c3.metric("Answered OK", f"{ok / total:.0%}" if total else "n/a")
    if st.session_state.get("user_key"):
        c4.metric("AI calls", "Own key")
    else:
        c4.metric("Demo calls", f"{st.session_state.get('calls', 0)}/{MAX_FREE_CALLS}")

    st.subheader("Your datasets")
    for name, rec in reversed(list(lib.items())):  # newest first
        with st.container(border=True):
            left, right = st.columns([5, 1.6])
            tag = "  ·  open now" if name == active else ""
            left.markdown(f"**{name}**{tag}")
            left.caption(f"{len(rec['df']):,} rows × {len(rec['df'].columns)} columns  ·  "
                         f"added {rec['added']}  ·  {len(rec['history'])} questions")
            if name != active and right.button("Open it", key=f"open_{name}", use_container_width=True):
                open_dataset(name)
                st.rerun()  # refresh the page behind the window with that dataset

    if total:
        st.subheader("Questions you've asked")
        table = pd.DataFrame([{"Dataset": n, "Question": h["q"],
                               "Result": "answered" if not h["error"] else "didn't work"}
                              for n, h in all_q])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("Save this list (.csv)", table.to_csv(index=False),
                           file_name="analysis_history.csv", mime="text/csv")
        st.caption("Questions per dataset")
        st.bar_chart(pd.Series({n: len(r["history"]) for n, r in lib.items()}))
    else:
        st.info("Questions you ask in the Chat tab will be listed here.")
    st.caption(f"This only lasts for your current visit. Refresh or close the page and it's gone. "
               f"I keep your last {MAX_DATASETS} datasets and drop the oldest first.")


# ---------------- Floating windows: API key + recent activity ----------------
def provider_name():
    return "Google Gemini" if PROVIDER == "gemini" else "Anthropic Claude"


@st.dialog("About your API key", width="large")
def key_window():
    prov = provider_name()
    own = bool(st.session_state.get("user_key"))
    demo_ok = bool(secret("GEMINI_API_KEY" if PROVIDER == "gemini" else "ANTHROPIC_API_KEY"))
    if own:
        st.success("You're using your own key, so nothing counts against the free demo.")
    elif demo_ok:
        st.info(f"You're on the free demo: {st.session_state.get('calls', 0)} of {MAX_FREE_CALLS} AI calls used.")
    else:
        st.warning("This site has no free demo key set up, so you'll need your own key for the AI features.")

    st.markdown(
        f"**So what's an API key?** Think of it as a password that lets this app ask {prov} to write "
        "code and summaries for you. No key, no AI answers.\n\n"
        "**Two ways to use the app**\n"
        f"- **Free demo:** the app's owner covers it, up to {MAX_FREE_CALLS} AI calls per visit.\n"
        f"- **Your own key:** no limit from this app. Usage counts on your own {prov} account.\n\n"
        f"**What happens to your key?** It's only used to send your requests to {prov}. It stays in this "
        "session's memory, and the app never writes it to a file or database. Close the page and it's gone.")
    with st.expander("What actually gets sent to the AI?"):
        st.markdown(
            "- Your questions and analysis goals\n"
            "- Column names, data types and counts of missing values\n"
            "- The first 5 rows of your file, plus summary statistics\n"
            "- A trimmed version of what the AI's own code prints out\n\n"
            "Your **whole file is never sent**. pandas handles it on the app's server and holds it in memory "
            "only while you're here. Still, please don't upload anything sensitive.")

    st.text_input(f"Paste your {prov} key", type="password", key="key_input",
                  placeholder="Optional. Skip it to use the free demo.")
    st.caption("Tip: make a separate key just for this app, so you can delete it when you're done.")
    left, right = st.columns(2)
    if left.button("Save my key", key="save_key_btn", use_container_width=True):
        key = (st.session_state.get("key_input") or "").strip()
        if key:
            st.session_state["user_key"] = key
            st.rerun()
        st.error("Paste a key first, or just close this window to use the free demo.")
    if right.button("Remove my key" if own else "Skip for now", key="key_secondary",
                    use_container_width=True):
        if own:
            st.session_state.pop("user_key", None)
        st.rerun()


def floating_buttons():
    """Two small pill buttons pinned to the top right. Each opens a floating window."""
    with st.container(key="floatbar"):
        if st.button("API key", key="fab_key"):
            key_window()
        if st.button("Recent", key="fab_recent"):
            recent_window()
        if st.session_state.get("df") is not None:
            st.button("New chat", key="fab_clear", on_click=clear_chat)


# ---------------- Main ----------------
def clear_chat():
    st.session_state.history.clear()


def main():
    st.set_page_config(page_title="AI Data Analyst", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.warning("Generated Python code runs inside the app process. The code checks and timeout are not a security sandbox. Do not expose this app to untrusted users or upload sensitive data.")
    for k, v in (("history", []), ("df", None), ("file_name", None), ("summary", None), ("library", {})):
        st.session_state.setdefault(k, v)

    floating_buttons()
    if not st.session_state.get("seen_key_window"):  # greet first-timers once
        st.session_state.seen_key_window = True
        key_window()

    # Bottom bar: question box + CSV attach (needs Streamlit >= 1.43)
    try:
        prompt = st.chat_input("Ask anything about your data, or attach a CSV",
                               accept_file=True, file_type=["csv"])
        files, text = (prompt["files"], (prompt["text"] or "").strip()) if prompt else ([], "")
    except TypeError:  # older Streamlit: fall back to a plain upload box
        up = st.file_uploader("Upload a CSV", type="csv")
        files = [up] if up and up.name != st.session_state.file_name else []
        t = st.chat_input("Ask anything about your data")
        text = (t or "").strip()

    if files:
        df, err = load_csv(files[0])
        if err:
            st.error(err)
        else:
            if len(df) > MAX_ROWS:
                df = df.sample(MAX_ROWS, random_state=0)
                st.warning(f"That's a big file, so I'm working with a random sample of {MAX_ROWS:,} rows.")
            register_dataset(files[0].name, df)
    if text:
        if st.session_state.df is None:
            st.warning("I need a CSV to work with first. Use the attach button in the bar below to add one.")
        else:
            st.session_state.pending_q = text

    df = st.session_state.df
    if df is None:
        st.markdown(WELCOME, unsafe_allow_html=True)
        return

    st.markdown(
        f'<div class="badges"><span class="badge">{html.escape(str(st.session_state.file_name))}</span>'
        f'<span class="badge">{len(df):,} rows</span>'
        f'<span class="badge">{len(df.columns)} columns</span></div>', unsafe_allow_html=True)

    tabs = st.tabs(["Chat", "Overview", "Deep analysis"])
    for tab, fn in zip(tabs, (chat_tab, eda_tab, agent_tab)):
        with tab:
            try:
                fn(df)
            except LLMError as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
