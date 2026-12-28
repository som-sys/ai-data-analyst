import csv
from datetime import datetime
import re

import numpy as np
import pandas as pd
import streamlit as st

from analysis import answer, read_csv
from engine import next_step, ranked_answer, GUARD
from recovery import resume, checkpoint
from provider import ask, secret, KEY, NAME, LLMError, MAX_FREE_CALLS

MAX_AGENT_STEPS = 6
MAX_DATASETS = 5
SAMPLE = b"""Region,Product,Sales,Units
South,Tea,18200,140
West,Tea,15600,120
East,Tea,13000,100
North,Tea,11700,90
South,Coffee,24000,120
West,Coffee,19800,99
East,Coffee,21600,108
North,Coffee,18600,93
"""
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
    if df.attrs.get("source_rows",0) > len(df):
        lines.insert(0, "Random sample. All calculations are sample-only. Do not extrapolate.")
    return "\n".join(lines)


def dataset_analysis_context(df):
    """Add compact descriptive statistics to help the analyst choose sound next steps."""
    sections = [schema_text(df)]
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        sections.append("Numeric column summary (count, mean, std, min, quartiles, max):\n"
                        + numeric.describe().T.round(3).to_string()[:5000])
    categorical = df.select_dtypes(exclude="number")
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
    categorical = list(df.select_dtypes(exclude="number").columns)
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
        "Business-question analysis checklist:\n"
        "- Translate the goal into a measurable outcome and identify relevant rows.\n"
        "- For a decline or increase, compare equivalent periods where a valid time field exists; "
        "show absolute and percentage change and check period completeness.\n"
        "- Separate volume, price/value, and mix effects only when columns support them.\n"
        "- For product, customer, region, or channel comparisons, show group sizes and rates "
        "as well as totals when valid denominators exist.\n"
        "- For churn or conversion, define the outcome, calculate rates with valid denominators, "
        "and inspect class balance and missing data.\n"
        "- Quantify the largest contributors before discussing possible explanations.\n"
        "- Do not infer causes from observational comparisons; distinguish facts, interpretations "
        "and questions the dataset cannot answer.\n"
        "- If a metric or period is ambiguous, state the ambiguity instead of silently choosing one.\n\n"
        + "\n".join(candidates) + f"\n\nBusiness question: {goal}"
    )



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
<div class="card"><h3>Ask your data</h3><p>Ask in everyday language. You get the answer, a chart where useful and the calculation behind it.</p></div>
<div class="card"><h3>Deep analysis</h3><p>For bigger questions, it plans a few steps, fixes its own slip-ups and writes a report.</p></div>
</div>
<div class="hint">Attach a CSV with the bar below to get started</div>
<div class="hint" style="font-size:.85rem;opacity:.6;margin-top:.6rem;">AI requests share sample rows, column statistics, questions and results with the provider. Use non-sensitive data only.</div>
"""


def suggestions(df):
    num = list(df.select_dtypes(include="number").columns)
    third = f"Plot the distribution of {num[0]}" if num else "Show the first 10 rows"
    return ["Summarise this dataset", "Show missing values for each column", third]


def set_pending(q):
    st.session_state.pending_q = q


def save_active():
    """Store the active dataset's AI summary back into the library."""
    lib, name = st.session_state.library, st.session_state.file_name
    if name in lib:
        lib[name]["summary"] = st.session_state.summary


def activate(name):
    rec = st.session_state.library[name]
    st.session_state.pop("pending_q", None)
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
    if name in lib and lib[name]["df"].equals(df):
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
            left.text(name + tag)
            left.caption(f"{len(rec['df']):,} rows × {len(rec['df'].columns)} columns  ·  "
                         f"added {rec['added']}  ·  {len(rec['history'])} questions")
            if name != active and right.button("Open it", key=f"open_{name}", width="stretch"):
                open_dataset(name)
                st.rerun()  # refresh the page behind the window with that dataset

    if total:
        st.subheader("Questions you've asked")
        table = pd.DataFrame([{"Dataset": n, "Question": h["q"],
                               "Result": "answered" if not h["error"] else "didn't work"}
                              for n, h in all_q])
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Save this list (.csv)", table.map(csv_cell).to_csv(index=False),
                           file_name="analysis_history.csv", mime="text/csv")
        st.caption("Questions per dataset")
        st.bar_chart(pd.Series({n: len(r["history"]) for n, r in lib.items()}))
    else:
        st.info("Questions you ask in the Chat tab will be listed here.")
    st.caption(f"This tab can recover recent results after a short disconnect. Download anything you want to keep. "
               f"I keep your last {MAX_DATASETS} datasets and drop the oldest first.")


# ---------------- Floating windows: API key + recent activity ----------------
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
    checkpoint()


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

        if num[col].notna().any():
            counts, edges = np.histogram(num[col].dropna(), bins=30)
            st.bar_chart(pd.DataFrame({"Bin start":edges[:-1], "Count":counts}), x="Bin start", y="Count")
        if 1 < num.shape[1] <= 30:
            st.subheader("Correlations")
            import altair as alt
            matrix = num.corr()
            matrix = matrix.rename_axis("First").rename_axis("Second", axis=1).stack().rename("r").reset_index()
            st.altair_chart(alt.Chart(matrix).mark_rect().encode(
                x="First:N", y="Second:N", color=alt.Color("r:Q",scale=alt.Scale(domain=[-1,1],scheme="redblue")),
                tooltip=["First","Second","r"]), width="stretch")
    st.subheader("The short version")
    if st.button("Give me the short version"):
        with st.spinner("Summarising the data…"):
            st.session_state.summary = ask(GUARD + " Summarise the dataset, quality issues, notable columns and three questions worth exploring.", dataset_analysis_context(df))
    if st.session_state.summary:
        st.text(st.session_state.summary)


def csv_cell(value):
    return "'" + value if str(value).lstrip().startswith(("=", "+", "-", "@")) else value


@st.dialog("About your API key")
def key_window():
    st.write(f"Provider · {NAME}")
    if st.session_state.get("user_key"):
        st.success("Using your session key.")
    elif secret(KEY):
        st.info(f"Shared demo · {st.session_state.get('calls',0)} of {MAX_FREE_CALLS} calls used.")
    else:
        st.info("No shared key. Connect your own key for this session.")
    st.caption("This server receives your key and sends it to the provider. Use a separate restricted key. Never paste it in chat.")
    with st.expander("What actually gets sent to the AI?"):
        st.write("Your question, column names, statistics, five sample rows, common values, recent context and selected results can go to the provider. Avoid private data.")
    with st.form("key_form", clear_on_submit=True):
        entered = st.text_input(f"Your {NAME} key", type="password", max_chars=256)
        if st.form_submit_button("Save my key"):
            if re.fullmatch(r"[A-Za-z0-9_-]{16,256}", entered.strip()):
                st.session_state.user_key = entered.strip()
                st.rerun()
            st.error("Check the key format.")
    if st.button("Remove my key" if st.session_state.get("user_key") else "Skip for now"):
        st.session_state.pop("user_key", None)
        st.rerun()


def display(item):
    if item.get("error"):
        st.error(item["error"])
        return
    st.text(item["stdout"])
    tab = item["result"]
    st.dataframe(tab)
    if item["chart"] != "none":
        data = tab.set_axis(["x", "y"], axis=1)
        plot = {"scatter": st.scatter_chart, "line": st.line_chart, "bar": st.bar_chart}[item["chart"]]
        plot(data, x="x", y="y", x_label=str(tab.columns[0]), y_label=str(tab.columns[1]))
    with st.expander("Show calculation"):
        st.code(item["code"], language="python")


def connected():
    return bool(st.session_state.get("user_key") or secret(KEY))


def chat_tab(df):
    history = st.session_state.history
    q = st.session_state.pop("pending_q", None)
    if not history and not q:
        choices = suggestions(df)
        if st.session_state.file_name == "Sample sales" and list(df.columns) == ['Region','Product','Sales','Units']:
            choices = ["Total Sales by Region", "Average Sales by Product", "Summarise this dataset"]
        for column, text in zip(st.columns(3), choices):
            column.button(text if not text.startswith("Plot the distribution") else "Plot a distribution", on_click=set_pending, args=(text,), width="stretch")
    for item in history:
        with st.chat_message("user"):
            st.text(item["q"])
        with st.chat_message("assistant"):
            display(item)
    if q:
        with st.chat_message("user"):
            st.text(q)
        with st.chat_message("assistant"), st.spinner("Checking your question…"):
            try:
                if connected():
                    prompt = chat_context_messages(df, q, history)[0]["content"]
                    item = next_step(ask, {"data":df, "question":prompt, "goal":q, "has_results":False})
                    item["intent"] = q
                    item["stdout"] = ""
                    try:
                        item["stdout"] = ranked_answer(item, q) or ask(GUARD + " Answer the current question using this calculation. Give the answer first, then a short explanation.",
                                             prompt + "\n" + format_analysis_evidence([item]))
                    except LLMError as exc:
                        item["stdout"] = f"Calculation complete. Explanation unavailable. {exc}"
                else:
                    table = answer(df, q)
                    item = dict(result=table, stdout="Pandas calculation · AI disconnected",
                                code=f"answer(df, {q!r})", chart="bar" if len(table)>1 else "none")
                item.update(q=q, error=None)
            except LLMError as exc:
                item = dict(q=q, error=str(exc))
            except (ValueError, TypeError, OverflowError):
                item = dict(q=q, error="Try a more specific question using the column names." if connected()
                            else "Connect an API key for AI questions. Offline, try Count rows or Total Sales by Region.")
            history.append(item)
            del history[:-30]
            display(item)
    successful = [h for h in history if not h["error"]]
    if successful:
        h = successful[-1]
        st.download_button("Download report", h["q"]+"\n"+h["stdout"]+"\n"+h["result"].to_string(), "analysis.txt", mime="text/plain")


def agent_tab(df):
    rec = st.session_state.library[st.session_state.file_name]
    st.caption("Each step uses the previous results. Review the calculations before acting on the report.")
    goal = st.text_input("What should I dig into for you?", max_chars=600,
                         placeholder="What seems to drive sales the most?", key="goal_"+st.session_state.file_name)
    if st.button("Run deep analysis") and goal.strip():
        # Keep the last successful report if this run gets interrupted.
        evidence = []
        base = business_analysis_guidance(df,goal) + "\n" + dataset_analysis_context(df)[:9000]
        for i in range(MAX_AGENT_STEPS):
            with st.spinner(f"Checking the evidence · step {i+1}"):
                prompt = base + "\nPrevious steps:\n" + format_analysis_evidence(evidence)[:17000]
                try:
                    step = next_step(ask, {"data":df,"question":prompt,"goal":goal,"has_results":bool(evidence)}, deep=True)
                except ValueError:
                    if not evidence:
                        st.warning("I couldn't find a supported calculation for that goal.")
                        return
                    break
                if step is None or any(x["plan"] == step["plan"] for x in evidence):
                    break
                step.update(intent=step["plan"], stdout=step["plan"])
                evidence.append(step)
        with st.spinner("Writing and checking your report…"):
            facts = base + "\nExecuted evidence:\n" + format_analysis_evidence(evidence)[:17000]
            draft = ask(REPORT_SYSTEM + GUARD, facts)
            rec.update(steps=evidence, report=draft, goal=goal)
            checkpoint()
            try:
                rec["report"] = ask(REPORT_SYSTEM + GUARD + " Review the following draft against the evidence and return the corrected report.",
                                    facts[:26000] + "\nDraft:\n" + rec["report"][:3900])
            except LLMError:
                st.warning("Showing the draft. The final review could not run.")
    for i, step in enumerate(rec.get("steps", []), 1):
        with st.expander(f"Step {i}", expanded=True):
            display(step)
    if rec.get("report"):
        st.subheader("Your report")
        st.text(rec["goal"])
        st.text(rec["report"])
        st.download_button("Save the report (.md)", rec["report"], "analysis_report.md", mime="text/markdown")


def main():
    st.set_page_config(page_title="AI Data Analyst", layout="wide", initial_sidebar_state="collapsed")
    st.html(CSS)
    for k,v in (("history",[]),("df",None),("file_name",None),("summary",None),("library",{})):
        st.session_state.setdefault(k,v)
    restored = resume()
    if restored:
        activate(restored)
        st.caption("Restored this tab’s last saved analysis. Personal API keys are never restored.")
    floating_buttons()
    if st.session_state.df is None:
        st.html(WELCOME)
    else:
        st.title("AI Data Analyst")
    if connected():
        st.caption(f"{NAME} · {'Session key' if st.session_state.get('user_key') else 'Shared demo key'} · AI requests share questions, sample rows, statistics and results. Use non-sensitive CSVs only.")
    else:
        st.info(f"AI disconnected. Open API key to use {NAME}. You can still explore data and run basic pandas calculations.")
    if st.session_state.df is None:
        st.caption("Attach a CSV up to 10 MB. Large files are sampled. This tab can recover recent work from server memory for up to 15 minutes. Never upload confidential records.")
    if st.session_state.df is None and st.button("Try sample sales", type="primary"):
        register_dataset("Sample sales", read_csv(SAMPLE))
        checkpoint()
        st.rerun()
    reply = st.chat_input("Ask anything about your data, or attach a CSV", accept_file=True,
                          file_type=["csv"], max_chars=600, max_upload_size=10)
    if reply and reply.files:
        file = reply.files[0]
        try:
            data = read_csv(file.getvalue(), upload=True)
        except (ValueError, csv.Error, OverflowError):
            st.error("Check your CSV. Use up to 10 MB, 32 unique columns and 256 characters per cell.")
            return
        register_dataset(file.name[:150], data)
        checkpoint()
        if reply.text.strip():
            set_pending(reply.text.strip())
        st.rerun()
    df = st.session_state.df
    if df is None:
        if reply:
            st.warning("Attach a CSV or try the sample first.")
        return
    if reply and reply.text.strip():
        set_pending(reply.text.strip())
    if df.attrs.get("source_rows", 0) > len(df):
        st.warning(f"Using a random sample of {len(df):,} of {df.attrs['source_rows']:,} rows. Totals describe the sample only.")
    st.text(f"{st.session_state.file_name}  ·  {len(df):,} rows  ·  {len(df.columns)} columns")
    active = st.session_state.library[st.session_state.file_name]
    if restored and active.get("report"):
        st.session_state.restored_report = restored
    default = "Deep analysis" if st.session_state.get("restored_report") == st.session_state.file_name else "Chat"
    tabs = st.tabs(["Chat", "Overview", "Deep analysis"], default=default)
    for tab, fn in zip(tabs, (chat_tab, eda_tab, agent_tab)):
        with tab:
            try:
                fn(df)
            except LLMError as exc:
                st.error(str(exc))
    save_active()
    checkpoint()


if __name__ == "__main__":
    main()
