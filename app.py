"""AI Data Analyst: upload a CSV, get an EDA overview, ask questions, run deep analysis."""
import ast
import builtins
import contextlib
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


def chat_tab(df):
    st.caption("Ask in plain English. The generated code is shown so you can verify it.")
    for h in st.session_state.history:
        with st.chat_message("user"):
            st.write(h["q"])
        with st.chat_message("assistant"):
            st.code(h["code"], language="python")
            if h["error"]:
                st.error(h["error"])
            else:
                show_output(h["stdout"], h["result"], h["pngs"])

    q = st.chat_input("e.g. What is the average value by category?")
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
def main():
    st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")
    st.title("📊 AI Data Analyst")
    st.write("Upload a CSV, get an instant overview, ask questions in plain English, "
             "or run a deeper multi-step analysis.")

    with st.sidebar:
        st.header("Settings")
        st.text_input("Your own API key (optional)", type="password", key="user_key",
                      help="Leave empty to use the free demo quota. Your key is never stored.")
        if not st.session_state.get("user_key"):
            st.caption(f"Demo AI calls used: {st.session_state.get('calls', 0)}/{MAX_FREE_CALLS}")
        st.caption("Don't upload sensitive data: contents are sent to an AI provider.")

    file = st.file_uploader("Upload a CSV file (max 10 MB)", type="csv")
    if not file:
        st.info("Upload a CSV to begin. Try the Titanic or Superstore dataset from Kaggle.")
        return
    df, last_err = None, None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc)
            break
        except UnicodeDecodeError as e:
            last_err = e
        except Exception as e:
            st.error(f"Could not read this file as CSV: {e}")
            return
    if df is None:
        st.error(f"Could not read this file as CSV: {last_err}")
        return
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0)
        st.warning(f"Large file: using a random sample of {MAX_ROWS:,} rows.")

    if st.session_state.get("file_id") != (file.name, file.size):
        st.session_state.file_id = (file.name, file.size)
        st.session_state.history = []
        st.session_state.summary = None

    tabs = st.tabs(["📋 Overview", "💬 Ask your data", "🔬 Deep analysis"])
    for tab, fn in zip(tabs, (eda_tab, chat_tab, agent_tab)):
        with tab:
            try:
                fn(df)
            except LLMError as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
