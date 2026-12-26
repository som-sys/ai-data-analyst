# AI Data Analyst

A Streamlit app for exploring CSV files with a little help from an AI model. Upload a dataset to get an overview, ask questions in plain English, or run a multi-step analysis and download the report.

## What it can do

- **Explore a dataset:** preview rows, inspect data types and missing values, review summary statistics, distributions and correlations.
- **Ask questions:** describe what you want to know and the AI drafts pandas code. The app shows the code and its output so the analysis is easier to inspect.
- **Deep analysis:** give the agent a broader question. It works through a series of analysis steps and writes a Markdown report.
- **Keep track of a session:** switch between recently uploaded datasets, revisit questions and export the question list.
- **Choose an AI provider:** supports Google Gemini and Anthropic Claude. You can use a server-side demo key or provide your own key for the current session.

## Run locally

Use Python 3.10 or newer.

```bash
git clone https://github.com/som-sys/ai-data-analyst.git
cd ai-data-analyst
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and start:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## API key setup

Create `.streamlit/secrets.toml` locally. Do not commit this file.

For Gemini:

```toml
PROVIDER = "gemini"
GEMINI_API_KEY = "your-gemini-api-key"
MODEL = "your-supported-gemini-model"
```

For Claude:

```toml
PROVIDER = "claude"
ANTHROPIC_API_KEY = "your-anthropic-api-key"
MODEL = "your-supported-claude-model"
```

The repository includes non-secret Streamlit appearance and upload settings in `.streamlit/config.toml`. Keep credentials in `.streamlit/secrets.toml` or your deployment platform's secret manager.

## Data and privacy

The application processes the uploaded CSV in the app process. Prompts sent to the selected AI provider include column names, data types, missing-value counts and a small sample of rows, plus the user's question. Do not upload personal, confidential or otherwise sensitive data unless you have permission and have reviewed the provider's data-handling terms.

Your own API key is kept in Streamlit session state and is not written to a project file. Session history and uploaded datasets are held in memory for the current visit; they are not a persistent database.

## Important execution limitation

The AI can generate Python code that the application executes. The current AST checks, restricted built-ins and execution timeout are useful guardrails, but **they are not a secure sandbox**. Generated code runs in the same application process. Do not deploy this version as a public service for untrusted users or treat it as safe for sensitive workloads. A production deployment needs code execution isolated in a separate, locked-down process or container with resource, filesystem and network restrictions.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit interface, AI provider calls, analysis and session history |
| `.streamlit/config.toml` | Non-secret Streamlit configuration |
| `requirements.txt` | Python dependencies |

## Current limitations

- Recent datasets and questions are session-only.
- The app does not include a benchmark suite, so no accuracy or reliability claims are made.
- Analysis quality depends on the selected model and the quality of the uploaded data.
- A live demo and screenshots are not included yet.

## Built with

Python, pandas, NumPy, matplotlib, Streamlit, Google Gemini and Anthropic Claude.
