# 📊 AI Data Analyst

Upload a CSV, then:
- **Overview:** automatic EDA (stats, missing values, charts) + AI summary
- **Ask your data:** plain-English questions; the LLM writes pandas code, runs it, shows the answer, chart and code (auto-retries on errors)
- **Deep analysis:** a multi-step agent that plans, runs code, self-corrects and writes a downloadable report

**Tech:** Python, pandas, matplotlib, Streamlit, Gemini/Claude API

**Live demo:** (add link)

## Run locally
    pip install -r requirements.txt
    mkdir -p .streamlit && cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your key
    streamlit run app.py

## Design notes
- Provider-agnostic: only `ask_llm()` touches the LLM API.
- Generated code is validated (AST: no imports, no dunder access, no file/network helpers), run with restricted builtins and a timeout.
- Demo quota per session; visitors can paste their own key.

## Limitations
- The code check is a defence-in-depth measure, not a full sandbox. A production system should run code in an isolated container.
- Dataset schema and sample rows are sent to the LLM provider.
- Accuracy depends on the model; see the evaluation section (add your results here).

## Screenshots
(add here)
