# AI Data Analyst

[Open the Streamlit app](https://ai-data-analyst-rgew2zqyzzo5ngdx5mm3ze.streamlit.app/) · [Setup and privacy](GUIDE.md) · [Original local version](https://github.com/som-sys/ai-data-analyst/tree/local-ai-original)

Which region sold the most, and did it sell more units or charge higher prices? Choose **Try sample sales** to explore eight tea and coffee orders, or attach your own CSV in the chat bar.

Gemini reads your question, picks a calculation and explains what the numbers mean. Pandas does the arithmetic. Open **Show calculation** to check how the result was calculated.

- **Chat** remembers recent questions about the current file. Ask “Which region had the highest total sales?” and follow up with “How many units did each region sell?”
- **Overview** shows missing values, summary statistics, distributions and correlations. Choose **Give me the short version** for an AI summary.
- **Deep analysis** works through a broader question in up to six steps and writes a Markdown report you can download.
- **Recent** lets you switch between datasets and export your question history.

The connection status shows whether a shared AI key is configured. If AI is disconnected, use **API key** for a session key. Basic pandas questions and the overview work without a key. Those answers are labelled separately.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Set `GEMINI_API_KEY` in Streamlit Secrets for AI features. See the [guide](GUIDE.md) for configuration and limits. Run `python -m pytest -q` to check the calculations and app with simulated provider responses.

Use non-sensitive data only. AI requests can include sample rows, common values, statistics, recent questions and results. Check the calculations before acting on an interpretation.

The original local experiment ran model-written Python. The public app validates a structured plan and runs predefined calculations instead. Questions requiring arbitrary Python are outside the public app’s scope.
