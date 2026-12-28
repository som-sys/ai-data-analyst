# Using AI Data Analyst

[Live app](https://ai-data-analyst-rgew2zqyzzo5ngdx5mm3ze.streamlit.app/) · [Project overview](README.md)

## Connect Gemini

In Streamlit Community Cloud, open the app settings and choose **Secrets**. For local use, create `.streamlit/secrets.toml` in the project folder. Put your key in the private settings only.

```toml
GEMINI_API_KEY = "replace-with-your-private-key"
```

Gemini is the default. You can override the model with `MODEL`. The default is `gemini-3.5-flash-lite`. For the alternative provider, set `PROVIDER = "claude"`, provide `ANTHROPIC_API_KEY` and set `MODEL` to an available Claude model. Check that any existing model override matches the chosen provider. Save and restart if needed.

For a quick check, run **Try sample sales** and ask which region leads in sales. South should have 42,200. Ask how far ahead it is. West has 35,400, so the gap is 6,800. Confirm the app shows an AI explanation as well as the calculation.

## What leaves the app?

The Streamlit server receives your file. AI requests send the provider your question and relevant context, which can include headers, the first five rows, common category values, statistics, recent turns and result excerpts. Small files may be represented in full. Use synthetic or non-sensitive data. Session keys also pass through the app server. Use a separate restricted key and remove it after use.

The shared key allows 15 calls per session, with 12 calls per minute and 120 per hour across a running server process. A chat typically uses two calls. Deep analysis, retries and report review use more. These counters reset on restart. Set a provider-side quota for a firm limit. Personal keys use their own quota.

## Working with files

Attach a CSV up to 10 MB with up to 32 unique headers and 256 characters per cell. UTF-8 works best. Windows-1252 is the fallback. Large uploads use a repeatable random sample of at most 100,000 rows or one million cells, whichever comes first. The app warns when totals only cover a sample.

**Recent** keeps up to five datasets and 30 chat turns per dataset in the current session. **New chat** clears the current conversation. Short disconnects and reloads in the same tab can recover saved results for up to 15 minutes. The tab holds a temporary recovery ID. The server keeps a bounded, in-memory copy of the dataset library, completed reports, chat history and usage count. Recovery excludes personal API keys and never resubmits an interrupted question. Closing the tab, disabled browser storage, memory limits or a server restart can prevent recovery. Download the text answer, Markdown report or CSV history before closing the session.

## How questions work

Gemini can request a preview, missing values, descriptive statistics, group comparisons, rankings, totals, averages, counts, distinct counts, ranges via minimum and maximum, standard deviations, medians, ratios, monthly totals, correlations and charts. Plans can include a simple filter. The server checks the operation, column names and types before using pandas. A grouped result can have up to 100 groups. Charts and report evidence may show only a subset.

If AI is disconnected, try **Count rows**, **Total Sales by Region** or **Average Sales by Product**. That mode uses simple question patterns. An AI service error is shown explicitly.

The [original local branch](https://github.com/som-sys/ai-data-analyst/tree/local-ai-original) preserves the unrestricted analysis workflow. Keep that branch off public hosting. The public app never runs model-generated Python.
