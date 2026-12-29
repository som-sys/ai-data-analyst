# AI Data Analyst

[Open the Streamlit app](https://ai-data-analyst-rgew2zqyzzo5ngdx5mm3ze.streamlit.app/) · [Setup and privacy](GUIDE.md) · [Original local version](https://github.com/som-sys/ai-data-analyst/tree/local-ai-original)

Which region sold the most, and did it sell more units or charge higher prices? Choose **Try sample sales** to explore eight tea and coffee orders, or attach your own CSV in the chat bar.

Gemini reads your question, picks a calculation and explains what the numbers mean. Pandas does the arithmetic. For questions such as “Which store had the highest total revenue?”, the app checks that the calculation sums sales before ranking stores. Open **Show calculation** to check how the result was calculated.

- **Chat** remembers recent questions about the current file. Ask “Which region had the highest total sales?” and follow up with “How many units did each region sell?”
- **Overview** shows missing values, summary statistics, distributions and correlations. Choose **Give me the short version** for an AI summary.
- **Deep analysis** works through a broader question in up to six steps and writes a Markdown report you can download.
- **Recent** lets you switch between datasets and export your question history.

The connection status shows whether a shared AI key is configured. If AI is disconnected, use **API key** for a session key. Basic pandas questions and the overview work without a key. Those answers are labelled separately.

[Read the six live Gemini results, the original failures and the calculation retest](evaluation/README.md).

## Try the sample data

The original built-in sales example requires no upload. To explore other scenarios, download one of these synthetic files and attach it in the chat bar.

| CSV | Rows | Example question |
|---|---:|---|
| [Retail orders](data/samples/retail_orders.csv) | 120 | Total Sales by Region |
| [Support tickets](data/samples/support_tickets.csv) | 95 | Average ResolutionHours by Channel |
| [Marketing campaigns](data/samples/marketing_campaigns.csv) | 144 | Total Revenue by Channel |

All three downloadable files contain synthetic, non-sensitive demonstration data. The existing sample of eight sales rows and the evaluation dataset are unchanged.

## Application screenshots

![Verified live Gemini result: sales grouped by region](assets/screenshots/live-sales-answer.jpg)

![Verified live overview of the built-in sample](assets/screenshots/live-overview.jpg)

The live sample returned South 42,200; West 35,400; East 34,600; and North 30,300. The figures are directly reproducible from the included eight rows. The results describe synthetic transactions, not a real business.

### Marketing campaigns example

[**Download the marketing campaigns CSV**](https://raw.githubusercontent.com/som-sys/ai-data-analyst/main/data/samples/marketing_campaigns.csv). The 144 synthetic records contain campaign date, channel, region, spend, impressions, clicks, orders and revenue. Attach the file in the chat bar and ask **Total Revenue by Channel**.

The live Gemini response returned Search 375,549.18; Social 201,274.22; Email 165,030.15; and Display 130,411.17. I checked all four grouped totals directly with pandas. This comparison describes synthetic revenue, not marketing effectiveness or causality.

![Live marketing campaign revenue totals and bar chart](assets/screenshots/marketing-campaigns-analysis.jpg)

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Set `GEMINI_API_KEY` in Streamlit Secrets for AI features. See the [guide](GUIDE.md) for configuration and limits. Run `python -m pytest -q` to check the calculations and app with simulated provider responses.

Use non-sensitive data only. For same-tab recovery, the server keeps recent results and datasets in a temporary memory cache. See the [retention limits](GUIDE.md). AI requests can include sample rows, common values, statistics, recent questions and results. Check the calculations before acting on an interpretation.

The original local experiment ran model-written Python. The public app validates a structured plan and runs predefined calculations instead. Questions requiring arbitrary Python are outside the public app’s scope.
