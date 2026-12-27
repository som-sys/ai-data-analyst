# Ask your CSV

[Open live demo](https://ai-data-analyst-rgew2zqyzzo5ngdx5mm3ze.streamlit.app/)

Public Streamlit edition of AI Data Analyst. Compare retail sales by region, switch to product averages or upload your own non-sensitive CSV. Download the resulting table as a text report.

Run with Python 3.12 from this branch.

    python -m pip install -r requirements.txt
    python -m pytest -q
    python -m streamlit run app.py

Use **main** and **app.py** on Community Cloud. No secrets required. The separate [local-ai-original](https://github.com/som-sys/ai-data-analyst/tree/local-ai-original) branch is a local experiment that executes generated code and should stay off public hosting.

The public edition parses a limited question grammar and runs fixed pandas operations. Try **Total Sales by Region**, **Average Units by Product** or **Count rows**. Only simple decimal columns are treated as numbers. Blank cells count as missing. Headers containing “ by ” can be ambiguous.

Files are processed server-side. Use UTF-8 CSV up to 1,000,000 bytes, 5,000 rows, 32 columns, 60 characters per header and 256 per cell. Grouped results support 100 groups. These limits bound individual analyses, not aggregate traffic.

