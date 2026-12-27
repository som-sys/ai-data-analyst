import csv

import streamlit as st

from analysis import answer, read_csv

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
st.set_page_config(page_title="CSV Explorer | Soumya Sagar Panigrahi", layout="centered")
st.caption("DATA ANALYTICS   /   SOUMYA SAGAR PANIGRAHI")
st.title("Ask your CSV")
st.write("Compare groups, check data quality and download your findings.")
with st.sidebar:
    st.header("Data source")
    file = st.file_uploader("Use your own CSV", type=["csv"])
    st.caption("Use non-sensitive data only. Files are processed on the Streamlit server. "
               "No external AI service receives your data.")
    st.caption("UTF-8 · 1 MB · 5,000 rows · 32 unique columns · 256 characters per cell")
    st.link_button("View source", "https://github.com/som-sys/ai-data-analyst/tree/public-demo")
try:
    df = read_csv(file.getvalue() if file is not None else SAMPLE)
except (ValueError, csv.Error, OverflowError):
    st.error("Check the file limits, column names, UTF-8 encoding and row widths.")
    st.stop()

st.caption("Uploaded CSV" if file is not None else "Sample data · Retail sales in ₹ · Synthetic figures")
for col, label, value in zip(st.columns(3), ["Rows", "Columns", "Missing cells"],
                             [len(df), len(df.columns), int(df.isna().sum().sum())]):
    col.metric(label, value)
with st.expander("Preview and column quality"):
    st.dataframe(df.head(50), hide_index=True)
    st.dataframe(df.isna().sum().rename("Missing").to_frame())

default = "Total Sales by Region" if file is None else "Count rows"
with st.form("query"):
    query = st.text_input("Ask a question", default, max_chars=160)
    st.caption("Try “Which region had the highest total sales?” or “How many rows per product?”. Use total, average, median, "
               "minimum or maximum with a numeric column. Add “by” and a column to compare groups.")
    st.form_submit_button("Analyze", type="primary")
try:
    table = answer(df, query)
except ValueError:
    st.warning("Use a supported question with exact column names and up to 100 groups.")
    st.stop()
st.text(query)
if len(table) > 1:
    st.bar_chart(table, x="Group", y="Value", color="#907AFF")
st.dataframe(table, hide_index=True)
report = query + "\n\n" + table.to_string(index=False)
st.download_button("Download report", report, "analysis.txt", mime="text/plain")
