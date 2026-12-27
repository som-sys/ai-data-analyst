# Ask your CSV

I built this for those times when I just want a quick answer from a spreadsheet.

[Try the live app](https://ai-data-analyst-rgew2zqyzzo5ngdx5mm3ze.streamlit.app/) with the sample data. Start with **Total Sales by Region**, then try **Average Sales by Product**. You can download the results as a text report.

The public app recognises a few question patterns and uses pandas to calculate the answers. Files are processed on the server, so please leave out sensitive data.

## Run locally

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

[More about the data, methods and limitations](GUIDE.md)
