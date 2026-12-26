# 📊 AI Data Analyst

I built this to answer a simple question: what if you could just *talk* to a spreadsheet?

Upload a CSV and you can:

- **Get the lay of the land.** An instant overview with stats, missing values, charts and a plain-English summary.
- **Ask questions in everyday language.** The AI writes the pandas code, the app runs it, and you see the answer, any chart, and the code behind it. If the code breaks, it reads the error and tries again (up to 3 times).
- **Hand it a bigger problem.** The deep analysis agent plans several steps, runs them, fixes its own mistakes and writes you a report you can download.
- **Pick up where you left off.** A floating "Recent" window lists the datasets and questions from your visit, lets you jump back to any of them, and exports the list as a CSV.
- **Stay in control of your API key.** A floating "API key" window explains exactly how the key is used and what gets sent to the AI. You can use the free demo or bring your own key.

**Built with:** Python, pandas, matplotlib, Streamlit and the Gemini API (Claude works too).

**Live demo:** (add your link)

## Run it on your own computer
    pip install -r requirements.txt
    mkdir -p .streamlit        # then create .streamlit/secrets.toml (see below)
    streamlit run app.py

Your `secrets.toml` should look like this (never commit it):

    PROVIDER = "gemini"
    GEMINI_API_KEY = "your-key"
    MODEL = "gemini-3.5-flash-lite"

## How it works, briefly
1. Only the column names, types, missing-value counts and 5 sample rows go to the AI. Never the whole file.
2. The AI writes code, and pandas does the actual maths, so the numbers are exact.
3. Before any generated code runs, it's checked for imports, file or network access and sneaky tricks, then run with a 10 second timeout.
4. Only one function (`ask_llm`) talks to the AI provider, so swapping providers means changing one place.

## What it can't do (yet)
- The code check is a safety net, not a true sandbox. For real production use I'd run generated code in an isolated container.
- "Recent" only lasts for one visit. Keeping history between visits would need accounts and a database.
- Accuracy depends on the model. I'm adding a benchmark to measure it. (Add your results here.)

## Screenshots
(add yours here)
