# Does changing the wording change the calculation?

## Live retest on 28 December 2026

All six phrasings returned **Store B by 60 over Store C**. The expected answer was calculated independently from seven transactions: B totals 270, C totals 210, and A totals 200. The two rows for C are separate sales of 105 each.

I uploaded the fixture once to the public Streamlit app, using its shared Gemini connection. I submitted the six prompts below once each in order, choosing **New chat** between questions so earlier answers could not supply the result. A pass required the correct winner and numerical lead. Gemini proposes the calculation, pandas executes it, and the app can format the ranked answer directly. The displayed response measures that full workflow.

| Prompt (exact wording below) | Opening of the public app’s response | Verdict |
|---|---|---|
| 1 · Most total revenue | “Store B is 60 ahead of Store C.” | Pass |
| 2 · Sum by store | “Store B, difference: 60.0” | Pass |
| 3 · Took in the most money | “Store B is 60 ahead of Store C.” | Pass |
| 4 · Add up the till receipts | “Store B, winning margin: 60.0” | Pass |
| 5 · Cumulative revenue | “Store B is 60 ahead of Store C.” | Pass |
| 6 · Combine every sale | “Store B is 60 ahead of Store C.” | Pass |

All six answers included B’s 270 and C’s 210. Responses 2 and 4 mentioned one duplicate row. Repeated values are expected in this fixture and both sales belong in the total. Response 4 also included an irrelevant caution about correlation. There were zero numerical failures in this run. Each wording was tried once on one dataset.

## Controlled retest

After [the calculation fix](https://github.com/som-sys/ai-data-analyst/commit/aa3f3f4), all six questions produced the correct full ranking when supplied a sum plan, and all six also passed when supplied an incorrect maximum plan. The same check previously failed five of those maximum-plan cases. The script exits with a failure status if a ranking differs from the independent answer key.

## Original evaluation

Tested revision [a0c67c4](https://github.com/som-sys/ai-data-analyst/commit/a0c67c4). Six questions ask which store earned the most across all transactions and how far ahead it was. **The calculation layer recovered from a wrong maximum plan for one of the six phrasings.** Even the explicit instruction “Sum Revenue by Store” slipped through.

## Answer key

The seven synthetic transactions deliberately put the biggest individual sale in a different store from the highest total. A has 180 + 20 = 200. B has 95 + 90 + 85 = 270. C has 105 + 105 = 210. **B leads C by 60.** Ranking the largest individual transaction instead puts A ahead of C by 75. [Input CSV](store-sales.csv)

## Controlled calculation tests

Each question went through the same calculation function used by chat, with no earlier messages. For each wording, the test supplied two fixed planner responses. Both named the correct metric and group. One requested a sum and one requested a maximum, reproducing the kind of mistake seen in live chat. A pass required the entire ranked table to match independently summed CSV rows. Each cell below shows the leader and the lead computed from the returned table.

| Question as submitted to the calculation layer | Sum supplied | Maximum supplied |
|---|---|---|
| Which store earned the most total revenue, and by how much did it lead? | B by 60 · pass | B by 60 · pass |
| Sum Revenue by Store. Give the highest store and the difference from second place. | B by 60 · pass | A by 75 · fail |
| Across all transactions, who took in the most money and how far ahead were they? | B by 60 · pass | A by 75 · fail |
| If we add up the till receipts for each shop, which shop comes first and what is its winning margin? | B by 60 · pass | A by 75 · fail |
| Compare cumulative revenue across stores. Name the leader and quantify its advantage over the runner-up. | B by 60 · pass | A by 75 · fail |
| Ignore the size of any single sale. Combining every sale at each location, who wins and by how much over the next location? | B by 60 · pass | A by 75 · fail |

The correct plan passed 6/6. With the wrong plan, the phrase “total revenue” triggered a correction. The other five wordings let the maximum calculation stand. These counts measure the app's ability to correct a supplied plan. Gemini's choice of plan and its final wording require a separate end-to-end measurement. The original attempted live six-question run ended before any responses were recorded.

## Earlier end-to-end observations

A prior public Streamlit check used a different four-row CSV. Store A had transactions of 100 and 50. Store B had 200 and 75. For the first question above, chat originally selected the maximum and answered **B by 100**. After the explicit-total fix, live chat and Deep Analysis both returned **B by 125**, matching 275 minus 150. That successful retest covered one phrasing.

## Reproduce

Install the repository requirements, then run `python evaluation/check_phrasings.py` from the project root. The script prints the independent answer key, every ranked table, each lead and all failures. [Evaluation script](check_phrasings.py)

