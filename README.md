# Makkah Retail Seasons

How much do Ramadan, Hajj and payday change card spending in Makkah, and how much should the city expect in Ramadan 1448 (Feb–Mar 2027)?

This project uses public data from SAMA (the Saudi Central Bank) on weekly point-of-sale transactions. The data is cleaned with a human-in-the-loop review, each season's effect is measured against normal weeks, and a forecast is built and tested on weeks the model never saw.

> **AI review agent for data quality** ([details](#review-agent-it-suggests-a-person-decides)): it reviews each data-quality issue, suggests a decision with its reason, and a person approves. On this data's 212 issues:
> - **Time:** it sorts and explains every issue in under a minute. A full manual review would take roughly 7 to 14 hours (estimate: 2–4 minutes per issue); with the agent, the review takes under an hour.
> - **Focus:** cases to review one by one went from 22 to 8; the rest are approved as a list, each with a written reason.
> - **Accuracy:** it matched the reviewer in 37 of 40 test cases (93%) and never flagged correct data as wrong.
> - **Privacy:** it runs entirely on the local machine; no data goes to an outside service.

![Forecast for Ramadan 1448](data/forecast/forecast_ramadan_1448.png)

## Key findings

**Seasons compared with a normal week** (normal weeks nearby are the baseline, so growth over the years doesn't inflate the numbers):

| Season | Median uplift | Weeks |
|---|---|---|
| Ramadan: last 10 days | **+100%** | 8 |
| Ramadan: first 20 days | +39% | 14 |
| Eid al-Fitr | +30% | 6 |
| Hajj & Eid al-Adha | +17% | 10 |
| Salary week (contains the 27th) | +15% | 55 |

- **Ramadan is Makkah's biggest season, bigger than Hajj.** The peak Ramadan week was 534M SAR in 1442 AH and 1,076M in 1446 AH, consistently about 2× a normal week.
- **During Ramadan, Makkah's share of national card spending jumps** from 3.7% in a normal week to 6.1% in the last 10 days. During Hajj it stays at 3.7%.
- **Growth is slowing.** A normal week went from about 250M SAR (1442 AH) to 495M (1446 AH), but most of that rise came in the early years.

**Forecast for Ramadan 1448:**
- Peak week starting 21 Feb 2027: about **1.2 billion SAR**, with an 80% range of 1.0–1.5bn.
- Ramadan plus Eid (5 weeks): about **4.5 billion SAR** in card sales.

![Season uplift](data/analysis/season_uplift.png)

## How the forecast was tested

The model is a regression on log sales: a growth trend plus one multiplier per season. It was kept simple on purpose, so that every number in it can be explained to a business reader. It is trained on the most recent 2 years.

| Test | Model error (MAPE) | Naive guess* |
|---|---|---|
| Ramadan 1446 (2025), hidden from training | **11.0%** | 28.7% |
| 2025–26 weeks from SAMA's PDF reports, trained on data to Jul 2025 | **6.4%** | 15.9% |

\*The naive guess repeats the average of the last 8 weeks.

**Known weakness:** in Test 1 the model under-forecast the very top week (1,033M forecast vs 1,218M actual), so the peak forecast for 1448 is more likely too low than too high.

![Test 1](data/forecast/test1_ramadan_1446.png)

## Data-quality process

The checks find issues and a review agent explains them, while every decision that changes the data stays with a person.

```
01 structural cleaning → 02 automatic checks → review agent → human review → 03 apply decisions → analysis
   (no judgement)        (finds, never fixes)  (explains,       decisions.csv  (only what was approved)
                                                suggests)
```

- 6 automatic checks: missing or duplicate weeks, irregular week spacing, parts not summing to the total, city-name mismatches, outliers, and values SAMA changed between reports.
- Each issue gets a stable ID and a ranking. Outliers are tagged with the Hijri or Gregorian event that week, such as Ramadan, National Day or salary week.
- 212 issues were reviewed by hand and the decisions are recorded in [`data/review/decisions.csv`](data/review/decisions.csv). For example, `Hail → Hayel` was mapped, `Other` vs `Others` was kept separate, and outliers explained by real events were kept.
- One real finding from the review: a jump across almost every city in the week of 27 Sep 2026 turned out to be a salary week right after National Day. Salary week was added as a calendar event, and medium-severity outlier flags dropped from 18 to 7.

Details: [DATA_QUALITY_PROCESS.md](DATA_QUALITY_PROCESS.md)

## Review agent: it suggests, a person decides

**Why it matters.** Preparing and cleaning data is still a large share of an analyst's week: in Anaconda's 2021 State of Data Science survey, respondents reported spending 39% of their time on data prep and cleansing, more than on model training, selection and deployment combined ([InfoWorld](https://www.infoworld.com/article/3627276/data-science-needs-drudges.html)). Companies now want AI agents to take on this work, yet in a 2026 survey of 540+ data leaders, data quality and trust were the number-one barrier to putting AI agents into production ([Modern Data Report via CXOToday](https://cxotoday.com/ai/the-ai-agent-data-bottleneck-57-of-firms-pilot-agents-but-only-8-have-production-ready-data/)). Gartner published research on AI agents for data quality in October 2026 ([Gartner](https://www.gartner.com/en/documents/8585073)). Research on data cleaning argues for keeping the person in the loop, with transparency on what changes, rather than handing full control to an agent ([VLDB 2026 workshop paper](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/QDB/QDB26_5.pdf)).

**What the agent does** ([`agent/`](agent/)):

| Step | What happens | Changes the data? |
|---|---|---|
| Gather facts (`context.py`) | For each issue: the value against its neighbouring weeks, the Hijri and Gregorian events that week, and how many other cities or sectors moved the same way. For names: spelling similarity and sales level where the two sources meet | No |
| Triage (`rules.py`) | Suggests a decision with a confidence and a reason in simple Arabic. Explained issues are marked for quick approval; anything that would change the data, or that the facts don't explain, goes to a person | No |
| Explain (`llm.py`, optional) | A language model reviews only the issues sent to a person: by default a local model through Ollama, so nothing leaves the machine; Claude's API only with `--allow-cloud`. Its answer is limited to the allowed decisions, and any other answer becomes "needs review" | No |
| Review screen (`review_app.py`) | Shows the issue, the chart, the agent's suggestion and the facts behind it. The reviewer approves or decides otherwise; each decision is saved with name, time taken and whether it agreed with the agent | Writes `decisions.csv` only on the reviewer's click |

![How the agent handled the issues](data/review/agent_triage.png)

**Results on this data** (rules only, `python -m agent.evaluate`):
- 204 of 212 issues come with a written reason and can be approved quickly. 8 go to a person: 4 name matches, because merging changes the data, and 4 unusual weeks.
- In the first, manual review, 22 cases needed a decision one by one (18 unusual weeks and 4 names), with the rest accepted without a written reason. After salary week was added to the calendar, the checks alone left 11. The agent leaves 8: it cleared 3 more unusual weeks by finding that most of the market moved the same week, and every other issue now has a written reason.
- **Time** (measured for the agent, estimated for a person): the rules sort and explain all 212 issues in about 6 seconds, and a local model explains the 8 hard ones in about 30 seconds. Reviewing every issue by hand would take roughly 7 to 14 hours at 2–4 minutes per issue; with the agent it is 8 issues in detail plus one reviewed list, under an hour.
- **Other vs Others:** the names look alike, but sales differ about 4×, so the agent suggests keeping them separate. Spelling alone would have merged them.
- For 3 weeks the agent says "needs review" instead of guessing.
- Where it made a suggestion, it matched the reviewer's decision in 209 of 209 cases. Most decisions here were "keep", so this is an easy test; the real test is new data.

**Runs locally, no data leaves the machine.** Many organisations can't send their data to an outside AI service. So by default:
- The rules and the review screen run entirely on your computer. The screen loads no fonts or scripts from the internet, listens on `localhost` only, and sends no usage statistics.
- The optional language model runs on your own machine through [Ollama](https://ollama.com). The code refuses to send to any address other than `localhost`.
- Using Claude's API instead has to be switched on explicitly with `--allow-cloud`, and the run says where the data went.

**Local model test** (`python -m agent.compare`, qwen2.5:7b through Ollama on a MacBook Air, 40 issues: the 8 hard ones plus 32 picked at random). The model was tested twice:

| | First try | After the fix |
|---|---|---|
| Agreed with the reviewer | 30 of 40 | **37 of 40** |
| Said "needs review" instead of guessing | 3 | 3 |
| Wrong, and said so with high confidence | **7** | **0** |
| Average time per issue | 6.5 s | 7.7 s |

**First try.** It suggested excluding 6 real weeks: 5 of them had the explanation in the facts it was given, such as Ramadan or Eid al-Fitr. It also suggested merging Other and Others, saying their sales levels match, when the facts showed about a 4× difference.

**The fix**, with no change of model:
1. Spell out the yes/no facts the decision depends on (`explained_by_calendar`, `market_wide_move`, `sales_levels_match`), with an order of steps and examples, so a small model doesn't have to work them out from numbers. This alone took it from 30 to 36 of 40, and from 7 confident mistakes to 1.
2. Check every suggestion against those facts in code. A suggestion that contradicts them is not passed on: the screen shows a warning and the rules' suggestion instead. This caught the last mistake.

The rules alone also score 37 of 40 with 0 mistakes on these issues, so the model's value here is the written explanation, not a better decision. Its Arabic is still stiff. Throughout, no model answer could change the data: every decision stays with the reviewer.

**Tool-using agent** (`agent/tool_agent.py`). The workflow above calls the model once with facts the code gathered. The agent instead gets read-only tools (sales around a week, the calendar, how other cities moved, a comparison of two names), decides which to call, and submits a suggestion when it is ready. The same fact check and the same rule apply: it suggests, a person decides. It runs on a local model, with at most 6 tool calls per issue.

Same 40 issues, run on a Windows PC with two sizes of local model (after the fact check; results per run in `data/review/runs/`):

| | Workflow 7B | Agent 7B | Workflow 14B | Agent 14B |
|---|---|---|---|---|
| Agreed with the reviewer | **37** | 36 | **37** | 33 |
| Said "needs review" | 3 | 1 | 3 | 7 |
| Wrong with a guess | **0** | 3 | **0** | **0** |
| Wrong with a guess, before the fact check | 1 | 12 | 0 | 0 |
| Seconds per issue | 3.6 | 5.7 | 3.1 | 6.8 |

- **7B agent:** it looked up the right things, but leaned towards excluding weeks, 11 times, including weeks where its own calendar lookup returned Ramadan or Eid. The fact check blocked 9.
- **14B agent:** no wrong guesses at all, even before the fact check, and clearer Arabic. It was more cautious: 7 "needs review", including 2 name matches where it used up its tool calls without deciding.
- **14B workflow:** matched the rules exactly, with no mistakes even before the fact check.

**Takeaway:** a small model did better with the facts worked out for it than with freedom to find them. A larger model made no mistakes either way, and as an agent it chose to say "needs review" rather than guess. The workflow stays the default; the agent is kept as an option for larger models.

```bash
python -m agent.run                                   # rules only, fully local
ollama pull qwen2.5:7b                                # once: download a local model (~5 GB)
python -m agent.run --mode llm                        # + local model for issues sent to a person
python -m agent.run --mode llm --backend claude --allow-cloud   # optional: Claude's API (data leaves the machine)
streamlit run agent/review_app.py                     # review screen; practice mode works on a separate copy
python -m agent.evaluate                              # compare the agent with the decisions made
python -m agent.compare --agent                       # local workflow vs local tool-using agent vs the decisions made
```

## Notebooks

| Notebook | What it does |
|---|---|
| `01_structural_cleaning.ipynb` | Fixes layout, dates and units, extracts the PDF tables, and merges both sources |
| `02_data_quality_review.ipynb` | Runs the automatic checks and builds the review queue |
| `03_apply_decisions.ipynb` | Applies the reviewer's decisions, adds Hijri calendar flags, and saves clean data |
| `04_season_effects.ipynb` | Measures each season's uplift and Makkah's share of national spending |
| `05_forecast.ipynb` | Builds and backtests the model, then forecasts Ramadan 1448 |

Each notebook is generated from its `build_0X.py` script. The checks live in [`dq/checks.py`](dq/checks.py).

## Data

- [KAPSARC Data Portal](https://datasource.kapsarc.org/explore/dataset/point-of-sale-transactions-by-sector-and-city/): SAMA weekly POS by city and sector, May 2020 – Jul 2025 (`data/raw/kapsarc_pos.csv`)
- SAMA weekly POS reports (PDF, from sama.gov.sa): the weeks still published, up to Nov 2026 (`data/raw/sama_pdfs/`)

## Limits

- Coverage has gaps: SAMA only keeps its latest reports online. Missing weeks are listed in `data/interim/coverage_gaps.csv` and are not filled in.
- Card payments only, so cash spending isn't counted.
- Weeks before 21 Jun 2020 (COVID lockdown) are excluded from the analysis.
- Hijri dates are calculated with the Umm al-Qura calendar, so a one-day shift in the start of Ramadan moves the weeks slightly.

## Run

```bash
pip install -r requirements.txt
for i in 1 2 3 4 5; do python build_0$i.py && jupyter nbconvert --to notebook --execute --inplace 0${i}_*.ipynb; done
```

---
Maher Al-Qurashi · Makkah
