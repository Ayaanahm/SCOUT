# SCOUT

**Which products will fall short next week, and why?** SCOUT scores every SKU in a real FMCG supply chain each morning, ranks them, and explains each score in plain words. A live service replays the data day by day, retrains weekly, and keeps score of its own alerts.

![SCOUT dashboard](docs/dashboard.png)

## What it does

- **Predicts a shortfall a week ahead.** For each SKU, the chance that deliveries over the next 7 days cover less than 80% of what distributors order.
- **Explains every score.** The model is a standardized logistic regression, so each feature's push on a score is exact (coefficient times z-score, in log-odds) rather than an approximation. The dashboard turns the top pushes into a sentence, such as "Raised by days with no delivery, last 14 at 100%, above typical".
- **Runs live.** `scout serve` replays January to August 2023 as if each day were today. The model only sees what was known that morning, retrains every 7 days on outcomes that are already in, and reveals each outcome a week later.
- **Keeps itself honest.** The header shows how often the daily top-5 alerts came true, next to the rate you would get picking 5 SKUs at random.
- **Rolls up to plants.** Each plant's risk is the average risk of its SKUs, weighted by their recent orders.

## Results

Walk-forward evaluation on 21-day folds. Each fold trains only on rows whose outcome was known a day before the fold starts. I tuned features on the first two folds and looked at the last two once, at the end.

**Holdout: 12 June to 22 July 2023, 1,211 scores over 42 days, 26% fell short**

| Model | ROC-AUC | PR-AUC | Brier | Daily top-5 came true |
|---|---|---|---|---|
| **SCOUT** (logistic regression) | **0.642** | **0.391** | **0.190** | **40%** |
| Gradient boosting (LightGBM) | 0.654 | 0.401 | 0.185 | 43% |
| Last week repeats | 0.433 | 0.259 | 0.261 | 29% |
| Base rate (random picks) | 0.500 | 0.320 | 0.192 | 26% |

95% intervals from a bootstrap over days, SCOUT minus the other model:

| vs | ROC-AUC | PR-AUC | Top-5 |
|---|---|---|---|
| Base rate | +0.08 to +0.20 | −0.01 to +0.15 | +8 to +25 points |
| Last week repeats | +0.14 to +0.28 | +0.09 to +0.19 | +5 to +24 points |
| Gradient boosting | −0.04 to +0.02 | −0.04 to +0.02 | −8 to +3 points |

On the tuning weeks the same model scored ROC-AUC 0.759 and top-5 47%. The drop on the holdout is real and is reported as is.

**What this means.** On six weeks it had never seen, SCOUT's daily top-5 list was right 40% of the time, against 26% at random. Gradient boosting was no better, so I kept the model whose explanations are exact.

### Limits I found

- **Overconfident at the top.** Holdout scores above 80% fell short 54% of the time. Ranking is useful; the raw percentages above about 40% read high.
- **Small data.** 221 days and 29 to 32 active SKUs. The intervals above are wide for that reason.
- **Some signs look backwards until you know the data.** A high fill rate this week, or a surge in orders, *lowers* next week's risk in a way you might not expect: deliveries lag orders by a few days, so a busy order week tends to be followed by a heavy delivery week, and a week of catch-up deliveries often comes before a lean one. The model learned that lag; the dashboard labels each value as above or below typical so the reasons read correctly.
- **Nine SKUs left out.** Eight of them have deliveries at 0% to 8% of orders over the whole period, which points to deliveries booked under another code, and one has no plant listed. Keeping them would make the task look easier than it is. `scout evaluate` lists them in `reports/evaluation.json`.
- **No what-if.** Production features barely move the model, so a "what if we produce more" slider would have overstated the effect. I took it out.

## Data

[SupplyGraph](https://github.com/CIOL-SUST/SupplyGraph) (Wasi et al., 2024, LGPL-2.1): real daily records from a Bangladeshi FMCG company, 1 January to 9 August 2023, with sales orders, deliveries to distributors, production and factory issue for 41 SKUs, plus which of 25 plants make each SKU. The data is not copied into this repository; `scripts/fetch_data.sh` downloads it at a pinned commit.

## Features

All computed from data up to and including the scoring day (a test changes every later day and checks that nothing earlier moves).

| Group | Features |
|---|---|
| Recent fill | delivered vs ordered over 7 and 28 days; days with no delivery in the last 14; days since the last delivery |
| Demand | orders last 7 days vs a usual week; order volume over 28 days; day-to-day order swings |
| Supply | production and factory issue vs orders over 14 days; stock built up at the plant; days since the last production run |
| Network | fill rate at SKUs sharing its plants and in its product group; number of plants that make it |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
scripts/fetch_data.sh

scout evaluate            # walk-forward results, writes reports/evaluation.json
scout score --date 2023-06-20 --top 5
scout serve               # dashboard at http://127.0.0.1:8040
pytest -q
```

Or with Docker:

```bash
docker build -t scout . && docker run -p 8040:8040 scout
```

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/state` | Today's ranked SKUs with reasons, plants, track record |
| GET | `/api/skus/{sku}` | One SKU's score history with outcomes, and its last 6 weeks of orders and deliveries |
| GET | `/api/plants/{plant}` | One plant's risk and riskiest SKU |
| GET | `/api/retrains` | When the model retrained and on how many rows |
| POST | `/api/clock` | `step`, `play`, `pause`, `reset` or `seek` the replay |
| GET | `/api/stream` | Server-sent events with the full state each time the clock moves |

## Layout

```
src/scout/
  data.py       load and clean SupplyGraph
  features.py   features, labels and the scoring table
  model.py      logistic regression stored as JSON, exact explanations
  evaluate.py   walk-forward folds, baselines, bootstrap intervals, calibration
  live.py       replay clock, weekly retraining, track record, plant roll-up
  server.py     FastAPI app and server-sent events
  web/          dashboard (plain HTML, CSS and JavaScript)
tests/          16 tests; most run on a small synthetic supply chain
```

## Licence

Code: MIT. Data: SupplyGraph, LGPL-2.1, downloaded separately.
