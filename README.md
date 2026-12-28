# Olympic Forecast Engine (SEDS 2026)

Gradio app to explore Paris 2024 and forecast medals per country and sport for LA 2028.

![Tests](https://github.com/ChahdBEL/olympic-forecast-engine/actions/workflows/tests.yml/badge.svg)

- Live app: https://olympic-forecast-engine.onrender.com (free hosting: the first visit after a quiet period takes about a minute)
- W&B project: https://wandb.ai/chahdbel-projects/olympic-forecast
- W&B report (training and monitoring): https://forge.coreweave.com/wandb/chahdbel-projects/olympic-forecast/reports/Olympic-Forecast-Engine-training-and-monitoring--VmlldzoxODQ4NDAwMA

## Run locally
Requires Python 3.12.

    python -m venv .venv
    .venv\Scripts\activate         # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python app.py                  # http://localhost:7860

## Data
| Dataset | Source | Licence |
|---|---|---|
| Paris 2024 (piterfm) | https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games | CC BY-NC-SA 4.0 |
| Olympics history 1896-2022 (josephcheng123456, from Olympedia.org) | https://www.kaggle.com/datasets/josephcheng123456/olympic-historical-dataset-from-olympediaorg | CC0 |
| Paris 2024 competition venues (data.gouv.fr), venue coordinates only | https://www.data.gouv.fr/datasets/paris-2024-sites-de-competition | Licence Ouverte 2.0 |
| Gracenote Virtual Medal Table, July 2024 (30 predicted totals, used only for comparison) | https://www.nielsen.com/news-center/2024/virtual-medal-table-forecast/ | Published figures, quoted with attribution |

Raw files are stored in `data/raw/paris2024/` and `data/raw/history/`. `data/venue_coords.csv` holds the coordinates of the 35 competition venues, matched by site code (nearby sites of one venue are averaged). Processed files are in `data/processed/` and are cleaned and aggregated from these sources. The raw Paris 2024 files, and the parts derived from them, are shared under CC BY-NC-SA 4.0 for non-commercial use.

## Prepare the data
    python -m src.data             # builds data/processed/
    python -m pytest               # data checks
    python -m src.artifacts        # logs raw and processed data to W&B

## Train the models
    python -m src.train compare                   # baselines and four models on 2016 and 2020
    python -m src.train sweep stage1 --count 30   # P(at least one medal)
    python -m src.train sweep stage2 --count 25   # number of medals
    python -m src.train final                     # 2024 test (once), refit on all data, register the model

One row is a (year, NOC, sport) with at least one athlete entered, 1996-2024. Features use only information known before the Games. Validation uses expanding time windows (2016, 2020); 2024 is the final test.

## Forecast LA 2028
    python -m src.simulate             # 10,000 simulated Games, saved in data/processed/
    python -m src.backtest             # past Games predictions and 2024 ranges

Each (country, sport) has a chance of at least one medal and an expected count; totals are scaled to the medals available in each sport. A shared random effect per country widens the ranges; its size was chosen so the 80% range covers about 80% of medal-winning countries in 2016 and 2020. Assumptions: 2024 athletes, 2024 events plus the LA 2028 additions for athletics, swimming, boxing, archery, golf, artistic gymnastics, table tennis and sport climbing ([IOC](https://www.olympics.com/ioc/news/la28-event-programme-marks-strong-commitment-towards-innovation-and-gender-equality)). Sports with no 2024 entry are not forecast.

Why last Games' athletes (`python -m src.delegation`): in a backtest on 2012, 2016 and 2020 it gave a lower country MAE (1.34) than averaging the last 2 (1.36), last 3 (1.40) or all editions since 1996 (1.43). France hosted in 2024, so its forecast may still be too high. Explanations are SHAP values from LightGBM.

## Extra views
- **About the model**: comparison with simple rules and with Gracenote on 2024, calibration, range coverage, largest errors, limits and version.
- **Possible breakthroughs** (Forecast tab): the best LA 2028 chances among country and sport pairs with no medal at Paris 2024.
- **Results**: Paris 2024 rounds and head-to-head matches, following the sidebar filters.
- **Spotlight & Duel**: Algeria's history and LA 2028 chances, and a side by side comparison of two countries.
- **Time Machine**: what the model predicted for 2016, 2020 (validation) and 2024 (test), with over and under-performers. Rebuild with `python -m src.backtest` after changing the model.
- **CSV download** (Prepare CSV files): the filtered medals and the LA 2028 forecast.

## Monitoring
Each prediction in the app is logged to W&B: inputs, result, latency, model version and the 👍/👎 rating, plus drift scores (PSI of the last 100 queries against the training data, from 20 queries on). Logging runs in the background: if W&B is unavailable the app keeps working. Set `WANDB_API_KEY` as a secret on the host. Deployed traffic is tagged `live`, local traffic `test`.

    python -m src.traffic --count 100              # labelled test queries like normal use
    python -m src.traffic --count 100 --shifted    # very large teams, to show that drift is detected

Only known country codes and sports are logged (anything else becomes `OTHER`), and the app sends at most 30 predictions or ratings per minute.

PSI above 0.25 is a common rule of thumb for a large shift. Small samples make PSI noisy.

## Cleaning rules
- One medal per (year, NOC, sport, event, medal type).
- `medals.csv` is the reference for 2024 (1,044 medals); `medals_total.csv` misses one Indonesian medal.
- History starts in 1984; in 1984-2000 and 2008 the rebuilt totals differ from the official tally by 1 to 3 medals. 2004, 2012, 2016 and 2020 match.
- ROC is merged with RUS and FRG with GER. AIN has no history.
- Equestrian disciplines are merged; Trampolining is renamed Trampoline Gymnastics.
- A height or weight of 0 is treated as missing.

## Design
The look is defined in `src/theme.py` (colors, fonts, chart template) and `assets/` (stylesheet, icons, favicon). The accent is the violet of the Paris 2024 athletics track; gold, silver and bronze are used only for medal data. The font is Archivo (SIL Open Font License, `assets/fonts/OFL.txt`), served by the app itself.
