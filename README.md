# Olympic Forecast Engine (SEDS 2026)

Gradio app to explore Paris 2024 and forecast medals per country and sport for LA 2028.
Status: work in progress.

## Run locally
Requires Python 3.12.

    python -m venv .venv
    .venv\Scripts\activate         # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python app.py                  # http://localhost:7860

## Data
| Dataset | Source | Licence |
|---|---|---|
| Paris 2024 | https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games | to be checked |
| Olympics history 1896-2022 | https://www.kaggle.com/datasets/josephcheng123456/olympic-historical-dataset-from-olympediaorg | to be checked |

Download the files into `data/raw/` (not committed).

## Prepare the data
Put the Kaggle files in `data/raw/paris2024/` and `data/raw/history/`, then:

    python -m src.data             # builds data/processed/
    python -m pytest               # data checks
    python -m src.artifacts        # logs raw and processed data to W&B

## Cleaning rules
- One medal per (year, NOC, sport, event, medal type).
- `medals.csv` is the reference for 2024 (1,044 medals); `medals_total.csv` misses one Indonesian medal.
- History starts in 1984; 1996, 2000 and 2008 differ from the official tally by 1 or 2 medals.
- ROC is merged with RUS and FRG with GER. AIN has no history.
- Equestrian disciplines are merged; Trampolining is renamed Trampoline Gymnastics.
- A height or weight of 0 is treated as missing.
