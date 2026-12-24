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
