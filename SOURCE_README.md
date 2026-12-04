# The Collective Mind source code

This archive contains the website, time-series models, saved sample data, figures, and a reproducible notebook. It does not include the final report, synopsis, or slides because those are uploaded separately.

## Run the website

1. Install Python 3.10 or later.
2. Install packages with `python -m pip install -r requirements-phase3.txt`.
3. Run `python server.py` or double-click `start-website.bat`.

The app needs internet access to retrieve current Wikimedia page views and optional headline context. `phase3_models.py` runs XGBoost and LSTM tuning by default. Prophet fitting is optional with `--include-prophet` and did not finish in the saved Windows evaluation.

## Reproduce the saved comparison

Open `phase3_analysis.ipynb` in Jupyter and run its cells from top to bottom. The model evaluation cell fits the validation grids and may take a few minutes. It writes `phase3_results_reproduced.json` next to the notebook.

The CSV holds 730 consecutive observations of human page views for the English Wikipedia ChatGPT page, from 26 October 2024 through 25 October 2026. The source query is available at <https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/ChatGPT/daily/2024102600/2026102500>.
