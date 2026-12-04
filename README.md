# The Collective Mind

**CSET369 · Time Series Analysis**  
Vansh (S24CSEU1127) and Om Sharma (S24CSEU1125)

The project studies public attention through daily human page views for one matched English Wikipedia article. Search terms and recent headlines provide context. Only page views enter the forecasting models.

## Run the website

1. Install Python 3.10 or later.
2. Open a terminal in this folder and install the project packages:

   ```powershell
   python -m pip install -r requirements-phase3.txt
   ```

3. Double-click `start-website.bat`, or run `python server.py`.
4. Search for a topic such as **ChatGPT**, **Taylor Swift**, or **World Cup**.

Internet access is needed to retrieve current Wikimedia page-view data and optional Google News headlines. The project requires at least 500 observed daily values. The live dashboard tunes XGBoost and LSTM on a validation segment, compares them with classical baselines, and uses the lowest final-test RMSE model for its 30-day outlook. Prophet code is included in `phase3_models.py`; use `python phase3_models.py --include-prophet` to request its slower Stan-backed evaluation.

## Reproducible sample

`datasets/ChatGPT_daily_pageviews_2024-10-26_to_2026-10-25.csv` contains 730 consecutive daily records for the English Wikipedia article **ChatGPT**. It has no missing dates. The source API query for this exact sample is:

<https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/ChatGPT/daily/2024102600/2026102500>

The live Wikimedia API can change as it receives updated data. The CSV in this folder preserves the sample used for the report. Wikimedia states that page views count qualifying page requests and excludes traffic identified as automated in the spider or automated categories. The Analytics API data license is CC0 1.0.

## Phase 3 evaluation

The fixed sample evaluation uses a chronological split. Integer rounding gives 510 initial-fit observations (69.86%), 74 validation observations (10.14%), and a final 146-day holdout (20%). Advanced models are refit on the first 584 observations before final testing. Classical baselines use their stated fixed settings on that same training window.

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| ARIMA(1,1,0) | 31,706.12 | 38,350.06 | 67.14% |
| Seasonal ARIMA weekly approximation | 32,879.99 | 39,002.66 | 68.10% |
| XGBoost | 33,127.24 | 39,536.41 | 70.11% |
| LSTM | 47,596.39 | 54,928.61 | 101.34% |
| Holt-Winters additive | 66,329.54 | 77,973.14 | 137.87% |

ARIMA had the lowest RMSE on this one holdout. XGBoost was 3.1% higher and LSTM was 43.2% higher. The advanced models did not improve this sample's holdout error. MAPE is large because daily page views vary widely and some days are much lower than the mean.

The best model's 30-day forecast stays above the attention cutoff of 32,666 daily views. The dashboard therefore reports no crossing within the 30-day horizon. That cutoff is a project-defined proxy: 20% of the observed maximum in the latest 30 days. It is not a universal definition of “trending.”

### Prophet status

The code includes Prophet with a small tuning grid, weekly seasonality, and changepoints. The example has about two years of daily data, so annual seasonality is disabled. In this Windows runtime, the Stan fit did not finish during the available run window, so Prophet has no holdout score in the report or default live dashboard. The source can attempt it with `--include-prophet` after installing the listed requirements. Do not treat it as an evaluated result until that run completes.

## Files

- `server.py`, `server.mjs`, `app.js`, `index.html`, and `styles.css`: website and data-fetching server.
- `phase3_models.py`: classical, XGBoost, LSTM, and optional Prophet comparison.
- `phase3_results.json`: saved metrics and the tuned parameters for the included sample evaluation.
- `phase3_analysis.ipynb`: notebook for profiling the saved dataset and reproducing model comparison and the 30-day signal.
- `datasets/`: the saved daily page-view CSV.
- `deliverables/`: final report, synopsis, and presentation.

## Limits and next work

One Wikipedia article measures attention to that page, not all online discussion. Search can match an unintended article. A single two-year series is small for a deep model and offers limited evidence about annual patterns. One final holdout does not establish performance across topics or future periods. Missing dates are interpolated for model fitting but counted in the profile. Headline context does not explain why page views changed. A future evaluation should use more topics, rolling-origin backtests, a completed Prophet comparison, and a documented contribution split for the viva.

## References

- Wikimedia Analytics API, Pageviews: <https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html>
- Wikimedia Analytics API, access policy and CC0 license: <https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html>
- XGBoost Python API: <https://xgboost.readthedocs.io/en/stable/python/>
- PyTorch `torch.nn.LSTM`: <https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html>
- Prophet Python quick start: <https://facebook.github.io/prophet/docs/quick_start.html>
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C., and Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
- Hyndman, R. J., and Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
- Hyndman, R. J., and Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688.
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
# trend_analysis
