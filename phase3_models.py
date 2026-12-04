"""Phase 3 forecasting methods for The Collective Mind.

Run this script with the project's pinned requirements. The time split is
chronological: 70% training, 10% validation for tuning, and 20% final test.
"""
from __future__ import annotations

import json
import math
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError:  # optional for the classical-only prototype
    torch = None
    nn = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    from prophet import Prophet
except ImportError:
    Prophet = None

ROOT = Path(__file__).resolve().parent


def _rmse(actual: list[float], predicted: list[float]) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def _metrics(actual: list[float], predicted: list[float]) -> dict[str, float | None]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    err = np.abs(a - p)
    nonzero = a != 0
    return {
        "mae": round(float(np.mean(err)), 2),
        "rmse": round(float(np.sqrt(np.mean((a - p) ** 2))), 2),
        "mape": round(float(np.mean(err[nonzero] / np.abs(a[nonzero])) * 100), 2)
        if np.any(nonzero) else None,
    }


def _calendar_features(day: date, index: int) -> list[float]:
    dow = day.weekday()
    doy = day.timetuple().tm_yday
    return [
        math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
        math.sin(2 * math.pi * doy / 365.25), math.cos(2 * math.pi * doy / 365.25),
        index / 730.0,
    ]


def _xgb_row(log_history: list[float], day: date, index: int) -> list[float]:
    row = [log_history[-lag] for lag in (1, 2, 3, 7, 14, 28)]
    row.extend([float(np.mean(log_history[-7:])), float(np.mean(log_history[-28:]))])
    row.extend(_calendar_features(day, index))
    return row


def _xgb_train_rows(values: list[float], dates: list[date]) -> tuple[np.ndarray, np.ndarray]:
    z = np.log1p(np.maximum(0, np.asarray(values, dtype=float)))
    features, targets = [], []
    for idx in range(28, len(z)):
        features.append(_xgb_row(z[:idx].tolist(), dates[idx], idx))
        targets.append(z[idx])
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def _xgb_forecast(
    history: list[float], history_dates: list[date], future_dates: list[date], params: dict[str, Any]
) -> list[float]:
    if xgb is None:
        raise RuntimeError("XGBoost is unavailable. Install requirements-phase3.txt.")
    X, y = _xgb_train_rows(history, history_dates)
    model_params = {
        "objective": "reg:squarederror", "max_depth": int(params["max_depth"]),
        "eta": float(params["learning_rate"]), "min_child_weight": 5,
        "subsample": 0.9, "colsample_bytree": 0.9, "lambda": 5.0,
        "tree_method": "hist", "nthread": 1, "seed": 42, "verbosity": 0,
    }
    booster = xgb.train(model_params, xgb.DMatrix(X, label=y),
                        num_boost_round=int(params["n_estimators"]), verbose_eval=False)
    log_history = np.log1p(np.maximum(0, np.asarray(history, dtype=float))).tolist()
    out: list[float] = []
    for offset, day in enumerate(future_dates, start=len(history)):
        next_row = np.asarray([_xgb_row(log_history, day, offset)], dtype=np.float32)
        pred = float(booster.predict(xgb.DMatrix(next_row))[0])
        pred = max(-10.0, min(20.0, pred))
        out.append(max(0.0, float(np.expm1(pred))))
        log_history.append(pred)
    return out


def _prophet_forecast(
    history: list[float], history_dates: list[date], future_dates: list[date], params: dict[str, Any]
) -> list[float]:
    if Prophet is None:
        raise RuntimeError("Prophet is unavailable. Install requirements-phase3.txt.")
    train = pd.DataFrame({
        "ds": pd.to_datetime(history_dates),
        "y": np.log1p(np.maximum(0, np.asarray(history, dtype=float))),
    })
    model = Prophet(
        growth="linear", changepoint_prior_scale=float(params["changepoint_prior_scale"]),
        seasonality_prior_scale=float(params["seasonality_prior_scale"]),
        # One seasonal cycle is too little evidence for a stable annual term in
        # this two-year example, so retain weekly seasonality and the flexible trend.
        yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False,
        n_changepoints=min(8, max(3, len(train) // 60)), uncertainty_samples=0,
    )
    model.fit(train, seed=42, iter=1000, tol_rel_obj=1e-4, refresh=250)
    future = pd.DataFrame({"ds": pd.to_datetime(future_dates)})
    pred = np.asarray(model.predict(future)["yhat"], dtype=float)
    return np.maximum(0.0, np.expm1(np.clip(pred, -10, 20))).tolist()


class _LSTMForecaster(nn.Module if nn is not None else object):
    def __init__(self, hidden_size: int):
        if nn is None:
            raise RuntimeError("PyTorch is unavailable. Install requirements-phase3.txt.")
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :])


def _lstm_fit(history: list[float], lookback: int, hidden_size: int, epochs: int):
    if torch is None:
        raise RuntimeError("PyTorch is unavailable. Install requirements-phase3.txt.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    log_values = np.log1p(np.maximum(0, np.asarray(history, dtype=np.float32)))
    center = float(np.mean(log_values))
    scale = float(np.std(log_values)) or 1.0
    z = (log_values - center) / scale
    X, y = [], []
    for idx in range(lookback, len(z)):
        X.append(z[idx - lookback:idx])
        y.append(z[idx])
    X_t = torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(-1)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32)).view(-1, 1)
    model = _LSTMForecaster(hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    model.eval()
    return model, z.tolist(), center, scale


def _lstm_forecast(
    history: list[float], future_dates: list[date], params: dict[str, Any]
) -> list[float]:
    lookback = int(params["lookback"])
    model, z_history, center, scale = _lstm_fit(
        history, lookback, int(params["hidden_size"]), int(params.get("epochs", 50))
    )
    out: list[float] = []
    for _ in future_dates:
        window = torch.tensor(z_history[-lookback:], dtype=torch.float32).view(1, lookback, 1)
        with torch.no_grad():
            pred_z = float(model(window).item())
        pred_z = max(-5.0, min(5.0, pred_z))
        z_history.append(pred_z)
        out.append(max(0.0, float(np.expm1(pred_z * scale + center))))
    return out


def _validation_tune(values: list[float], dates: list[date], train_end: int, val_end: int,
                     include_prophet: bool = False) -> dict[str, Any]:
    train_y, train_d = values[:train_end], dates[:train_end]
    val_y, val_d = values[train_end:val_end], dates[train_end:val_end]
    tuning: dict[str, Any] = {}

    if xgb is not None:
        rows = []
        for depth in (2, 3):
            for estimators in (80, 160):
                for rate in (0.03, 0.08):
                    params = {"max_depth": depth, "n_estimators": estimators, "learning_rate": rate}
                    pred = _xgb_forecast(train_y, train_d, val_d, params)
                    rows.append({"params": params, "rmse": round(_rmse(val_y, pred), 2)})
        tuning["xgboost"] = rows

    if include_prophet and Prophet is not None:
        rows = []
        for cp in (0.01, 0.1):
            for sp in (0.1, 1.0):
                params = {"changepoint_prior_scale": cp, "seasonality_prior_scale": sp}
                pred = _prophet_forecast(train_y, train_d, val_d, params)
                rows.append({"params": params, "rmse": round(_rmse(val_y, pred), 2)})
        tuning["prophet"] = rows

    if torch is not None:
        rows = []
        for lookback in (14, 28):
            for hidden in (8, 16):
                params = {"lookback": lookback, "hidden_size": hidden, "epochs": 50}
                pred = _lstm_forecast(train_y, val_d, params)
                rows.append({"params": params, "rmse": round(_rmse(val_y, pred), 2)})
        tuning["lstm"] = rows
    return tuning


def _best_params(tuning: dict[str, Any], family: str) -> dict[str, Any]:
    rows = tuning.get(family, [])
    if not rows:
        return {}
    return min(rows, key=lambda row: row["rmse"])["params"]


def evaluate_series(values: list[float], dates: list[date], run_tuning: bool = True,
                    include_prophet: bool = False) -> dict[str, Any]:
    """Compare baselines and advanced models using validation-only tuning."""
    if len(values) != len(dates) or len(values) < 100:
        raise ValueError("Provide at least 100 dated daily observations.")
    values = [max(0.0, float(v)) for v in values]
    n = len(values)
    train_end, val_end = int(n * 0.70), int(n * 0.80)
    test_start = val_end
    train_test_y, train_test_d = values[:test_start], dates[:test_start]
    test_y, test_d = values[test_start:], dates[test_start:]
    tuning = _validation_tune(values, dates, train_end, val_end, include_prophet) if run_tuning else {}
    results: list[dict[str, Any]] = []
    forecasts: dict[str, list[float]] = {}
    params_by_model: dict[str, dict[str, Any]] = {}

    # Existing classical methods remain the baseline.
    sys.path.insert(0, str(ROOT))
    try:
        import server as classic
        split = test_start
        tr, actual = values[:split], values[split:]
        model_fns = {
            "ARIMA(1,1,0)": lambda h: classic.forecast_arima(tr, h),
            "Seasonal ARIMA (weekly approximation)": lambda h: classic.forecast_sarima(tr, h, 7),
            "Holt-Winters additive (7-day season)": lambda h: classic.forecast_hw(tr, h, 7),
        }
        for name, fn in model_fns.items():
            pred = fn(len(actual))
            results.append({"name": name, "family": "classical", **_metrics(actual, pred)})
            forecasts[name] = pred
            params_by_model[name] = {"order": "fixed baseline"}
    except ImportError:
        pass

    advanced = [
        ("XGBoost", "xgboost", _xgb_forecast),
        ("LSTM", "lstm", _lstm_forecast),
    ]
    if include_prophet:
        advanced.append(("Prophet", "prophet", _prophet_forecast))
    for name, family, fn in advanced:
        try:
            params = _best_params(tuning, family)
            if not params:
                continue
            if family == "lstm":
                params = {**params, "epochs": 50}
                pred = fn(train_test_y, test_d, params)
            else:
                pred = fn(train_test_y, train_test_d, test_d, params)
            results.append({"name": name, "family": "advanced", "tuned_parameters": params, **_metrics(test_y, pred)})
            forecasts[name] = pred
            params_by_model[name] = params
        except Exception as exc:
            results.append({"name": name, "family": "advanced", "error": f"{type(exc).__name__}: {exc}"})

    ranked = [r for r in results if "rmse" in r and r["rmse"] is not None]
    if not ranked:
        raise RuntimeError("No model produced a valid holdout forecast.")
    best = min(ranked, key=lambda row: row["rmse"])

    # Create the selected model's 30-day outlook from all available observations.
    last_day = dates[-1]
    future_dates = [last_day.fromordinal(last_day.toordinal() + i) for i in range(1, 31)]
    future: dict[str, list[float]] = {}
    best_params = params_by_model.get(best["name"], {})
    try:
        if best["name"] == "ARIMA(1,1,0)":
            future[best["name"]] = classic.forecast_arima(values, 30)
        elif best["name"] == "Seasonal ARIMA (weekly approximation)":
            future[best["name"]] = classic.forecast_sarima(values, 30, 7)
        elif best["name"] == "Holt-Winters additive (7-day season)":
            future[best["name"]] = classic.forecast_hw(values, 30, 7)
        elif best["name"] == "XGBoost":
            future[best["name"]] = _xgb_forecast(values, dates, future_dates, best_params)
        elif best["name"] == "LSTM":
            future[best["name"]] = _lstm_forecast(values, future_dates, best_params)
        elif best["name"] == "Prophet":
            future[best["name"]] = _prophet_forecast(values, dates, future_dates, best_params)
    except Exception as exc:
        future["error"] = [str(exc)]

    threshold = max(values[-30:]) * 0.20
    best_future = future.get(best["name"], [])
    duration = 0 if values[-1] <= threshold else next((i + 1 for i, x in enumerate(best_future) if x <= threshold), None)
    validation_winner = {
        family: min(rows, key=lambda row: row["rmse"])
        for family, rows in tuning.items() if rows
    }
    return {
        "n": n, "initial_fit": train_end, "train": test_start, "validation": val_end - train_end,
        "test": n - test_start, "split": "70% fit / 10% validation / 20% final holdout",
        "models": results, "tuning": tuning, "validation_winners": validation_winner,
        "best_model": best["name"], "forecast30": future,
        "attention_threshold": round(threshold, 2), "attention_days": duration,
        "threshold_rule": "First forecast day below 20% of the observed maximum in the most recent 30 days; evaluated over a 30-day horizon.",
    }


def load_csv(path: str | Path) -> tuple[list[date], list[float]]:
    frame = pd.read_csv(path, parse_dates=["date"])
    y_col = "daily_human_page_views" if "daily_human_page_views" in frame.columns else "daily_page_views"
    frame = frame.dropna(subset=["date", y_col]).sort_values("date")
    return frame["date"].dt.date.tolist(), frame[y_col].astype(float).tolist()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compare Phase 3 time-series forecasting models.")
    parser.add_argument("csv", nargs="?", default=str(ROOT / "datasets" / "ChatGPT_daily_pageviews_2024-10-26_to_2026-10-25.csv"))
    parser.add_argument("--out", default="phase3_results.json")
    parser.add_argument("--include-prophet", action="store_true", help="Tune and score Prophet; slower on some Windows environments.")
    args = parser.parse_args()
    ds, ys = load_csv(args.csv)
    payload = evaluate_series(ys, ds, include_prophet=args.include_prophet)
    payload.update({"dataset": Path(args.csv).name, "start": str(ds[0]), "end": str(ds[-1])})
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"dataset": payload["dataset"], "range": f"{ds[0]} to {ds[-1]}", "models": payload["models"], "best_model": payload["best_model"], "attention_days": payload["attention_days"], "out": args.out}, indent=2))
