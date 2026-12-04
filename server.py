from __future__ import annotations

import json
import math
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import threading
import webbrowser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT = "TheCollectiveMind/2.0 (CSET369 student project)"


def fetch(url: str, timeout: int = 18) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def articles(query: str) -> tuple[str, str]:
    params = urllib.parse.urlencode({"action": "query", "list": "search", "srlimit": "1", "format": "json", "utf8": "1", "srsearch": query})
    payload = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + params))
    hits = payload.get("query", {}).get("search", [])
    if not hits:
        raise ValueError("No matching English Wikipedia article was found. Try a more specific topic.")
    title = hits[0]["title"]
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="_")
    return title, "https://en.wikipedia.org/wiki/" + slug


def get_series(title: str) -> tuple[list[dict], int, int]:
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=729)
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="_")
    values = {}
    cursor = start
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=364))
        url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/{slug}/daily/{cursor:%Y%m%d}00/{chunk_end:%Y%m%d}00"
        try:
            result = json.loads(fetch(url, timeout=22))
            for item in result.get("items", []):
                try:
                    day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date()
                    values[day.isoformat()] = int(item.get("views") or 0)
                except (ValueError, TypeError, KeyError):
                    continue
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
        cursor = chunk_end + timedelta(days=1)
    if not values:
        raise ValueError(f"Wikimedia has no usable daily history for “{title}”.")
    dates, cursor = [], start
    while cursor <= end:
        dates.append(cursor.isoformat())
        cursor += timedelta(days=1)
    points = [{"date": d, "value": values.get(d)} for d in dates]
    return points, len(values), len(dates)


def fill_missing(points: list[dict]) -> list[float]:
    vals = [p["value"] for p in points]
    known = [i for i, v in enumerate(vals) if v is not None]
    if not known:
        return []
    out = [0.0] * len(vals)
    for i, v in enumerate(vals):
        if v is not None:
            out[i] = float(v)
            continue
        left = max((j for j in known if j < i), default=known[0])
        right = min((j for j in known if j > i), default=known[-1])
        if left == right:
            out[i] = float(vals[left])
        else:
            out[i] = float(vals[left]) + (float(vals[right]) - float(vals[left])) * (i - left) / (right - left)
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def variance(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def fit_ar1(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 3:
        return 0.0, mean(xs)
    prev, curr = xs[:-1], xs[1:]
    mp, mc = mean(prev), mean(curr)
    den = sum((x - mp) ** 2 for x in prev) or 1.0
    phi = max(-0.98, min(0.98, sum((x - mp) * (y - mc) for x, y in zip(prev, curr)) / den))
    return phi, mc - phi * mp


def forecast_arima(train: list[float], n: int) -> list[float]:
    diffs = [train[i] - train[i - 1] for i in range(1, len(train))]
    phi, intercept = fit_ar1(diffs[-400:])
    last = train[-1]
    d = diffs[-1] if diffs else 0.0
    out = []
    for _ in range(n):
        d = intercept + phi * d
        last = max(0.0, last + d)
        out.append(last)
    return out


def forecast_sarima(train: list[float], n: int, season: int = 7) -> list[float]:
    sd = [train[i] - train[i - season] for i in range(season, len(train))]
    phi, intercept = fit_ar1(sd[-400:])
    out = []
    for h in range(n):
        base = out[h - season] if h >= season else train[len(train) - season + h]
        previous = (out[h - 1] - (out[h - 1 - season] if h - 1 >= season else train[len(train) - season + h - 1])) if h > 0 else (train[-1] - train[-1 - season])
        change = intercept + phi * previous
        out.append(max(0.0, base + change))
    return out


def forecast_hw(train: list[float], n: int, season: int = 7) -> list[float]:
    if len(train) < season * 2:
        return forecast_arima(train, n)
    alpha, beta, gamma = 0.35, 0.08, 0.18
    level = mean(train[:season])
    trend = (mean(train[season:2 * season]) - level) / season
    seasonal = [train[i] - level for i in range(season)]
    for t in range(season, len(train)):
        old = level
        s = seasonal[t % season]
        level = alpha * (train[t] - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - old) + (1 - beta) * trend
        seasonal[t % season] = gamma * (train[t] - level) + (1 - gamma) * s
    return [max(0.0, level + (h + 1) * trend + seasonal[(len(train) + h) % season]) for h in range(n)]


def score(actual: list[float], predicted: list[float]) -> dict:
    pairs = [(a, p) for a, p in zip(actual, predicted) if math.isfinite(a) and math.isfinite(p)]
    if not pairs:
        return {"mae": None, "rmse": None, "mape": None}
    errors = [a - p for a, p in pairs]
    nonzero = [(a, p) for a, p in pairs if a != 0]
    return {
        "mae": round(mean([abs(e) for e in errors]), 2),
        "rmse": round(math.sqrt(mean([e * e for e in errors])), 2),
        "mape": round(mean([abs((a - p) / a) for a, p in nonzero]) * 100, 2) if nonzero else None,
    }


def stationarity_screen(values: list[float]) -> dict:
    half = len(values) // 2
    a, b = values[:half], values[half:]
    m1, m2 = mean(a), mean(b)
    sd1, sd2 = math.sqrt(variance(a)), math.sqrt(variance(b))
    shift = abs(m2 - m1) / max(1.0, abs(m1))
    spread = abs(sd2 - sd1) / max(1.0, sd1)
    status = "Looks broadly stable in this simple screen" if shift < 0.25 and spread < 0.5 else "Mean or spread changes across the period; differencing may help"
    result = {"firstHalfMean": round(m1, 2), "secondHalfMean": round(m2, 2), "firstHalfSd": round(sd1, 2), "secondHalfSd": round(sd2, 2), "status": status, "note": "Descriptive stationarity screen. This is not an ADF or KPSS hypothesis test."}
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
        adf = adfuller(values, maxlag=7, regression="c", autolag="AIC")
        kp = kpss(values, regression="c", nlags="auto")
        result["formal"] = {
            "adfStatistic": round(float(adf[0]), 4), "adfP": round(float(adf[1]), 4),
            "adfConclusion": "Reject unit-root evidence at 5%" if adf[1] < 0.05 else "Do not reject unit-root evidence at 5%",
            "kpssStatistic": round(float(kp[0]), 4), "kpssP": round(float(kp[1]), 4),
            "kpssConclusion": "Evidence against stationarity at 5%" if kp[1] < 0.05 else "Do not reject stationarity at 5%",
        }
        result["note"] = "ADF and KPSS are complementary tests with different null hypotheses. Interpret both alongside the plot."
    except ImportError:
        result["formal"] = None
    except Exception as exc:
        result["formal"] = {"error": str(exc)}
    return result


def analyze(query: str) -> dict:
    title, article_url = articles(query)
    points, returned, total = get_series(title)
    values = fill_missing(points)
    if len(values) < 500 or returned < 500:
        raise ValueError(f"Only {returned} daily observations were available. The synopsis requires at least 500; choose another article.")
    from phase3_models import evaluate_series
    dates = [datetime.strptime(p["date"], "%Y-%m-%d").date() for p in points]
    evaluation = evaluate_series(values, dates, include_prophet=False)
    models = evaluation["models"]
    best_name = evaluation["best_model"]
    future = evaluation["forecast30"].get(best_name, [])
    target = max(values[-30:]) * 0.2
    duration_days = 0 if values[-1] <= target else next((i + 1 for i, x in enumerate(future) if x <= target), None)
    observed = [p["value"] for p in points if p["value"] is not None]
    bins = [0] * 8
    vmax = max(observed) or 1
    for x in observed:
        bins[min(7, int(x / vmax * 8))] += 1
    sample = points[:8]
    observed_points = [p for p in points if p["value"] is not None]
    last30 = mean(values[-30:])
    previous30 = mean(values[-60:-30]) if len(values) >= 60 else None
    recent_change = ((last30 - previous30) / previous30 * 100) if previous30 else None
    peak_index = max(range(len(observed_points)), key=lambda i: observed_points[i]["value"])
    return {
        "topic": query, "mode": "live", "matchedPage": title, "matchedPageUrl": article_url,
        "sourceUrl": "https://wikimedia.org/api/rest_v1/metrics/pageviews/",
        "start": points[0]["date"], "end": points[-1]["date"], "points": points,
        "profile": {"rows": returned, "calendarDays": total, "missing": total-returned, "mean": round(mean(observed), 2), "min": min(observed), "max": max(observed), "maxDate": observed_points[peak_index]["date"], "recent30Mean": round(last30, 2), "recent30ChangePct": round(recent_change, 2) if recent_change is not None else None, "unit": "daily human page views"},
        "sample": sample, "histogram": bins, "stationarity": stationarity_screen(values),
        "models": models, "bestModel": best_name, "forecast30": future,
        "attentionThreshold": round(target, 2), "attentionDays": duration_days,
        "split": {"initialFit": evaluation["initial_fit"], "finalTrain": evaluation["train"], "validation": evaluation["validation"], "test": evaluation["test"], "method": evaluation["split"]},
        "tunedParameters": {model["name"]: model.get("tuned_parameters") for model in models if model.get("tuned_parameters")},
        "prophetStatus": "Prophet code is included for standalone evaluation. It is not scored in the live dashboard because its Stan fit did not finish within this environment's runtime window.",
        "news": news_for(query),
        "note": "Real public page-view data for one matched English Wikipedia article. News headlines provide context only. Model settings are selected on the validation segment, then scored on the untouched final holdout. Scores describe this historical split, not a guarantee of future accuracy. Missing dates are linearly interpolated for model fitting and counted separately in the dataset profile."
    }

def news_for(query: str) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    try:
        root = ET.fromstring(urllib.request.urlopen("https://news.google.com/rss/search?" + params, timeout=8).read())
        return [{"title": (i.findtext("title") or "").strip(), "link": (i.findtext("link") or "").strip(), "source": (i.findtext("source") or "Google News").strip()} for i in root.findall(".//item")[:4]]
    except Exception:
        return []


class Handler(BaseHTTPRequestHandler):
    def send(self, body: bytes, kind: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/api/analyze":
            q = urllib.parse.parse_qs(parsed.query).get("q", [""])[0].strip()[:100]
            try:
                if len(q) < 2: raise ValueError("Enter a topic with at least two characters.")
                data = analyze(q)
                self.send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            except Exception as exc:
                self.send(json.dumps({"error": str(exc), "canDemo": False}).encode(), "application/json; charset=utf-8", 502)
            return
        path = urllib.parse.unquote(parsed.path)
        if path == "/": path = "/index.html"
        target = (ROOT / path.lstrip("/")).resolve()
        try: target.relative_to(ROOT)
        except ValueError:
            self.send(b"Not found", "text/plain", 404); return
        if not target.is_file():
            self.send(b"Not found", "text/plain", 404); return
        kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if kind.startswith(("text/", "application/javascript")): kind += "; charset=utf-8"
        self.send(target.read_bytes(), kind)

    def log_message(self, fmt, *args):
        print(fmt % args)


if __name__ == "__main__":
    requested = int(os.environ.get("PORT", "4173"))
    server = None
    for port in range(requested, requested + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler); break
        except OSError: continue
    if server is None:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except OSError as exc:
            raise SystemExit("Windows blocked local web access. Allow Python through Windows Security, then double-click start-website.bat again.") from exc
    port = server.server_address[1]
    print(f"The Collective Mind is running at http://localhost:{port}")
    print("Press Ctrl+C to stop.")
    threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    server.serve_forever()
