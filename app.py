from flask import Flask, jsonify, request
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)

def safe_round(x, digits=4):
    try:
        return round(float(x), digits)
    except Exception:
        return x

# 1) Company Information Endpoint
@app.route("/company-info/<symbol>", methods=["GET"])
def company_info(symbol):
    symbol = symbol.upper().strip()
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
    except Exception as e:
        return jsonify({"error": "Failed to fetch data from yfinance", "detail": str(e)}), 502

    if not info:
        return jsonify({"error": "No data found for symbol"}), 404

    extracted = {
        "longName": info.get("longName") or info.get("shortName"),
        "symbol": info.get("symbol", symbol),
        "industry": info.get("industry"),
        "sector": info.get("sector"),
        "website": info.get("website"),
        "longBusinessSummary": info.get("longBusinessSummary"),
        "country": info.get("country"),
        "fullTimeEmployees": info.get("fullTimeEmployees"),
        "marketCap": info.get("marketCap"),
        "currency": info.get("currency"),
    }

    return jsonify({"symbol": symbol, "data": extracted})

# 2) Stock Market Data Endpoint
@app.route("/stock-data/<symbol>", methods=["GET"])
def stock_data(symbol):
    symbol = symbol.upper().strip()
    interval = request.args.get("interval", "1d")

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1d", interval=interval)
        if hist.empty:
            return jsonify({"error": "No market data found"}), 404

        last_row = hist.iloc[-1].to_dict()
        prev_close = ticker.info.get("previousClose")
        last_price = last_row.get("Close")
        change = last_price - prev_close if prev_close else None
        pct_change = (change / prev_close * 100) if change else None

        return jsonify({
            "symbol": symbol,
            "price": safe_round(last_price, 2),
            "previousClose": safe_round(prev_close, 2),
            "change": safe_round(change, 2),
            "pct_change": safe_round(pct_change, 2),
        })
    except Exception as e:
        return jsonify({"error": "Failed to fetch stock data", "detail": str(e)}), 502

# 3) Historical Market Data Endpoint
@app.route("/historical-data", methods=["POST"])
def historical_data():
    payload = request.get_json(force=True, silent=True)
    if not payload:
        return jsonify({"error": "Expected JSON payload"}), 400

    symbol = payload.get("symbol")
    start = payload.get("start")
    end = payload.get("end")
    interval = payload.get("interval", "1d")

    if not symbol:
        return jsonify({"error": "Missing 'symbol'"}), 400

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(start=start, end=end, interval=interval)
        if hist.empty:
            return jsonify({"error": "No historical data"}), 404

        hist_reset = hist.reset_index()
        hist_reset["date"] = hist_reset["Date"].astype(str)
        cols = ["date", "Open", "High", "Low", "Close", "Volume"]
        result = hist_reset[cols].to_dict(orient="records")

        return jsonify({"symbol": symbol, "interval": interval, "rows": result, "count": len(result)})
    except Exception as e:
        return jsonify({"error": "Failed to fetch historical data", "detail": str(e)}), 502

# 4) Analytical Insights Endpoint
@app.route("/analytical-insights", methods=["POST"])
def analytical_insights():
    payload = request.get_json(force=True, silent=True)
    if not payload:
        return jsonify({"error": "Expected JSON payload"}), 400

    symbol = payload.get("symbol")
    start = payload.get("start")
    end = payload.get("end")
    interval = payload.get("interval", "1d")

    if not symbol:
        return jsonify({"error": "Missing 'symbol'"}), 400

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(start=start, end=end, interval=interval)
        if hist.empty:
            return jsonify({"error": "No historical data"}), 404

        close = hist["Close"].dropna()
        if len(close) < 2:
            return jsonify({"error": "Not enough data"}), 400

        returns = close.pct_change().dropna()
        avg_daily_return = returns.mean()
        annualized_volatility = returns.std() * np.sqrt(252)

        start_price, end_price = close.iloc[0], close.iloc[-1]
        years = (close.index[-1] - close.index[0]).days / 365.25
        cagr = (end_price / start_price) ** (1 / years) - 1 if years > 0 else None

        roll_max = close.cummax()
        drawdown = (close - roll_max) / roll_max
        max_drawdown = drawdown.min()

        return jsonify({
            "symbol": symbol,
            "avg_daily_return": safe_round(avg_daily_return, 6),
            "annualized_volatility": safe_round(annualized_volatility, 6),
            "cagr": safe_round(cagr, 6),
            "max_drawdown": safe_round(max_drawdown, 6),
        })
    except Exception as e:
        return jsonify({"error": "Failed to compute insights", "detail": str(e)}), 502

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": datetime.utcnow().isoformat()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
