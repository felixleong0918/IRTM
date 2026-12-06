"""Step 8 (optional) - sanity-check the 1-minute bars against Yahoo Finance.

The minute bars come from a third-party Hugging Face dataset, so the two prices
the labels depend on most are compared with an independent source for every
trading day of the study period:
    * regular-session close  (our "price at 16:00" = close of the 15:59 bar)
    * regular-session open   (open of the 09:30 bar)
Yahoo daily bars are split-adjusted only when adjclose is requested; the raw
`close` / `open` fields used here are unadjusted trade prices.

Output: results/price_check_vs_yahoo.csv, one summary row per ticker printed.
Needs internet access to query1.finance.yahoo.com.
"""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import requests

import config as cfg


def yahoo_daily(ticker):
    p1 = int(pd.Timestamp("2024-12-01", tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2026-01-31", tz="UTC").timestamp())
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
                     params=dict(interval="1d", period1=p1, period2=p2),
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    idx = (pd.to_datetime(res["timestamp"], unit="s", utc=True)
             .tz_convert(cfg.MARKET_TZ).normalize().tz_localize(None))
    return pd.DataFrame({"yahoo_open": q["open"], "yahoo_close": q["close"]}, index=idx)


def main():
    px = pd.read_parquet(cfg.DATA / "prices_1min.parquet")
    sched = mcal.get_calendar("NYSE").schedule("2024-12-02", "2026-01-30")
    rows = []
    for tk in cfg.TICKERS:
        p = px[px.ticker == tk].set_index("timestamp").sort_index()
        y = yahoo_daily(tk)
        for day, s in sched.iterrows():
            o_bar = p.loc[p.index == s.market_open]
            c_bar = p.loc[p.index == s.market_close - pd.Timedelta(minutes=1)]
            if day not in y.index or o_bar.empty or c_bar.empty:
                rows.append(dict(ticker=tk, date=day.date(), missing=True))
                continue
            rows.append(dict(ticker=tk, date=day.date(), missing=False,
                             our_open=o_bar.open.iloc[0], yahoo_open=y.yahoo_open[day],
                             our_close=c_bar.close.iloc[0], yahoo_close=y.yahoo_close[day]))
    out = pd.DataFrame(rows)
    out["open_diff_bp"] = (out.our_open / out.yahoo_open - 1) * 1e4
    out["close_diff_bp"] = (out.our_close / out.yahoo_close - 1) * 1e4
    out.to_csv(cfg.RESULTS / "price_check_vs_yahoo.csv", index=False)
    for tk, d in out.groupby("ticker"):
        ok = d[~d.missing]
        print(f"{tk}: days={len(d)} missing={int(d.missing.sum())} | "
              f"close |diff| median={ok.close_diff_bp.abs().median():.2f} bp, "
              f"p99={ok.close_diff_bp.abs().quantile(.99):.2f} bp, max={ok.close_diff_bp.abs().max():.2f} bp | "
              f"open |diff| median={ok.open_diff_bp.abs().median():.2f} bp, "
              f"p99={ok.open_diff_bp.abs().quantile(.99):.2f} bp, max={ok.open_diff_bp.abs().max():.2f} bp")


if __name__ == "__main__":
    main()
