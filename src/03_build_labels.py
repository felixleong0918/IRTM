"""Step 3 - pair every post with SPY / QQQ prices and build the 3-class labels.

Price convention
    The archive gives post times to the minute and the bars are 1-minute bars
    stamped with their start time.  "Price at time T" is therefore the close of
    the last bar that *started before* T, i.e. the last trade strictly before T.
    If that bar is more than MAX_STALE_MIN minutes old the post is "unpaired".

Intraday post (NYSE regular session is open at the post minute t)
    r = price_at(t + 30 min) / price_at(t) - 1
    price_at(t) is the last price before the post, so nothing from the post
    minute itself leaks into the starting price.

Off-hours post (pre-market, after the close, weekends, holidays)
    r = price_at(next open + 30 min) / price_at(most recent close) - 1

Label    r > +theta -> up ;  r < -theta -> down ;  otherwise flat
         theta depends on the session type (config.THRESHOLDS).

trade_date  the trading day on which the return is realised
            (intraday: the session of the post; off-hours: the next session).
            The train / validation / test split is made on trade_date so that
            posts sharing the same return never straddle two splits.

Input : data/posts_2025.parquet, data/prices_1min.parquet
Output: data/posts_labeled_2025.parquet and .csv
        results/pairing_summary.csv, results/label_distribution.csv
"""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

import config as cfg

ONE_MIN = np.timedelta64(1, "m")


def price_at(bar_start: np.ndarray, bar_close: np.ndarray, when: np.ndarray):
    """Close of the last bar starting before `when` + its staleness in minutes."""
    idx = np.searchsorted(bar_start, when, side="left") - 1
    ok = idx >= 0
    price = np.full(len(when), np.nan)
    stale = np.full(len(when), np.inf)
    price[ok] = bar_close[idx[ok]]
    stale[ok] = (when[ok] - (bar_start[idx[ok]] + ONE_MIN)) / ONE_MIN
    return price, stale


def split_of(trade_date: pd.Series) -> pd.Series:
    d = pd.to_datetime(trade_date)
    out = pd.Series("test", index=trade_date.index)
    out[d <= pd.Timestamp(cfg.VAL_END)] = "val"
    out[d <= pd.Timestamp(cfg.TRAIN_END)] = "train"
    out[d.isna()] = "unpaired"
    return out


def label_of(ret: pd.Series, theta: pd.Series) -> pd.Series:
    lab = pd.Series("flat", index=ret.index, dtype=object)
    lab[ret > theta] = "up"
    lab[ret < -theta] = "down"
    lab[ret.isna()] = None
    return lab


def main():
    posts = pd.read_parquet(cfg.DATA / "posts_2025.parquet")
    px = pd.read_parquet(cfg.DATA / "prices_1min.parquet")

    # ---- NYSE sessions (handles holidays and 13:00 early closes) -------------
    sched = mcal.get_calendar("NYSE").schedule("2024-12-01", "2026-01-31")
    opens = sched["market_open"].dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]")
    closes = sched["market_close"].dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]")
    dates = sched.index.values.astype("datetime64[D]")

    t = posts["created_at_utc"].dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]")
    # last session whose open is <= t
    k = np.searchsorted(opens, t, side="right") - 1
    intraday = (k >= 0) & (t < closes[np.clip(k, 0, None)])

    prev_idx = np.where(intraday, k, k)            # session that opened last
    next_idx = k + 1                               # first session opening after t
    # off-hours posts before the first open of the calendar cannot happen here
    # because the calendar starts one month before the study period.

    start_time = np.where(intraday, t, closes[prev_idx])
    end_time = np.where(intraday, t + cfg.HORIZON_MIN * ONE_MIN,
                        opens[np.clip(next_idx, 0, len(opens) - 1)] + cfg.HORIZON_MIN * ONE_MIN)
    trade_date = np.where(intraday, dates[prev_idx], dates[np.clip(next_idx, 0, len(dates) - 1)])

    et = posts["created_at_et"]
    minutes = et.dt.hour * 60 + et.dt.minute
    is_session_day = pd.Series(et.dt.strftime("%Y-%m-%d").values).isin(
        pd.Series(dates).astype(str)).values
    sub = np.select(
        [intraday,
         is_session_day & (minutes.values < 9 * 60 + 30),
         is_session_day],
        ["intraday", "pre-market", "after-close"], default="weekend/holiday")

    out = posts.copy()
    out["session"] = np.where(intraday, "intraday", "offhours")
    out["session_detail"] = sub
    out["trade_date"] = pd.to_datetime(trade_date)
    out["ret_start_utc"] = pd.to_datetime(start_time, utc=True)
    out["ret_end_utc"] = pd.to_datetime(end_time, utc=True)
    theta = out["session"].map(cfg.THRESHOLDS)

    for tk in cfg.TICKERS:
        p = px[px.ticker == tk].sort_values("timestamp")
        bs = p["timestamp"].dt.tz_localize(None).values.astype("datetime64[ns]")
        bc = p["close"].values
        p0, s0 = price_at(bs, bc, start_time.astype("datetime64[ns]"))
        p1, s1 = price_at(bs, bc, end_time.astype("datetime64[ns]"))
        paired = (s0 <= cfg.MAX_STALE_MIN) & (s1 <= cfg.MAX_STALE_MIN)
        ret = pd.Series(np.where(paired, p1 / p0 - 1.0, np.nan), index=out.index)
        low = tk.lower()
        out[f"{low}_p0"] = np.where(paired, p0, np.nan)
        out[f"{low}_p1"] = np.where(paired, p1, np.nan)
        out[f"{low}_ret"] = ret
        out[f"{low}_label"] = label_of(ret, theta)
        out[f"{low}_paired"] = paired

    out["paired_all"] = out[[f"{t.lower()}_paired" for t in cfg.TICKERS]].all(axis=1)
    out["split"] = split_of(out["trade_date"].where(out["paired_all"]))

    cols = ["truth_id", "created_at_utc", "created_at_et", "post_type", "content_text",
            "text_clean", "has_text", "raw_empty", "session", "session_detail", "trade_date",
            "ret_start_utc", "ret_end_utc", "split", "paired_all"]
    for tk in cfg.TICKERS:
        low = tk.lower()
        cols += [f"{low}_p0", f"{low}_p1", f"{low}_ret", f"{low}_label", f"{low}_paired"]
    cols += ["truth_url", "source_url"]
    out = out[cols]
    out.to_parquet(cfg.DATA / "posts_labeled_2025.parquet", index=False)
    csv = out.copy()
    for c in ("created_at_utc", "created_at_et", "ret_start_utc", "ret_end_utc"):
        csv[c] = csv[c].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    csv["trade_date"] = csv["trade_date"].dt.strftime("%Y-%m-%d")
    csv.to_csv(cfg.DATA / "posts_labeled_2025.csv", index=False, encoding="utf-8-sig")

    # ---- summaries -----------------------------------------------------------
    summ = (out.groupby(["session", "session_detail"])
               .agg(posts=("truth_id", "size"),
                    with_text=("has_text", "sum"),
                    spy_unpaired=("spy_paired", lambda s: int((~s).sum())),
                    qqq_unpaired=("qqq_paired", lambda s: int((~s).sum())))
               .reset_index())
    summ.to_csv(cfg.RESULTS / "pairing_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"total posts {len(out)} | unpaired (either ticker) {int((~out.paired_all).sum())}")

    rows = []
    ok = out[out.paired_all]
    for tk in cfg.TICKERS:
        low = tk.lower()
        for split in ["train", "val", "test", "all"]:
            for sess in ["all", "intraday", "offhours"]:
                d = ok if split == "all" else ok[ok.split == split]
                d = d if sess == "all" else d[d.session == sess]
                vc = d[f"{low}_label"].value_counts()
                rows.append(dict(ticker=tk, split=split, session=sess, posts=len(d),
                                 trading_days=d.trade_date.nunique(),
                                 **{l: int(vc.get(l, 0)) for l in cfg.LABELS}))
    dist = pd.DataFrame(rows)
    dist.to_csv(cfg.RESULTS / "label_distribution.csv", index=False)
    print(dist[dist.session == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
