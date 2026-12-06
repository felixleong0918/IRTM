"""Step 2 - download 1-minute SPY / QQQ bars.

Input : Hugging Face dataset mito0o852/OHLCV-1m (monthly parquet files that hold
        every US ticker, ~350 MB each).  Each file is filtered to SPY and QQQ and
        then deleted, so only a few MB stay on disk.
Output: data/prices_1min.parquet
        columns: timestamp (UTC, bar start), open, high, low, close, volume, ticker

Use --keep-raw to keep the monthly files in data/raw/.
"""
import argparse

import pandas as pd
import pyarrow.dataset as ds
import requests

import config as cfg


def download(url, dest):
    if dest.exists():
        return
    print(f"[get ] {url}")
    with requests.get(url, stream=True, timeout=1200) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
        tmp.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    out = cfg.DATA / "prices_1min.parquet"
    parts = []
    for month in cfg.PRICE_MONTHS:
        part_path = cfg.RAW / f"prices_{month}.parquet"       # filtered cache
        if not part_path.exists():
            raw = cfg.RAW / f"ohlcv_{month}.parquet"
            download(f"https://huggingface.co/datasets/{cfg.PRICES_REPO}/resolve/"
                     f"{cfg.PRICES_REVISION}/data/ohlcv_{month}.parquet", raw)
            tbl = ds.dataset(raw).to_table(filter=ds.field("ticker").isin(cfg.TICKERS))
            tbl.to_pandas().to_parquet(part_path, index=False)
            if not args.keep_raw:
                raw.unlink()
        df = pd.read_parquet(part_path)
        print(f"{month}: " + ", ".join(f"{t}={n}" for t, n in df.ticker.value_counts().items()))
        parts.append(df)

    px = pd.concat(parts, ignore_index=True)
    px["timestamp"] = pd.to_datetime(px["timestamp"], utc=True)
    px = (px.drop_duplicates(["ticker", "timestamp"])
            .sort_values(["ticker", "timestamp"]).reset_index(drop=True))
    px.to_parquet(out, index=False)
    print(f"saved {len(px)} bars -> {out}")
    print(px.groupby("ticker")["timestamp"].agg(["min", "max", "size"]).to_string())


if __name__ == "__main__":
    main()
