"""Step 1 - download the Truth Social archive and keep the 2025 posts.

Input : Hugging Face dataset Cameronk199/donald-trump-truth-social-posts,
        config `full_archive_posts` (pinned revision, see config.py)
Output: data/posts_2025.parquet  (one row per post, all post types)
"""
import re
import sys

import pandas as pd
import requests

import config as cfg

URL_RE = re.compile(r"https?://\S+")
RT_RE = re.compile(r"^\s*RT\s*:?\s*(@\w+\s*:?)?\s*", flags=re.I)


def download(repo: str, revision: str, path: str, dest):
    if dest.exists():
        print(f"[skip] {dest.name} already downloaded")
        return
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    print(f"[get ] {url}")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def clean_text(text: str) -> str:
    """Natural-language part of a post: drop URLs and the leading RT marker."""
    text = URL_RE.sub(" ", text or "")
    text = RT_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    raw_path = cfg.RAW / "full_archive.posts.v1.parquet"
    download(cfg.POSTS_REPO, cfg.POSTS_REVISION, cfg.POSTS_FILE, raw_path)

    df = pd.read_parquet(raw_path, columns=[
        "truth_id", "created_at_utc", "post_type", "content_text", "truth_url", "source_url"])
    df["created_at_utc"] = pd.to_datetime(df["created_at_utc"], utc=True)
    df["created_at_et"] = df["created_at_utc"].dt.tz_convert(cfg.MARKET_TZ)

    start = pd.Timestamp(cfg.STUDY_START, tz=cfg.MARKET_TZ)
    end = pd.Timestamp(cfg.STUDY_END, tz=cfg.MARKET_TZ)
    df = df[(df["created_at_et"] >= start) & (df["created_at_et"] < end)].copy()

    df["content_text"] = df["content_text"].fillna("")
    df["text_clean"] = df["content_text"].map(clean_text)
    # A post "has text" when at least one alphabetic word remains after removing
    # URLs and the RT marker.  Media-only and link-only posts are "no text".
    df["has_text"] = df["text_clean"].str.contains(r"[A-Za-z]{2,}", regex=True)
    df["raw_empty"] = df["content_text"].str.strip().eq("")

    df = df.sort_values(["created_at_utc", "truth_id"]).reset_index(drop=True)
    out = cfg.DATA / "posts_2025.parquet"
    df.to_parquet(out, index=False)

    print(f"posts in study period (ET {cfg.STUDY_START} .. {cfg.STUDY_END}): {len(df)}")
    print(df["post_type"].value_counts().to_string())
    print(f"with text: {int(df.has_text.sum())} | no text: {int((~df.has_text).sum())} "
          f"(empty: {int(df.raw_empty.sum())}, link/RT only: {int((~df.has_text & ~df.raw_empty).sum())})")
    print(f"saved -> {out}")


if __name__ == "__main__":
    sys.exit(main())
