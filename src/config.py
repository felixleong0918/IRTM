"""Shared settings for the whole pipeline.

Every number that defines the experiment (study period, horizon, thresholds,
split dates, hyper-parameter grid) lives here so that it is fixed in one place
*before* any model sees the test set.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
for _d in (DATA, RAW, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data sources
# Hugging Face revisions are pinned so the experiment can be reproduced even
# though the posts archive is refreshed every week.
POSTS_REPO = "Cameronk199/donald-trump-truth-social-posts"
POSTS_REVISION = "4bbddc137928dc056a495c4af4ec1f9c609f04dc"
POSTS_FILE = "data/full_archive.posts.v1.parquet"          # config: full_archive_posts

PRICES_REPO = "mito0o852/OHLCV-1m"                          # 1-minute OHLCV bars
PRICES_REVISION = "776328445b7ac6e7815ef3a483e9c8ded1eb6d56"
# One month before / after the study year: posts on 1 Jan need the last close of
# 2024 and posts after the close of 31 Dec need the first open of 2026.
PRICE_MONTHS = ["2024-12"] + [f"2025-{m:02d}" for m in range(1, 13)] + ["2026-01"]

FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"

TICKERS = ["SPY", "QQQ"]

# ---------------------------------------------------------------- study design
MARKET_TZ = "America/New_York"
STUDY_START = "2025-01-01"      # inclusive, US Eastern time of the post
STUDY_END = "2026-01-01"        # exclusive

HORIZON_MIN = 30                # minutes after the post / after the next open
MAX_STALE_MIN = 5               # a reference price older than this -> "unpaired"

# Return thresholds for the three classes (set a priori, see README section 4.2).
#   r >  +theta -> up ;  r < -theta -> down ;  otherwise flat
THRESHOLDS = {
    "intraday": 0.0005,         # +-0.05 % over 30 minutes
    "offhours": 0.0015,         # +-0.15 % from last close to next open + 30 min
}
# Alternative thresholds used only for the sensitivity analysis (multipliers).
THRESHOLD_MULTIPLIERS = [0.5, 1.0, 2.0]

LABELS = ["down", "flat", "up"]            # fixed order used everywhere

# Chronological split by *trading day the return is realised on* (trade_date).
TRAIN_END = "2025-08-31"        # train:  trade_date <= 2025-08-31
VAL_END = "2025-10-31"          # val:    2025-09-01 .. 2025-10-31 ; test: after

# ---------------------------------------------------------------- model grid
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
NGRAM_SETTINGS = {"unigram": (1, 1), "unigram+bigram": (1, 2)}
TFIDF_KWARGS = dict(lowercase=True, sublinear_tf=True, min_df=2, max_df=0.9,
                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
SVM_KWARGS = dict(class_weight="balanced", max_iter=20000, random_state=0)

PRECISION_AT_K = [10, 20, 50, 100]
N_BOOTSTRAP = 2000
SEED = 0
