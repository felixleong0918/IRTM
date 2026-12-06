#!/usr/bin/env bash
# Run the whole pipeline from raw data to the PDF report.
# Usage:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")/src"

python3 01_fetch_posts.py            # Truth Social posts of 2025
python3 02_fetch_prices.py           # SPY / QQQ 1-minute bars (downloads ~5 GB, keeps ~10 MB)
python3 03_build_labels.py           # pairing + up / flat / down labels
python3 04_train_svm.py              # TF-IDF + Linear SVM (unigram vs unigram+bigram)
python3 05_finbert.py                # FinBERT baseline (about 5-20 min on CPU)
python3 06_evaluate.py               # metrics, tables, figures
python3 07_threshold_sensitivity.py  # robustness to the label thresholds
python3 08_check_prices.py || echo "price check skipped (Yahoo Finance not reachable)"
python3 09_build_report.py           # report/IRTM_Final_Report.pdf
