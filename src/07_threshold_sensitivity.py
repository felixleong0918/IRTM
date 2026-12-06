"""Step 7 - does the conclusion depend on the up / flat / down thresholds?

The whole SVM procedure (fit on train, choose C on validation, score on test) is
repeated with both thresholds multiplied by 0.5, 1 and 2.  FinBERT and the
majority baseline are re-scored against the re-labelled test set.

Input : data/posts_labeled_2025.parquet, data/finbert_scores.parquet
Output: results/threshold_sensitivity.csv
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

import config as cfg

svm = importlib.import_module("04_train_svm")
FINBERT_MAP = {"positive": "up", "negative": "down", "neutral": "flat"}


def main():
    base = pd.read_parquet(cfg.DATA / "posts_labeled_2025.parquet")
    base = base[base.paired_all].reset_index(drop=True)
    fb = pd.read_parquet(cfg.DATA / "finbert_scores.parquet").set_index("truth_id")
    fb_pred = fb[["p_positive", "p_negative", "p_neutral"]].idxmax(axis=1).str.replace("p_", "").map(FINBERT_MAP)

    rows = []
    for mult in cfg.THRESHOLD_MULTIPLIERS:
        df = base.copy()
        theta = df.session.map(cfg.THRESHOLDS) * mult
        for tk in cfg.TICKERS:
            y = f"{tk.lower()}_label"
            r = df[f"{tk.lower()}_ret"]
            df[y] = np.select([r > theta, r < -theta], ["up", "down"], "flat")
            train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
            majority = train[y].value_counts().idxmax()
            preds = {"Majority": np.full(len(test), majority, dtype=object),
                     "FinBERT": np.where(test.has_text, test.truth_id.map(fb_pred), majority)}
            chosen = {}
            for ng_name, ng in cfg.NGRAM_SETTINGS.items():
                best_c, best_f = None, -1
                for C in cfg.C_GRID:
                    out = svm.fit_predict(train, {"val": val}, y, ng, C)[3]
                    f = f1_score(val[y], out["val"][0], average="macro", labels=cfg.LABELS)
                    if f > best_f + 1e-12:
                        best_c, best_f = C, f
                name = "SVM unigram" if ng_name == "unigram" else "SVM uni+bigram"
                preds[name] = svm.fit_predict(train, {"test": test}, y, ng, best_c)[3]["test"][0]
                chosen[name] = best_c
            share = test[y].value_counts(normalize=True).reindex(cfg.LABELS).fillna(0)
            for m, p in preds.items():
                rows.append(dict(
                    threshold_multiplier=mult,
                    theta_intraday=cfg.THRESHOLDS["intraday"] * mult,
                    theta_offhours=cfg.THRESHOLDS["offhours"] * mult,
                    ticker=tk, method=m, C=chosen.get(m), n_posts=len(test),
                    test_share_down=share["down"], test_share_flat=share["flat"], test_share_up=share["up"],
                    accuracy=accuracy_score(test[y], p),
                    macro_f1=f1_score(test[y], p, average="macro", labels=cfg.LABELS),
                    kappa=cohen_kappa_score(test[y], p, labels=cfg.LABELS)))
    out = pd.DataFrame(rows)
    out.to_csv(cfg.RESULTS / "threshold_sensitivity.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
