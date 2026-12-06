"""Step 4 - TF-IDF + Linear SVM, one model per ticker and per n-gram setting.

Protocol (fixed before looking at the test set)
  * TF-IDF vocabulary and IDF weights are fitted on the training posts only.
  * For each n-gram setting, C is chosen on the validation set by Macro-F1.
  * The model that is scored on the test set is the one fitted on the training
    set with the chosen C (it is not refitted on train + validation).
  * Posts without text are never fed to the SVM: they receive the majority class
    of the training set (the same rule is applied to every method).

Input : data/posts_labeled_2025.parquet
Output: results/svm_grid.csv            validation scores for every (ticker, n-gram, C)
        results/svm_selected.csv        chosen C per (ticker, n-gram)
        results/svm_predictions.parquet predictions + decision scores (val and test)
        results/svm_top_features.csv    highest-weight terms per class
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

import config as cfg


def fit_predict(train, others, label_col, ngram, C):
    """Fit on text-bearing training posts; return vectorizer, model and a dict
    split -> (pred, scores) following the "no text -> majority" rule."""
    tr = train[train.has_text]
    vec = TfidfVectorizer(ngram_range=ngram, **cfg.TFIDF_KWARGS)
    Xtr = vec.fit_transform(tr.text_clean)
    clf = LinearSVC(C=C, **cfg.SVM_KWARGS).fit(Xtr, tr[label_col])
    majority = train[label_col].value_counts().idxmax()

    out = {}
    for name, d in others.items():
        pred = np.full(len(d), majority, dtype=object)
        scores = np.full((len(d), len(cfg.LABELS)), np.nan)
        m = d.has_text.values
        if m.any():
            X = vec.transform(d.text_clean[m])
            pred[m] = clf.predict(X)
            dec = clf.decision_function(X)
            # reorder columns to cfg.LABELS
            order = [list(clf.classes_).index(l) for l in cfg.LABELS]
            scores[m] = dec[:, order]
        out[name] = (pred, scores)
    return vec, clf, majority, out


def main():
    df = pd.read_parquet(cfg.DATA / "posts_labeled_2025.parquet")
    df = df[df.paired_all].reset_index(drop=True)
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))

    grid_rows, sel_rows, pred_frames, feat_rows = [], [], [], []
    for tk in cfg.TICKERS:
        y = f"{tk.lower()}_label"
        for ng_name, ng in cfg.NGRAM_SETTINGS.items():
            best = None
            for C in cfg.C_GRID:
                vec, clf, maj, out = fit_predict(train, {"val": val}, y, ng, C)
                pred = out["val"][0]
                row = dict(ticker=tk, ngram=ng_name, C=C, n_features=len(vec.vocabulary_),
                           val_accuracy=accuracy_score(val[y], pred),
                           val_macro_f1=f1_score(val[y], pred, average="macro", labels=cfg.LABELS))
                grid_rows.append(row)
                # ties -> smaller C (stronger regularisation)
                if best is None or row["val_macro_f1"] > best["val_macro_f1"] + 1e-12:
                    best = row
            C = best["C"]
            vec, clf, maj, out = fit_predict(train, {"val": val, "test": test}, y, ng, C)
            sel_rows.append(dict(ticker=tk, ngram=ng_name, C=C, n_features=len(vec.vocabulary_),
                                 train_majority=maj, val_macro_f1=best["val_macro_f1"],
                                 val_accuracy=best["val_accuracy"],
                                 n_train_text=int(train.has_text.sum())))
            for split, d in (("val", val), ("test", test)):
                pred, scores = out[split]
                f = pd.DataFrame({"truth_id": d.truth_id.values, "split": split, "ticker": tk,
                                  "ngram": ng_name, "pred": pred})
                for j, lab in enumerate(cfg.LABELS):
                    f[f"score_{lab}"] = scores[:, j]
                pred_frames.append(f)

            terms = np.array(vec.get_feature_names_out())
            for lab in cfg.LABELS:
                w = clf.coef_[list(clf.classes_).index(lab)]
                for rank, i in enumerate(np.argsort(-w)[:20], 1):
                    feat_rows.append(dict(ticker=tk, ngram=ng_name, label=lab, rank=rank,
                                          term=terms[i], weight=w[i]))
            print(f"{tk} {ng_name:15s} C={C:<6} features={len(vec.vocabulary_):6d} "
                  f"val Macro-F1={best['val_macro_f1']:.4f}")

    pd.DataFrame(grid_rows).to_csv(cfg.RESULTS / "svm_grid.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(cfg.RESULTS / "svm_selected.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_parquet(cfg.RESULTS / "svm_predictions.parquet", index=False)
    pd.DataFrame(feat_rows).to_csv(cfg.RESULTS / "svm_top_features.csv", index=False)


if __name__ == "__main__":
    main()
