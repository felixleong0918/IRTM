"""Step 6 - evaluate the three methods on the same test posts.

Methods (all scored on the identical set of test posts)
    Majority         always the most frequent class of the training set
    FinBERT          positive -> up, negative -> down, neutral -> flat
    SVM unigram      TF-IDF (1-gram)  + Linear SVM
    SVM uni+bigram   TF-IDF (1+2-gram) + Linear SVM
Posts without text receive the training-set majority class in every method.

Outputs (results/)
    metrics.csv               Accuracy, Macro-F1, Cohen's kappa, per-class P/R/F1,
                              day-clustered bootstrap 95 % CIs, by ticker x method x subset
    confusion_matrices.csv    3x3 counts
    pr_average_precision.csv  one-vs-rest average precision for "up" and "down"
    precision_at_k.csv        precision of the k most confident "up"/"down" calls
    kappa_between_methods.csv agreement between methods
    kl_label_shift.csv        KL(label distribution of split || training set)
    kl_prediction.csv         KL(true test labels || predicted labels)
    kl_vocabulary.csv         unigram-distribution KL: up vs down, test vs train (+ null)
    figures/*.png
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (average_precision_score, cohen_kappa_score,
                             confusion_matrix, precision_recall_curve)

import config as cfg

L = cfg.LABELS
METHODS = ["Majority", "FinBERT", "SVM unigram", "SVM uni+bigram"]
SCORED = ["FinBERT", "SVM unigram", "SVM uni+bigram"]       # methods with a ranking score
SUBSETS = ["all", "intraday", "offhours", "has_text"]
BOOT_KEYS = ["accuracy", "macro_f1", "kappa"]
FINBERT_MAP = {"positive": "up", "negative": "down", "neutral": "flat"}
rng = np.random.default_rng(cfg.SEED)


# ------------------------------------------------------------------ assembling
def load_frames():
    df = pd.read_parquet(cfg.DATA / "posts_labeled_2025.parquet")
    df = df[df.paired_all].reset_index(drop=True)
    fb = pd.read_parquet(cfg.DATA / "finbert_scores.parquet")
    sv = pd.read_parquet(cfg.RESULTS / "svm_predictions.parquet")
    df = df.merge(fb, on="truth_id", how="left")
    fb_cols = ["p_positive", "p_negative", "p_neutral"]
    assert df.loc[df.has_text, fb_cols].notna().all().all(), "FinBERT scores missing"

    frames = {}
    for tk in cfg.TICKERS:
        y = f"{tk.lower()}_label"
        majority = df.loc[df.split == "train", y].value_counts().idxmax()
        d = df[df.split.isin(["val", "test"])].copy()
        d["y"] = d[y]
        d["pred_Majority"] = majority
        # posts without text have no FinBERT score (NaN) -> majority class
        fb_pred = d[fb_cols].fillna(-1.0).idxmax(axis=1).str.replace("p_", "").map(FINBERT_MAP)
        d["pred_FinBERT"] = np.where(d.has_text, fb_pred, majority)
        d["score_FinBERT_up"], d["score_FinBERT_down"], d["score_FinBERT_flat"] = \
            d.p_positive, d.p_negative, d.p_neutral
        for ng, name in (("unigram", "SVM unigram"), ("unigram+bigram", "SVM uni+bigram")):
            s = sv[(sv.ticker == tk) & (sv.ngram == ng)].set_index("truth_id")
            d[f"pred_{name}"] = d.truth_id.map(s.pred)
            for lab in L:
                d[f"score_{name}_{lab}"] = d.truth_id.map(s[f"score_{lab}"])
        assert d[[f"pred_{m}" for m in METHODS]].notna().all().all()
        d.attrs["train_prior"] = (df.loc[df.split == "train", y].value_counts(normalize=True)
                                    .reindex(L).values)
        frames[tk] = (d, majority)
    return df, frames


def subset(d, name):
    if name == "all":
        return d
    if name == "has_text":
        return d[d.has_text]
    return d[d.session == name]


# ------------------------------------------------------------------ metrics
def stats_from_cm(cm):
    """cm[true, pred] with rows/cols ordered as cfg.LABELS."""
    cm = cm.astype(float)
    n = cm.sum()
    tp = np.diag(cm)
    pred_n, true_n = cm.sum(0), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_n > 0, tp / pred_n, 0.0)
        rec = np.where(true_n > 0, tp / true_n, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    acc = tp.sum() / n
    pe = (pred_n * true_n).sum() / n ** 2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    return dict(accuracy=acc, macro_f1=f1.mean(), kappa=kappa, precision=prec, recall=rec, f1=f1)


def day_cms(d, method):
    """One confusion matrix per trading day -> array (days, 3, 3)."""
    code = {l: i for i, l in enumerate(L)}
    days, inv = np.unique(d.trade_date.values, return_inverse=True)
    out = np.zeros((len(days), 3, 3))
    np.add.at(out, (inv, d.y.map(code).values, d[f"pred_{method}"].map(code).values), 1)
    return out


def bootstrap(d):
    """Day-clustered bootstrap: resample trading days with replacement.

    Posts that share a trading day often share the very same return, so posts
    are not independent observations; resampling whole days keeps that
    dependence inside each bootstrap replicate.
    """
    cms = {m: day_cms(d, m) for m in METHODS}
    n_days = next(iter(cms.values())).shape[0]
    draws = rng.integers(0, n_days, size=(cfg.N_BOOTSTRAP, n_days))
    res = {m: {k: [] for k in BOOT_KEYS} for m in METHODS}
    for b in range(cfg.N_BOOTSTRAP):
        for m in METHODS:
            s = stats_from_cm(cms[m][draws[b]].sum(0))
            for k in BOOT_KEYS:
                res[m][k].append(s[k])
    return {m: {k: np.array(v) for k, v in r.items()} for m, r in res.items()}, n_days


def metric_tables(frames):
    rows, cm_rows = [], []
    for tk, (dfull, majority) in frames.items():
        for split in ("test", "val"):
            for sub in SUBSETS:
                d = subset(dfull[dfull.split == split], sub)
                boot, n_days = bootstrap(d) if split == "test" else (None, d.trade_date.nunique())
                for m in METHODS:
                    cm = confusion_matrix(d.y, d[f"pred_{m}"], labels=L)
                    s = stats_from_cm(cm)
                    row = dict(ticker=tk, split=split, subset=sub, method=m, n_posts=len(d),
                               n_trading_days=n_days, accuracy=s["accuracy"],
                               macro_f1=s["macro_f1"], kappa=s["kappa"])
                    for i, lab in enumerate(L):
                        row[f"precision_{lab}"] = s["precision"][i]
                        row[f"recall_{lab}"] = s["recall"][i]
                        row[f"f1_{lab}"] = s["f1"][i]
                    if boot is not None:
                        for k in BOOT_KEYS:
                            lo, hi = np.percentile(boot[m][k], [2.5, 97.5])
                            row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = lo, hi
                            diff = boot[m][k] - boot["Majority"][k]
                            lo, hi = np.percentile(diff, [2.5, 97.5])
                            row[f"{k}_minus_majority"] = s[k] - stats_from_cm(
                                confusion_matrix(d.y, d["pred_Majority"], labels=L))[k]
                            row[f"{k}_diff_ci_lo"], row[f"{k}_diff_ci_hi"] = lo, hi
                    rows.append(row)
                    if split == "test":
                        for i, t in enumerate(L):
                            for j, p in enumerate(L):
                                cm_rows.append(dict(ticker=tk, subset=sub, method=m,
                                                    true=t, pred=p, count=int(cm[i, j])))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(cfg.RESULTS / "metrics.csv", index=False)
    random_reference(frames)
    pd.DataFrame(cm_rows).to_csv(cfg.RESULTS / "confusion_matrices.csv", index=False)
    return metrics


def random_reference(frames, n_rep=2000):
    """Reference point, not a competing method: labels drawn at random.

    "train prior" draws each prediction from the training label distribution,
    "uniform" draws the three classes with equal probability.  The mean over
    n_rep repetitions shows what a text-blind guesser scores on each subset.
    """
    code = {l: i for i, l in enumerate(L)}
    rows = []
    for tk, (dfull, _) in frames.items():
        prior = dfull.attrs["train_prior"]
        for sub in SUBSETS:
            d = subset(dfull[dfull.split == "test"], sub)
            y = d.y.map(code).values
            for name, p in (("Random (train prior)", prior), ("Random (uniform)", np.full(3, 1 / 3))):
                acc, f1 = [], []
                for _ in range(n_rep):
                    pred = rng.choice(3, size=len(y), p=p)
                    cm = np.zeros((3, 3))
                    np.add.at(cm, (y, pred), 1)
                    s = stats_from_cm(cm)
                    acc.append(s["accuracy"])
                    f1.append(s["macro_f1"])
                rows.append(dict(ticker=tk, subset=sub, reference=name, n_posts=len(d),
                                 accuracy=np.mean(acc), macro_f1=np.mean(f1)))
    pd.DataFrame(rows).to_csv(cfg.RESULTS / "random_reference.csv", index=False)


# ------------------------------------------------------------------ ranking metrics
def ranking_tables(frames):
    """PR curves and precision@k on the test posts that have text.

    Only text-bearing posts get a model score, so ranking metrics are computed
    on that subset.  "up" and "down" are each treated as a one-vs-rest problem.
    """
    ap_rows, pk_rows, curves = [], [], {}
    for tk, (dfull, _) in frames.items():
        d = dfull[(dfull.split == "test") & dfull.has_text]
        for target in ("up", "down"):
            ytrue = (d.y == target).values.astype(int)
            prevalence = ytrue.mean()
            for m in SCORED:
                score = d[f"score_{m}_{target}"].values
                p, r, _ = precision_recall_curve(ytrue, score)
                curves[(tk, target, m)] = (r, p)
                ap_rows.append(dict(ticker=tk, target=target, method=m, n_posts=len(d),
                                    prevalence=prevalence,
                                    average_precision=average_precision_score(ytrue, score)))
                order = np.argsort(-score, kind="stable")
                for k in cfg.PRECISION_AT_K:
                    top = order[:k]
                    pk_rows.append(dict(ticker=tk, target=target, method=m, k=k,
                                        precision_at_k=ytrue[top].mean(), prevalence=prevalence,
                                        distinct_trading_days=d.trade_date.iloc[top].nunique()))
            curves[(tk, target, "prevalence")] = prevalence
    pd.DataFrame(ap_rows).to_csv(cfg.RESULTS / "pr_average_precision.csv", index=False)
    pd.DataFrame(pk_rows).to_csv(cfg.RESULTS / "precision_at_k.csv", index=False)
    return curves


def kappa_between(frames):
    rows = []
    for tk, (dfull, _) in frames.items():
        d = dfull[(dfull.split == "test") & dfull.has_text]
        for i, a in enumerate(SCORED):
            for b in SCORED[i + 1:]:
                pa, pb = d[f"pred_{a}"], d[f"pred_{b}"]
                # kappa is undefined (NaN) when both methods output one and the same class
                constant = pa.nunique() == 1 and pb.nunique() == 1
                rows.append(dict(ticker=tk, method_a=a, method_b=b, n_posts=len(d),
                                 kappa=np.nan if constant else cohen_kappa_score(pa, pb, labels=L),
                                 raw_agreement=(pa == pb).mean(),
                                 classes_predicted_a=pa.nunique(), classes_predicted_b=pb.nunique()))
    pd.DataFrame(rows).to_csv(cfg.RESULTS / "kappa_between_methods.csv", index=False)


# ------------------------------------------------------------------ KL divergence
def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * np.log2(p[m] / q[m])))          # bits


def dist(labels, alpha=0.5):
    c = np.array([(np.asarray(labels) == l).sum() for l in L], float) + alpha
    return c / c.sum()


def kl_labels(df, frames):
    rows = []
    for tk in cfg.TICKERS:
        y = f"{tk.lower()}_label"
        for sess in ("all", "intraday", "offhours"):
            d = df if sess == "all" else df[df.session == sess]
            p_tr = dist(d.loc[d.split == "train", y])
            for split in ("val", "test"):
                p = dist(d.loc[d.split == split, y])
                rows.append(dict(ticker=tk, session=sess, split=split,
                                 **{f"p_{l}": p[i] for i, l in enumerate(L)},
                                 **{f"train_p_{l}": p_tr[i] for i, l in enumerate(L)},
                                 kl_split_vs_train_bits=kl(p, p_tr)))
    pd.DataFrame(rows).to_csv(cfg.RESULTS / "kl_label_shift.csv", index=False)

    rows = []
    for tk, (dfull, _) in frames.items():
        d = dfull[dfull.split == "test"]
        p_true = dist(d.y)
        for m in METHODS:
            p_pred = dist(d[f"pred_{m}"])
            rows.append(dict(ticker=tk, method=m,
                             **{f"pred_share_{l}": (d[f"pred_{m}"] == l).mean() for l in L},
                             **{f"true_share_{l}": (d.y == l).mean() for l in L},
                             kl_true_vs_pred_bits=kl(p_true, p_pred)))
    pd.DataFrame(rows).to_csv(cfg.RESULTS / "kl_prediction.csv", index=False)


def kl_vocabulary(df, n_null=200):
    """How different are the word distributions?

    (a) posts before "up" vs "down" moves, inside the training set
        null: labels circularly shifted in time (keeps the day-level clustering
        of both text and labels but breaks their alignment)
    (b) test period vs training period
        null: the same number of trading days drawn at random as a pseudo-test set
    Distributions are add-one-smoothed unigram models over the training vocabulary.
    """
    d = df[df.has_text].sort_values("created_at_utc").reset_index(drop=True)
    vec = CountVectorizer(lowercase=True, min_df=2, token_pattern=cfg.TFIDF_KWARGS["token_pattern"])
    vec.fit(d.loc[d.split == "train", "text_clean"])
    X = vec.transform(d.text_clean).tocsr()

    def lm(mask):
        c = np.asarray(X[mask].sum(0)).ravel() + 1.0
        return c / c.sum()

    rows = []
    tr = (d.split == "train").values
    for tk in cfg.TICKERS:
        y = d[f"{tk.lower()}_label"].values
        obs = kl(lm(tr & (y == "up")), lm(tr & (y == "down")))
        idx = np.where(tr)[0]
        null = []
        for _ in range(n_null):
            ys = y.copy()
            ys[idx] = np.roll(y[idx], rng.integers(50, len(idx) - 50))
            null.append(kl(lm(tr & (ys == "up")), lm(tr & (ys == "down"))))
        rows.append(dict(comparison=f"{tk}: up vs down posts (train)", kl_bits=obs,
                         null_mean=np.mean(null), null_p95=np.percentile(null, 95),
                         p_value=(np.sum(np.array(null) >= obs) + 1) / (n_null + 1),
                         null_method="circular time shift of labels"))

    for split in ("val", "test"):
        sp = (d.split == split).values
        obs = kl(lm(sp), lm(tr))
        pool = d[tr | sp]
        days = pool.trade_date.unique()
        n_days = d.loc[sp, "trade_date"].nunique()
        null = []
        for _ in range(n_null):
            pick = np.isin(d.trade_date.values, rng.choice(days, n_days, replace=False)) & (tr | sp)
            null.append(kl(lm(pick), lm((tr | sp) & ~pick)))
        rows.append(dict(comparison=f"{split} period vs train period", kl_bits=obs,
                         null_mean=np.mean(null), null_p95=np.percentile(null, 95),
                         p_value=(np.sum(np.array(null) >= obs) + 1) / (n_null + 1),
                         null_method="random trading days as pseudo-split"))
    pd.DataFrame(rows).to_csv(cfg.RESULTS / "kl_vocabulary.csv", index=False)


# ------------------------------------------------------------------ figures
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {"Majority": "#8a8984", "FinBERT": "#eb6834",
          "SVM unigram": "#2a78d6", "SVM uni+bigram": "#1baf7a"}
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})


def fig_metric_bars(metrics):
    import matplotlib.pyplot as plt
    t = metrics[(metrics.split == "test")]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey=True)
    for r, tk in enumerate(cfg.TICKERS):
        for c, sub in enumerate(["all", "intraday", "offhours"]):
            ax = axes[r, c]
            d = t[(t.ticker == tk) & (t.subset == sub)].set_index("method").loc[METHODS]
            x = np.arange(len(METHODS))
            ax.bar(x, d.macro_f1, width=0.62, color=[COLORS[m] for m in METHODS], zorder=3)
            ax.errorbar(x, d.macro_f1,
                        yerr=[d.macro_f1 - d.macro_f1_ci_lo, d.macro_f1_ci_hi - d.macro_f1],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
            for xi, (v, hi) in enumerate(zip(d.macro_f1, d.macro_f1_ci_hi)):
                ax.text(xi, hi + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=5)
            ax.axhline(1 / 3, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=2)   # uniform random guess
            ax.set_xticks(x, ["Majority", "FinBERT", "SVM\nunigram", "SVM\nuni+bigram"], fontsize=8)
            ax.set_title(f"{tk} · {sub}  (n={int(d.n_posts.iloc[0])} posts, "
                         f"{int(d.n_trading_days.iloc[0])} days)", fontsize=9)
            ax.set_ylim(0, 0.62)
            ax.grid(axis="x", visible=False)
            if c == 0:
                ax.set_ylabel("Macro-F1 (test)")
    axes[0, 2].text(3.45, 1 / 3 + 0.008, "random ≈ 1/3", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    fig.suptitle("Test Macro-F1 by method — bars: point estimate, whiskers: day-clustered bootstrap 95% CI",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(cfg.FIGURES / "macro_f1_by_method.png", dpi=200)
    plt.close(fig)


def fig_confusion():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    cms = pd.read_csv(cfg.RESULTS / "confusion_matrices.csv")
    cms = cms[cms.subset == "all"]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 6.0))
    for r, tk in enumerate(cfg.TICKERS):
        for c, m in enumerate(METHODS):
            ax = axes[r, c]
            d = cms[(cms.ticker == tk) & (cms.method == m)]
            cm = d.pivot(index="true", columns="pred", values="count").loc[L, L].values
            share = cm / cm.sum(1, keepdims=True)
            ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                            fontsize=8, color="white" if share[i, j] > 0.55 else INK)
            ax.set_xticks(range(3), L)
            ax.set_yticks(range(3), L)
            ax.grid(False)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{tk} · {m}", fontsize=9)
            if c == 0:
                ax.set_ylabel("actual")
            if r == 1:
                ax.set_xlabel("predicted")
    fig.suptitle("Confusion matrices on the test set (count and share of each actual class)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2)
    fig.savefig(cfg.FIGURES / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def fig_pr(curves):
    import matplotlib.pyplot as plt
    ap = pd.read_csv(cfg.RESULTS / "pr_average_precision.csv").set_index(["ticker", "target", "method"])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for r, tk in enumerate(cfg.TICKERS):
        for c, target in enumerate(("up", "down")):
            ax = axes[r, c]
            prev = curves[(tk, target, "prevalence")]
            ax.axhline(prev, color=COLORS["Majority"], lw=1.2, ls=(0, (4, 3)),
                       label=f"random ranking = class share ({prev:.3f})")
            for m in SCORED:
                rec, prec = curves[(tk, target, m)]
                ax.step(rec, prec, where="post", color=COLORS[m], lw=1.8,
                        label=f"{m} (AP {ap.loc[(tk, target, m), 'average_precision']:.3f})")
            ax.set_title(f'{tk} · class "{target}" vs rest')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(loc="upper right", fontsize=8)
            if r == 1:
                ax.set_xlabel("recall")
            if c == 0:
                ax.set_ylabel("precision")
    fig.suptitle("Precision–recall curves, test posts with text (one-vs-rest)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(cfg.FIGURES / "pr_curves.png", dpi=200)
    plt.close(fig)


def fig_label_distribution(df):
    import matplotlib.pyplot as plt
    cols = {"down": "#e34948", "flat": "#c9c8c2", "up": "#2a78d6"}       # diverging: red / gray / blue
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True)
    for ax, tk in zip(axes, cfg.TICKERS):
        y = f"{tk.lower()}_label"
        names, ypos = [], []
        k = 0
        for sess in ("intraday", "offhours"):
            for split in ("train", "val", "test"):
                d = df[(df.session == sess) & (df.split == split)]
                share = d[y].value_counts(normalize=True).reindex(L).fillna(0)
                left = 0
                for lab in L:
                    ax.barh(k, share[lab], left=left, color=cols[lab], height=0.66,
                            edgecolor=SURFACE, linewidth=1.5)
                    if share[lab] > 0.08:
                        ax.text(left + share[lab] / 2, k, f"{share[lab]:.0%}", ha="center",
                                va="center", fontsize=8, color=INK if lab == "flat" else "white")
                    left += share[lab]
                names.append(f"{sess} · {split} (n={len(d)})")
                ypos.append(k)
                k += 1
            k += 0.5
        ax.set_yticks(ypos, names, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.grid(False)
        ax.set_title(f"{tk} label shares")
    axes[0].invert_yaxis()                      # shared y axis: invert once
    handles = [plt.Rectangle((0, 0), 1, 1, color=cols[l]) for l in L]
    fig.legend(handles, L, loc="upper right", ncol=3, fontsize=8.5, bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(cfg.FIGURES / "label_distribution.png", dpi=200)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    style()
    df, frames = load_frames()
    metrics = metric_tables(frames)
    curves = ranking_tables(frames)
    kappa_between(frames)
    kl_labels(df, frames)
    kl_vocabulary(df)
    fig_metric_bars(metrics)
    fig_confusion()
    fig_pr(curves)
    fig_label_distribution(df)

    pd.set_option("display.width", 220)
    show = metrics[(metrics.split == "test")][
        ["ticker", "subset", "method", "n_posts", "n_trading_days", "accuracy", "macro_f1", "kappa",
         "macro_f1_ci_lo", "macro_f1_ci_hi", "macro_f1_diff_ci_lo", "macro_f1_diff_ci_hi"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
