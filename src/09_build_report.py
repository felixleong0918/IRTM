"""Step 9 - build the experiment report (HTML -> PDF) from the result files.

Every number in the report is read from results/*.csv, so re-running the
pipeline and then this script keeps the report in sync with the experiment.

Output: report/IRTM_Final_Report.html and report/IRTM_Final_Report.pdf
Needs:  playwright with Chromium (`pip install playwright && playwright install chromium`)
        and a Traditional Chinese font (Noto Sans CJK TC / PingFang TC / Microsoft JhengHei).
"""
import base64

import pandas as pd

import config as cfg

R = cfg.RESULTS
REPORT_DIR = cfg.ROOT / "report"
REPORT_DIR.mkdir(exist_ok=True)
METHODS = ["Majority", "FinBERT", "SVM unigram", "SVM uni+bigram"]


def img(name):
    b = base64.b64encode((cfg.FIGURES / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}">'


def table(rows, header, align=None, cls=""):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    h = "".join(f'<th class="{a}">{c}</th>' for c, a in zip(header, align))
    body = ""
    for r in rows:
        tr_cls = ""
        if isinstance(r, tuple) and r and r[0] == "__sep__":
            tr_cls, r = ' class="sep"', r[1]
        body += f"<tr{tr_cls}>" + "".join(f'<td class="{a}">{c}</td>' for c, a in zip(r, align)) + "</tr>"
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def f3(x):
    return "–" if pd.isna(x) else f"{x:.3f}"


def ci(lo, hi):
    return f'<span class="ci">[{lo:.3f}, {hi:.3f}]</span>'


def main():
    df = pd.read_parquet(cfg.DATA / "posts_labeled_2025.parquet")
    m = pd.read_csv(R / "metrics.csv")
    mt = m[m.split == "test"]
    rnd = pd.read_csv(R / "random_reference.csv")
    sel = pd.read_csv(R / "svm_selected.csv")
    ap = pd.read_csv(R / "pr_average_precision.csv")
    pk = pd.read_csv(R / "precision_at_k.csv")
    kb = pd.read_csv(R / "kappa_between_methods.csv")
    kls = pd.read_csv(R / "kl_label_shift.csv")
    klv = pd.read_csv(R / "kl_vocabulary.csv")
    klp = pd.read_csv(R / "kl_prediction.csv")
    sens = pd.read_csv(R / "threshold_sensitivity.csv")
    feats = pd.read_csv(R / "svm_top_features.csv")
    pair = pd.read_csv(R / "pairing_summary.csv")
    chk_path = R / "price_check_vs_yahoo.csv"
    chk = pd.read_csv(chk_path) if chk_path.exists() else None

    def g(tk, sub, method, col):
        return mt[(mt.ticker == tk) & (mt.subset == sub) & (mt.method == method)][col].iloc[0]

    def rr(tk, sub, ref, col):
        return rnd[(rnd.ticker == tk) & (rnd.subset == sub) & (rnd.reference == ref)][col].iloc[0]

    n_all = len(df)
    n_text = int(df.has_text.sum())
    n_empty = int(df.raw_empty.sum())
    n_link = int((~df.has_text & ~df.raw_empty).sum())
    n_unpaired = int((~df.paired_all).sum())
    types = df.post_type.value_counts()
    n_intraday = int((df.session == "intraday").sum())
    n_off = n_all - n_intraday
    late = int(((df.session == "intraday") &
                (df.ret_end_utc.dt.tz_convert(cfg.MARKET_TZ).dt.time > pd.Timestamp("16:00").time())).sum())
    th_i, th_o = cfg.THRESHOLDS["intraday"] * 100, cfg.THRESHOLDS["offhours"] * 100

    # ---------------------------------------------------------------- tables
    t_types = table(
        [[t, int(types[t]), int(df[df.post_type == t].has_text.sum()),
          int((~df[df.post_type == t].has_text).sum())] for t in ["original", "quote", "reblog"]]
        + [["合計", n_all, n_text, n_all - n_text]],
        ["post_type", "貼文數", "有文字", "無文字"])

    name_map = {"intraday": "盤中 (intraday)", "pre-market": "盤外：開盤前 (pre-market)",
                "after-close": "盤外：收盤後 (after-close)", "weekend/holiday": "盤外：週末／休市日"}
    t_pair = table(
        [[name_map[r.session_detail], int(r.posts), int(r.with_text), int(r.spy_unpaired), int(r.qqq_unpaired)]
         for r in pair.itertuples()]
        + [["合計", int(pair.posts.sum()), int(pair.with_text.sum()),
            int(pair.spy_unpaired.sum()), int(pair.qqq_unpaired.sum())]],
        ["時段", "貼文數", "有文字", "SPY 無法配對", "QQQ 無法配對"])

    rows = []
    for s, zh in (("train", "訓練集 train"), ("val", "驗證集 val"), ("test", "測試集 test")):
        d = df[df.split == s]
        rows.append([zh, f"{d.trade_date.min():%Y-%m-%d} – {d.trade_date.max():%Y-%m-%d}",
                     d.trade_date.nunique(), len(d), int(d.has_text.sum()),
                     int((d.session == "intraday").sum()), int((d.session == "offhours").sum())])
    t_split = table(rows, ["資料集", "trade_date 範圍", "交易日數", "貼文數", "有文字", "盤中", "盤外"],
                    align=["l", "l", "r", "r", "r", "r", "r"])

    def main_table(sub):
        rows = []
        for tk in cfg.TICKERS:
            for i, me in enumerate(METHODS):
                r = [tk if i == 0 else "", me,
                     f3(g(tk, sub, me, "accuracy")) + " " + ci(g(tk, sub, me, "accuracy_ci_lo"), g(tk, sub, me, "accuracy_ci_hi")),
                     f3(g(tk, sub, me, "macro_f1")) + " " + ci(g(tk, sub, me, "macro_f1_ci_lo"), g(tk, sub, me, "macro_f1_ci_hi")),
                     f3(g(tk, sub, me, "kappa")) + " " + ci(g(tk, sub, me, "kappa_ci_lo"), g(tk, sub, me, "kappa_ci_hi"))]
                rows.append(("__sep__", r) if (i == 0 and tk != cfg.TICKERS[0]) else r)
            rows.append(["", '<span class="ref">參考：Random (uniform)</span>',
                         f'<span class="ref">{rr(tk, sub, "Random (uniform)", "accuracy"):.3f}</span>',
                         f'<span class="ref">{rr(tk, sub, "Random (uniform)", "macro_f1"):.3f}</span>',
                         '<span class="ref">0.000</span>'])
            rows.append(["", '<span class="ref">參考：Random (train prior)</span>',
                         f'<span class="ref">{rr(tk, sub, "Random (train prior)", "accuracy"):.3f}</span>',
                         f'<span class="ref">{rr(tk, sub, "Random (train prior)", "macro_f1"):.3f}</span>',
                         '<span class="ref">0.000</span>'])
        return table(rows, ["標的", "方法", "Accuracy [95% CI]", "Macro-F1 [95% CI]", "Cohen's κ [95% CI]"],
                     align=["l", "l", "r", "r", "r"])

    def n_of(sub):
        return int(g("SPY", sub, "Majority", "n_posts")), int(g("SPY", sub, "Majority", "n_trading_days"))

    rows = []
    for tk in cfg.TICKERS:
        for ng, name in (("unigram", "SVM unigram"), ("unigram+bigram", "SVM uni+bigram")):
            s = sel[(sel.ticker == tk) & (sel.ngram == ng)].iloc[0]
            rows.append([tk, name, f"{int(s.n_features):,}", f"{s.C:g}", f3(s.val_macro_f1),
                         f3(g(tk, "all", name, "macro_f1")), f3(g(tk, "has_text", name, "macro_f1")),
                         f3(g(tk, "has_text", name, "kappa"))])
    t_ngram = table(rows, ["標的", "模型", "特徵數", "選定 C", "val Macro-F1", "test Macro-F1（全部）",
                           "test Macro-F1（有文字）", "test κ（有文字）"],
                    align=["l", "l", "r", "r", "r", "r", "r", "r"])

    rows = []
    for tk in cfg.TICKERS:
        for target in ("up", "down"):
            d = ap[(ap.ticker == tk) & (ap.target == target)].set_index("method")
            rows.append([tk, target, f3(d.prevalence.iloc[0])] +
                        [f3(d.loc[me, "average_precision"]) for me in METHODS[1:]])
    t_ap = table(rows, ["標的", "正類", "類別占比（隨機排序的 AP）", "FinBERT", "SVM unigram", "SVM uni+bigram"],
                 align=["l", "l", "r", "r", "r", "r"])

    rows = []
    for tk in cfg.TICKERS:
        for target in ("up", "down"):
            for me in METHODS[1:]:
                d = pk[(pk.ticker == tk) & (pk.target == target) & (pk.method == me)].set_index("k")
                rows.append([tk, target, me, f3(d.prevalence.iloc[0])] +
                            [f"{d.loc[k, 'precision_at_k']:.2f} <span class='ci'>({int(d.loc[k, 'distinct_trading_days'])} 日)</span>"
                             for k in cfg.PRECISION_AT_K])
    t_pk = table(rows, ["標的", "正類", "方法", "類別占比"] + [f"P@{k}" for k in cfg.PRECISION_AT_K],
                 align=["l", "l", "l", "r", "r", "r", "r", "r"])

    rows = [[r.ticker, f"{r.method_a} vs {r.method_b}", int(r.n_posts), f"{r.raw_agreement:.3f}",
             "未定義" if pd.isna(r.kappa) else f"{r.kappa:.3f}"] for r in kb.itertuples()]
    t_kb = table(rows, ["標的", "方法配對", "貼文數", "預測一致比例", "Cohen's κ"], align=["l", "l", "r", "r", "r"])

    rows = []
    for r in kls[kls.split == "test"].itertuples():
        rows.append([r.ticker, {"all": "全部", "intraday": "盤中", "offhours": "盤外"}[r.session],
                     f"{r.train_p_down:.2f} / {r.train_p_flat:.2f} / {r.train_p_up:.2f}",
                     f"{r.p_down:.2f} / {r.p_flat:.2f} / {r.p_up:.2f}", f3(r.kl_split_vs_train_bits)])
    t_kls = table(rows, ["標的", "時段", "train：down / flat / up", "test：down / flat / up", "KL(test‖train)，bits"],
                  align=["l", "l", "r", "r", "r"])

    zh_cmp = {"SPY: up vs down posts (train)": "SPY：上漲前 vs 下跌前貼文的用詞（train）",
              "QQQ: up vs down posts (train)": "QQQ：上漲前 vs 下跌前貼文的用詞（train）",
              "val period vs train period": "驗證期間 vs 訓練期間的用詞",
              "test period vs train period": "測試期間 vs 訓練期間的用詞"}
    rows = [[zh_cmp[r.comparison], f3(r.kl_bits), f3(r.null_mean), f3(r.null_p95), f"{r.p_value:.3f}"]
            for r in klv.itertuples()]
    t_klv = table(rows, ["比較", "KL（bits）", "虛無分布平均", "虛無分布第 95 百分位", "p 值"],
                  align=["l", "r", "r", "r", "r"])

    rows = []
    for mult in cfg.THRESHOLD_MULTIPLIERS:
        for tk in cfg.TICKERS:
            d = sens[(sens.threshold_multiplier == mult) & (sens.ticker == tk)].set_index("method")
            first = d.iloc[0]
            r = [f"±{first.theta_intraday * 100:.3f}% / ±{first.theta_offhours * 100:.3f}%", tk,
                 f"{first.test_share_down:.2f} / {first.test_share_flat:.2f} / {first.test_share_up:.2f}"]
            for me in METHODS:
                r.append(f"{d.loc[me, 'macro_f1']:.3f} <span class='ci'>(κ {d.loc[me, 'kappa']:+.3f})</span>")
            rows.append(("__sep__", r) if (tk == cfg.TICKERS[0] and mult != cfg.THRESHOLD_MULTIPLIERS[0]) else r)
    t_sens = table(rows, ["門檻（盤中 / 盤外）", "標的", "test：down / flat / up"] + METHODS,
                   align=["l", "l", "r", "r", "r", "r", "r"])

    rows = []
    for tk in cfg.TICKERS:
        for lab in ("up", "down"):
            d = feats[(feats.ticker == tk) & (feats.ngram == "unigram") & (feats.label == lab) & (feats["rank"] <= 12)]
            rows.append([tk, lab, ", ".join(d.term)])
    t_feat = table(rows, ["標的", "類別", "權重最高的 12 個詞（SVM unigram）"], align=["l", "l", "l"])

    # ---------------------------------------------------------------- numbers used in prose
    S = lambda tk, sub, me, col: g(tk, sub, me, col)
    kl_all = {tk: kls[(kls.ticker == tk) & (kls.session == "all") & (kls.split == "test")].kl_split_vs_train_bits.iloc[0]
              for tk in cfg.TICKERS}
    kl_off = {tk: kls[(kls.ticker == tk) & (kls.session == "offhours") & (kls.split == "test")].kl_split_vs_train_bits.iloc[0]
              for tk in cfg.TICKERS}
    klv_i = klv.set_index("comparison")
    kap_min, kap_max = sens[sens.method != "Majority"].kappa.min(), sens[sens.method != "Majority"].kappa.max()
    qqq_bi_p20 = pk[(pk.ticker == "QQQ") & (pk.target == "up") & (pk.method == "SVM uni+bigram") & (pk.k == 20)].iloc[0]
    qqq_bi_ap = ap[(ap.ticker == "QQQ") & (ap.target == "up") & (ap.method == "SVM uni+bigram")].iloc[0]
    all_text_kappa = mt[(mt.subset == "has_text") & (mt.method != "Majority")]
    intr = mt[(mt.subset == "intraday") & (mt.method != "Majority")]
    n_intr_above = int((intr.macro_f1 > 1 / 3).sum())
    offh = mt[(mt.subset == "offhours") & (mt.method != "Majority")]
    allm = mt[(mt.subset == "all") & (mt.method != "Majority")]
    # the prose below states these facts in words; fail loudly if a re-run changes them
    assert (intr.kappa_ci_lo < 0).all() and (offh.kappa <= 0).all()
    assert (allm.kappa <= 0).all() and (allm.kappa_ci_lo < 0).all()
    assert (allm.macro_f1 < rnd[rnd.subset == "all"].macro_f1.min()).all()
    big = df[df.session == "intraday"].sort_values("spy_ret", ascending=False).iloc[0]
    assert str(big.created_at_et)[:16] == "2025-04-09 13:18"
    n_test, d_test = n_of("all")
    n_intr, d_intr = n_of("intraday")
    n_offh, d_offh = n_of("offhours")
    n_txt, d_txt = n_of("has_text")
    spy_sel = sel[(sel.ticker == "SPY")].set_index("ngram")
    qqq_sel = sel[(sel.ticker == "QQQ")].set_index("ngram")
    train_major = {tk: sel[sel.ticker == tk].train_majority.iloc[0] for tk in cfg.TICKERS}
    test_share = {tk: (df[df.split == "test"][f"{tk.lower()}_label"].value_counts(normalize=True)) for tk in cfg.TICKERS}

    if chk is not None:
        ck = chk[~chk.missing]
        chk_txt = (f"以 Yahoo Finance 日線（未調整的 open / close）對 {ck.date.nunique()} 個交易日逐日核對："
                   f"開盤價差距的中位數為 {ck.open_diff_bp.abs().median():.2f} bp、最大 {ck.open_diff_bp.abs().max():.1f} bp；"
                   f"收盤價（本專案取 15:59 那根 K 棒的 close）差距中位數 {ck.close_diff_bp.abs().median():.2f} bp、"
                   f"第 99 百分位 {ck.close_diff_bp.abs().quantile(.99):.1f} bp，"
                   f"最大值 {ck.close_diff_bp.abs().max():.0f} bp 出現在 "
                   f"{ck.loc[ck.close_diff_bp.abs().idxmax(), 'date']}（{ck.loc[ck.close_diff_bp.abs().idxmax(), 'ticker']}，"
                   f"收盤前一分鐘劇烈波動）。差距超過盤外門檻 {th_o * 100:.0f} bp 的「交易日 × 標的」共 "
                   f"{int((ck.close_diff_bp.abs() > th_o * 100).sum())} 個，對標籤的影響有限，但屬於已知誤差來源。")
    else:
        chk_txt = "（尚未執行 08_check_prices.py，未與外部來源核對。）"

    css = """
    @page { size: A4; margin: 17mm 16mm 17mm 16mm; }
    * { box-sizing: border-box; }
    body { font-family: "Noto Sans CJK TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
           font-size: 9.6pt; line-height: 1.62; color: #0b0b0b; margin: 0; }
    h1 { font-size: 17pt; margin: 0 0 2pt; line-height: 1.3; }
    .sub { color: #52514e; font-size: 9.5pt; margin-bottom: 10pt; }
    h2 { font-size: 12.5pt; margin: 16pt 0 5pt; padding-bottom: 2pt; border-bottom: 1.2pt solid #0b0b0b;
         break-after: avoid; }
    h3 { font-size: 10.5pt; margin: 11pt 0 3pt; break-after: avoid; }
    p { margin: 0 0 6pt; text-align: justify; }
    table { border-collapse: collapse; width: 100%; margin: 5pt 0 4pt; font-size: 8.5pt;
            break-inside: avoid; font-variant-numeric: tabular-nums; }
    th { border-top: 1pt solid #0b0b0b; border-bottom: 0.6pt solid #0b0b0b; padding: 3pt 5pt;
         font-weight: 600; background: #f3f2ee; }
    td { padding: 2.2pt 5pt; border-bottom: 0.3pt solid #dddcd6; vertical-align: top; }
    tr.sep td { border-top: 0.6pt solid #0b0b0b; }
    .keep { break-inside: avoid; }
    .left p, p.left { text-align: left; }
    .l { text-align: left; } .r { text-align: right; }
    .ci { color: #6b6a65; font-size: 7.8pt; }
    .ref { color: #6b6a65; font-style: italic; }
    .cap { font-size: 8.4pt; color: #52514e; margin: 2pt 0 9pt; }
    .cap b { color: #0b0b0b; }
    figure { margin: 6pt 0 2pt; break-inside: avoid; }
    img { width: 100%; }
    .box { border: 0.8pt solid #0b0b0b; padding: 7pt 10pt 3pt; margin: 8pt 0; background: #f7f6f2;
           break-inside: avoid; }
    .box p { text-align: left; }
    code { font-family: "DejaVu Sans Mono", Menlo, monospace; font-size: 8.4pt; background: #f0efea; padding: 0 2pt; }
    ul { margin: 2pt 0 6pt 15pt; padding: 0; } li { margin-bottom: 2.5pt; }
    .tag { display: inline-block; font-size: 7.6pt; border: 0.6pt solid #52514e; color: #52514e;
           padding: 0 4pt; border-radius: 2pt; margin-right: 4pt; }
    """

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><title>IRTM Final Project 報告 — 第十七組</title>
<style>{css}</style></head><body>

<h1>基於川普 Truth Social 貼文的美股短期漲跌預測</h1>
<div class="sub">資訊檢索與文字探勘導論 Final Project 實驗報告　｜　第十七組　資管三 林宇婕、資管四 梁德銘、資管四 張佑丞、資管四 林志欣</div>

<div class="box">
<p><b>摘要。</b>本專案檢驗川普 2025 年的 Truth Social 貼文能否預測 SPY 與 QQQ 的短期漲跌方向（上漲／下跌／持平三分類）。
共 {n_all:,} 則貼文全數與 1 分鐘行情配對成功（無法配對 {n_unpaired} 則），依交易日先後切成訓練、驗證、測試三段。</p>
<p><b>主要結果：在測試集（{n_test:,} 則貼文、{d_test} 個交易日）上，沒有任何方法顯示出可靠的預測能力。</b>
TF‑IDF＋Linear SVM（unigram）的 Macro‑F1 為 SPY {S('SPY','all','SVM unigram','macro_f1'):.3f}、QQQ {S('QQQ','all','SVM unigram','macro_f1'):.3f}；
FinBERT 為 SPY {S('SPY','all','FinBERT','macro_f1'):.3f}、QQQ {S('QQQ','all','FinBERT','macro_f1'):.3f}；
兩者都低於均勻亂猜的期望值（約 {rr('SPY','all','Random (uniform)','macro_f1'):.2f}），Cohen's κ 介於
{mt[(mt.subset=='all')&(mt.method!='Majority')].kappa.min():.3f} 與 {mt[(mt.subset=='all')&(mt.method!='Majority')].kappa.max():.3f} 之間，
以交易日為單位的 bootstrap 95% 信賴區間都包含 0 或落在 0 以下。加入 bigram 沒有帶來改善
（SPY {S('SPY','all','SVM unigram','macro_f1'):.3f} → {S('SPY','all','SVM uni+bigram','macro_f1'):.3f}；QQQ 兩者相同）。</p>
<p>只看盤中貼文時，Macro‑F1 介於 {intr.macro_f1.min():.3f} 與 {intr.macro_f1.max():.3f} 之間（{len(intr)} 個「標的 × 方法」組合中 {n_intr_above} 個高於 1/3），
但樣本只有 {n_intr} 則、{d_intr} 個交易日，κ 的信賴區間全部包含 0，不足以宣稱有預測力。多數類別基準在本資料上特別差（SPY Accuracy {S('SPY','all','Majority','accuracy'):.3f}），
原因是訓練期間最常見的類別「{train_major['SPY']}」在測試期間變成最少見的類別，這個標籤分布漂移以 KL divergence 量化為
SPY {kl_all['SPY']:.3f}、QQQ {kl_all['QQQ']:.3f} bits。</p>
</div>

<h2>1　研究問題與範圍</h2>
<p>研究問題沿用 proposal：川普在 Truth Social 的貼文，是否有助於預測 SPY（S&amp;P 500 ETF）與 QQQ（Nasdaq‑100 ETF）的短期漲跌。
研究納入 2025 年資料集收錄的所有貼文（原創 original、引用 quote、轉發 reblog），不先篩選主題。
核心模型為 TF‑IDF＋Linear SVM，以實際行情建立標籤；比較基準為 FinBERT 情緒分類與多數類別預測。</p>
<p>本報告把內容分成三類並分開標示：<span class="tag">實驗結果</span>是本次實際跑出的數字；
<span class="tag">實作決定</span>是 proposal 未明訂、由實作時補上的設定（集中列在第 6 節，請組員確認）；
<span class="tag">後續建議</span>是尚未執行的想法（第 7.2 節）。</p>

<h2>2　資料</h2>
<h3>2.1　Truth Social 貼文</h3>
<p>來源為 Hugging Face 資料集 <code>{cfg.POSTS_REPO}</code> 的 <code>full_archive_posts</code> 子集
（固定於 revision <code>{cfg.POSTS_REVISION[:10]}</code>，該版本涵蓋 2022‑02‑14 至 2026‑11‑16 共 38,350 則）。
貼文時間 <code>created_at_utc</code> 精確到分鐘，換算成美東時間（America/New_York，含日光節約時間）後，
取美東時間 2025‑01‑01 00:00 至 2025‑12‑31 23:59 的貼文，共 {n_all:,} 則。</p>
<p>文字前處理：移除 URL 與開頭的 <code>RT:</code>／<code>RT @帳號</code> 標記。處理後至少還有一個英文單詞的貼文視為「有文字」，
共 {n_text:,} 則（{n_text / n_all:.1%}）；其餘 {n_all - n_text:,} 則為「無文字」，其中 {n_empty:,} 則原始內容為空（純圖片或影片），
{n_link:,} 則只有連結或 RT 標記。</p>
{t_types}
<div class="cap"><b>表 1</b>　2025 年貼文數（美東時間），依貼文類型與是否有文字。</div>

<h3>2.2　SPY、QQQ 盤中行情</h3>
<p>來源為 Hugging Face 資料集 <code>{cfg.PRICES_REPO}</code>（1 分鐘 OHLCV，資料集說明其原始來源為 Finnhub，含盤前盤後），
下載 2024‑12 至 2026‑01 共 14 個月並只保留 SPY 與 QQQ。交易日、開收盤時間與提早收盤日（2025‑07‑03、11‑28、12‑24 為 13:00 收盤）
採用 <code>pandas_market_calendars</code> 的 NYSE 行事曆，2025 年共 250 個交易日。</p>
<p><span class="tag">實驗結果</span>{chk_txt}</p>

<h3>2.3　貼文與行情配對、漲跌標籤</h3>
<p>價格取法：K 棒以起始時間標記，「時間 T 的價格」定義為<b>起始時間早於 T 的最後一根 K 棒的收盤價</b>，也就是 T 之前最後一筆可用價格；
若該價格距離 T 超過 {cfg.MAX_STALE_MIN} 分鐘則記為無法配對。</p>
<ul>
<li><b>盤中貼文</b>（發文當下 NYSE 正常交易時段開盤中）：報酬 = 價格(t＋30 分) ÷ 價格(t) − 1。價格(t) 是發文那一分鐘之前的最後成交價，不含發文後資訊。</li>
<li><b>盤外貼文</b>（開盤前、收盤後、週末與休市日）：報酬 = 價格(下次開盤＋30 分) ÷ 價格(最近一次收盤) − 1。</li>
<li><b>標籤</b>：報酬 &gt; ＋θ 為上漲 up，&lt; −θ 為下跌 down，其餘為持平 flat。盤中 θ = {th_i:.2f}%，盤外 θ = {th_o:.2f}%，SPY 與 QQQ 分別標記。</li>
<li><b>trade_date</b>：報酬實現的交易日（盤中為當日，盤外為下一個交易日），資料切分以此為單位。</li>
</ul>
{t_pair}
<div class="cap"><b>表 2</b>　{n_all:,} 則貼文的時段分布與配對結果。盤中 {n_intraday:,} 則（{n_intraday / n_all:.1%}），盤外 {n_off:,} 則（{n_off / n_all:.1%}）；
無法配對行情的樣本數為 {n_unpaired}。盤中貼文中有 {late} 則發文時間在 15:30 之後，其「發文後 30 分鐘」落在 16:00 之後，使用盤後成交價。</div>

<h2>3　方法</h2>
<h3>3.1　資料切分</h3>
<p>依 trade_date 先後切分，同一交易日的貼文必定在同一組，避免共用同一段報酬的貼文同時出現在訓練與測試。</p>
{t_split}
<div class="cap"><b>表 3</b>　資料切分。測試集最後一個 trade_date 為 2026‑01‑02，對應 2025‑12‑31 收盤後發出的貼文。</div>
<figure>{img('label_distribution.png')}</figure>
<div class="cap"><b>圖 1</b>　各資料集的標籤比例。盤外貼文在訓練期間 down 約占四成，到測試期間（2025 年 11–12 月）降到一至二成，標籤分布明顯改變。</div>

<h3>3.2　TF‑IDF＋Linear SVM</h3>
<p>以 scikit‑learn 的 <code>TfidfVectorizer</code>（小寫化、sublinear TF、<code>min_df=2</code>、<code>max_df=0.9</code>，只取英文字詞）
與 <code>LinearSVC</code>（<code>class_weight="balanced"</code>）實作。詞彙表與 IDF 權重只用訓練集的有文字貼文（{int(sel.n_train_text.iloc[0]):,} 則）建立。
SPY、QQQ 各訓練一個模型，並各自比較 unigram 與 unigram＋bigram 兩種設定。
C 在 {{{', '.join(f'{c:g}' for c in cfg.C_GRID)}}} 中以驗證集 Macro‑F1 選定；送測試集評分的模型只用訓練集擬合，不再併入驗證集重訓。</p>

<h3>3.3　比較基準</h3>
<ul>
<li><b>FinBERT</b>（<code>{cfg.FINBERT_MODEL}</code>，未做任何微調）：positive → 上漲、negative → 下跌、neutral → 持平；輸入超過 512 tokens 時截斷。</li>
<li><b>多數類別（Majority）</b>：固定預測訓練集最常見的類別（SPY 為 {train_major['SPY']}，QQQ 為 {train_major['QQQ']}）。</li>
<li><b>無文字貼文</b>仍納入評估，三種方法一律預測訓練集的多數類別。</li>
</ul>

<h3>3.4　評估指標</h3>
<p>三種方法使用同一批測試貼文。Proposal 指定的指標為 Accuracy、Macro‑F1 與混淆矩陣，並依要求加算下列指標，各自的適用性評估如下：</p>
<ul>
<li><b>Cohen's κ</b>（有用，建議列為主要指標）：扣除「隨機也會猜對」的部分。本資料類別不平衡且會隨時間漂移，Accuracy 容易被類別占比左右，κ = 0 即代表與亂猜無異。</li>
<li><b>Precision–Recall curve 與 Average Precision</b>（有用）：把 up、down 各自當成 one‑vs‑rest 的檢索問題，依模型分數排序。可檢查「模型最有把握的貼文是否比較準」，隨機排序的 AP 等於該類別占比。</li>
<li><b>Precision@k</b>（部分有用）：對應「只在訊號最強時才行動」的情境，但前 k 則常集中在少數幾個交易日，同一天的貼文共用標籤，數字不穩定，因此同時列出涵蓋的交易日數。</li>
<li><b>KL divergence</b>（作為診斷工具有用，不是分類表現指標）：用於量化 (a) 訓練與測試期間的標籤分布漂移，(b) 上漲前與下跌前貼文的用詞分布差異，以及不同期間的用詞漂移。
「真實標籤分布 vs 預測標籤分布」的 KL 也有計算（<code>results/kl_prediction.csv</code>），但它只反映預測偏向哪一類，且對只預測單一類別的方法會退化成由平滑參數決定的數值，參考價值低。</li>
</ul>
<p>信賴區間採<b>以交易日為單位的 bootstrap</b>（{cfg.N_BOOTSTRAP:,} 次，重抽交易日而非重抽貼文）：同一天的盤外貼文共用同一段報酬，貼文之間不獨立，有效樣本數接近交易日數（{d_test} 天）而非貼文數。
排序類指標（PR、P@k）只在有文字的測試貼文（{n_txt} 則）上計算，因為無文字貼文沒有模型分數。</p>

<h2>4　實驗結果</h2>
<h3>4.1　整體表現（測試集全部貼文）</h3>
{main_table('all')}
<div class="cap"><b>表 4</b>　<span class="tag">實驗結果</span>測試集全部 {n_test:,} 則貼文、{d_test} 個交易日（trade_date 2025‑11‑03 至 2026‑01‑02）。
括號為交易日 bootstrap 95% 信賴區間。Random 兩列為參考值（{2000:,} 次模擬的平均），不是 proposal 中的比較方法。</div>
<p>所有方法的 Macro‑F1 都低於亂猜的期望值，κ 不大於 0。SVM 與 FinBERT 的 Macro‑F1 雖然高於多數類別基準，
但這是因為多數類別基準只預測一個類別（這類預測的 Macro‑F1 上限為 1/3，實際為 {S('SPY','all','Majority','macro_f1'):.3f} 與 {S('QQQ','all','Majority','macro_f1'):.3f}），
不代表模型學到訊號。另外，測試集有 {n_test - n_txt} 則（{(n_test - n_txt) / n_test:.1%}）無文字貼文一律被預測為訓練集多數類別
「{train_major['SPY']}」，而該類別在測試期間只占 SPY {test_share['SPY'][train_major['SPY']]:.1%}、QQQ {test_share['QQQ'][train_major['QQQ']]:.1%}，
這條規則把三種方法的整體分數一起往下拉。</p>
<figure>{img('macro_f1_by_method.png')}</figure>
<div class="cap"><b>圖 2</b>　測試集 Macro‑F1（長條）與交易日 bootstrap 95% 信賴區間（誤差線），依標的與時段。虛線為均勻亂猜的 1/3。</div>

<h3>4.2　盤中、盤外與有文字貼文分開呈現</h3>
<div class="keep"><p><b>盤中貼文</b>（{n_intr} 則、{d_intr} 個交易日）</p>
{main_table('intraday')}</div>
<div class="keep"><p><b>盤外貼文</b>（{n_offh:,} 則、{d_offh} 個交易日）</p>
{main_table('offhours')}</div>
<div class="keep"><p><b>只看有文字的貼文</b>（{n_txt} 則、{d_txt} 個交易日；排除「無文字 → 多數類別」規則的影響）</p>
{main_table('has_text')}</div>
<div class="cap"><b>表 5</b>　<span class="tag">實驗結果</span>測試集依時段與是否有文字分組。格式同表 4。</div>
<p>盤中貼文的 Macro‑F1 為 {intr.macro_f1.min():.3f}–{intr.macro_f1.max():.3f}（{len(intr)} 個組合中 {n_intr_above} 個高於 1/3），κ 為 {intr.kappa.min():.3f}–{intr.kappa.max():.3f}，點估計多數略高於亂猜，
但所有 κ 的信賴區間下界都小於 0，以 {d_intr} 個交易日的樣本無法與亂猜區分。盤外貼文的 κ 全部不大於 0。
只看有文字貼文時，κ 介於 {all_text_kappa.kappa.min():.3f} 與 {all_text_kappa.kappa.max():.3f}，同樣沒有預測力的證據。</p>

<h3>4.3　混淆矩陣</h3>
<figure>{img('confusion_matrices.png')}</figure>
<div class="cap"><b>圖 3</b>　測試集全部貼文的混淆矩陣（列為實際類別，欄為預測類別；數字為則數與占該實際類別的比例）。
「down」欄偏高主要來自無文字貼文被統一預測為訓練集多數類別。FinBERT 很少預測 up；QQQ 的 SVM 對有文字貼文全部預測 up（見 4.4）。</div>

<h3>4.4　unigram 與 bigram 的比較</h3>
{t_ngram}
<div class="cap"><b>表 6</b>　<span class="tag">實驗結果</span>兩種 n‑gram 設定各自在驗證集（{int((df.split=='val').sum())} 則）選出的 C 與測試表現。</div>
<p>加入 bigram 後特徵數由 {int(spy_sel.loc['unigram','n_features']):,} 增加到 {int(spy_sel.loc['unigram+bigram','n_features']):,}，
但 SPY 的測試 Macro‑F1 沒有提升（{S('SPY','all','SVM unigram','macro_f1'):.3f} → {S('SPY','all','SVM uni+bigram','macro_f1'):.3f}）。
QQQ 在兩種設定下，驗證集都選到格點中最小的 C = {qqq_sel.loc['unigram','C']:g}，此時模型正則化極強，對所有有文字的測試貼文都輸出同一個類別（up），
兩種設定的預測完全相同。也就是說，驗證集挑出的「最佳」模型實際上是一個不看內容的常數預測器，這本身就是文字特徵缺乏可泛化訊號的跡象。</p>

<h3>4.5　Precision–Recall curve 與 Average Precision</h3>
<figure>{img('pr_curves.png')}</figure>
<div class="cap"><b>圖 4</b>　有文字測試貼文（{n_txt} 則）的 one‑vs‑rest PR 曲線。SVM 以該類別的 decision score 排序，FinBERT 以 positive／negative 機率排序。虛線為類別占比。</div>
{t_ap}
<div class="cap"><b>表 7</b>　<span class="tag">實驗結果</span>Average Precision，有文字測試貼文 {n_txt} 則。</div>
<p>多數情況下 AP 與類別占比相差在 0.07 以內，且有高有低，曲線貼著虛線。唯一看似較好的是 QQQ 的 up 類別
（SVM uni+bigram AP {qqq_bi_ap.average_precision:.3f}，類別占比 {qqq_bi_ap.prevalence:.3f}），但見下節，這來自極少數交易日。</p>

<h3>4.6　Precision@k</h3>
{t_pk}
<div class="cap"><b>表 8</b>　<span class="tag">實驗結果</span>模型分數最高的 k 則貼文中，實際為該類別的比例；括號為這 k 則貼文涵蓋的交易日數。</div>
<p>QQQ up 的 SVM uni+bigram P@20 為 {qqq_bi_p20.precision_at_k:.2f}，但這 20 則只來自 {int(qqq_bi_p20.distinct_trading_days)} 個交易日：
同一天內用詞相似的貼文一起排到前面，又多半共用同一個標籤，實際上只相當於兩個獨立的觀察。其餘組合的 P@k 多數低於或接近類別占比，SPY 的 SVM 在 up 類別甚至明顯低於占比。
沒有證據顯示「高信心預測」比較準。</p>

<h3>4.7　方法之間的一致性（Cohen's κ）</h3>
{t_kb}
<div class="cap"><b>表 9</b>　<span class="tag">實驗結果</span>有文字測試貼文上，兩兩方法預測的一致程度。QQQ 的兩個 SVM 都只輸出單一類別，κ 無法定義。</div>
<p>FinBERT 與 SVM 的預測幾乎互不相關（κ ≈ 0）：貼文的財經情緒，與 SVM 從歷史漲跌學到的用詞樣式，是兩件無關的事，而兩者也都與實際漲跌無關。</p>

<h3>4.8　KL divergence：標籤分布漂移與用詞分布</h3>
{t_kls}
<div class="cap"><b>表 10</b>　<span class="tag">實驗結果</span>測試期間相對於訓練期間的標籤分布（加 0.5 平滑），KL 以 2 為底。</div>
<p>盤外貼文的標籤漂移最大（SPY {kl_off['SPY']:.3f}、QQQ {kl_off['QQQ']:.3f} bits）。訓練期間（2025 年 1–8 月，含 3–4 月的大幅回檔）down 最多；
測試期間（11–12 月）down 很少，所以固定預測訓練集多數類別的基準在測試集上遠低於 1/3。</p>
{t_klv}
<div class="cap"><b>表 11</b>　<span class="tag">實驗結果</span>以訓練集詞彙表建立加一平滑的 unigram 分布後計算 KL。
類別比較的虛無分布：把訓練集標籤序列沿時間做循環位移 200 次；期間比較的虛無分布：隨機抽出相同數量的交易日當作假的驗證／測試期間 200 次。</div>
<p>上漲前與下跌前貼文的用詞分布差異（SPY {klv_i.loc['SPY: up vs down posts (train)','kl_bits']:.3f}、QQQ {klv_i.loc['QQQ: up vs down posts (train)','kl_bits']:.3f} bits）
與打亂標籤對齊後得到的數值（平均 {klv_i.loc['SPY: up vs down posts (train)','null_mean']:.3f}、{klv_i.loc['QQQ: up vs down posts (train)','null_mean']:.3f}）沒有差別
（p = {klv_i.loc['SPY: up vs down posts (train)','p_value']:.2f}、{klv_i.loc['QQQ: up vs down posts (train)','p_value']:.2f}）：
即使在訓練集內，兩類貼文的整體用詞也無法區分。相對地，測試期間與訓練期間的用詞差異（{klv_i.loc['test period vs train period','kl_bits']:.3f} bits）
高於隨機抽日的虛無分布（平均 {klv_i.loc['test period vs train period','null_mean']:.3f}，p = {klv_i.loc['test period vs train period','p_value']:.2f}），
表示貼文主題會隨時間改變，訓練期間學到的詞彙到了測試期間不一定還出現或還有相同含義。</p>

<h3>4.9　門檻敏感度</h3>
{t_sens}
<div class="cap"><b>表 12</b>　<span class="tag">實驗結果</span>把兩個門檻同時乘上 0.5、1、2 後重跑完整流程（重新標記、重新在驗證集選 C）。
格內為測試 Macro‑F1，括號為 κ；測試集 {n_test:,} 則。中間一組為主要設定。</div>
<p>改變門檻會改變類別比例與多數類別基準的分數，但 SVM 與 FinBERT 的 κ 都落在 {kap_min:+.3f} 到 {kap_max:+.3f} 之間，結論不變。</p>

<h3>4.10　SVM 權重最高的詞</h3>
{t_feat}
<div class="cap"><b>表 13</b>　<span class="tag">實驗結果</span>SVM unigram 模型中，up 與 down 類別權重最高的詞。</div>
<p>這些詞多為特定時期的人名、事件與話題（例如 elon、tiktok、iran、canada、gulf），而不是與市場方向有穩定關係的用語。
模型記住的是「訓練期間哪些話題剛好出現在漲或跌的日子」，這類關聯到了測試期間不再成立，與 4.8 節的用詞漂移結果一致。</p>

<h2>5　討論</h2>
<p><b>結果的解讀。</b>在 proposal 設定的任務下（不篩選主題的全部貼文、30 分鐘方向、三分類），文字內容沒有顯示出樣本外的預測能力；
SVM 不優於未經訓練的 FinBERT 對應，兩者都不優於亂猜。這與「個別重大貼文會推動市場」並不矛盾：2025‑04‑09 13:18（美東）宣布對多數國家暫緩 90 天關稅的貼文，
其後 30 分鐘 SPY 上漲 {big.spy_ret:.1%}、QQQ 上漲 {big.qqq_ret:.1%}，是本資料集中最大的盤中報酬。但這類貼文極少，絕大多數貼文是政治、人事背書、轉貼新聞與日常內容，與 30 分鐘內的指數方向無關，稀少的訊號被大量無關貼文稀釋。</p>
<p><b>為什麼分數會低於亂猜。</b>主要有兩個機制，都與時間有關而非程式錯誤：(1) 標籤分布漂移使「訓練集多數類別」在測試期間變成最少見的類別，
而近半數測試貼文（無文字）依規則被指定為這個類別；(2) SVM 學到的是訓練期間話題與漲跌的偶然關聯，在測試期間失效。</p>

<h2>6　實作決定與限制</h2>
<p><span class="tag">實作決定</span>以下設定 proposal 沒有明訂，是實作時補上的，請組員確認是否符合原意；全部集中在 <code>src/config.py</code>，修改後可整個重跑。</p>
<ul>
<li><b>行情來源</b>：proposal 未指定盤中行情來源。Yahoo Finance 的 30 分鐘以下資料只提供最近 60 天，無法涵蓋 2025 年，因此改用 Hugging Face 上的第三方 1 分鐘資料，並以 Yahoo 日線核對（2.2 節）。這不是交易所官方資料。</li>
<li><b>門檻</b>：盤中 ±{th_i:.2f}%、盤外 ±{th_o:.2f}%，為實作時設定的固定值；兩者不同是因為盤外報酬跨越隔夜，波動幅度比 30 分鐘大。門檻不是在測試集上調出來的，敏感度見 4.9 節。</li>
<li><b>切分日期</b>：trade_date ≤ 2025‑08‑31 為訓練、2025‑09‑01 至 10‑31 為驗證、之後為測試。</li>
<li><b>「無文字」的定義</b>：除了原始內容為空的貼文，只含連結或 RT 標記的貼文（{n_link:,} 則）也歸為無文字，沒有使用連結網域或網址中的字詞。</li>
<li><b>SVM 設定</b>：<code>class_weight="balanced"</code>；以驗證集 Macro‑F1 選 C；測試用模型不併入驗證集重訓。</li>
<li><b>15:30 之後的盤中貼文</b>（{late} 則）：發文後 30 分鐘超過收盤時間，使用盤後成交價，而不是截到收盤價。</li>
<li><b>研究期間</b>：以美東時間的發文日期界定 2025 年。</li>
</ul>
<p>限制：</p>
<ul>
<li><b>盤外標籤包含發文前的價格變動。</b>依 proposal 的定義，盤外報酬從最近一次收盤算起；一則早上 9:25 的貼文，其標籤大部分由發文前的隔夜走勢決定。這個標籤衡量的是「貼文與那段期間行情的關聯」，不是嚴格的發文後反應。</li>
<li><b>有效樣本數小。</b>同一交易日的盤外貼文共用同一個標籤，測試集實際上只有 {d_test} 個交易日的獨立資訊，信賴區間很寬。</li>
<li><b>只有一年、一種市場環境</b>，且測試期間（2025 年 11–12 月）與訓練期間的市場狀態不同；單一次時間切分的結果不一定能推論到其他期間。</li>
<li><b>行情資料與官方收盤價的差距</b>在波動劇烈的日子可達數十 bp（2.2 節），少數盤外標籤可能因此不同。</li>
<li><b>貼文時間只精確到分鐘</b>，且資料集來自第三方存檔（Trump's Truth），可能有缺漏。</li>
<li><b>FinBERT 以財經新聞語料訓練</b>，用在政治貼文屬於領域外推論；其情緒類別對應到漲跌是 proposal 的設定，並非模型原本的用途。</li>
</ul>

<h2>7　結論與後續</h2>
<h3>7.1　結論</h3>
<p>對應 proposal 的三項預期成果：(1) 已建立配對 Truth Social 貼文與 SPY、QQQ 短期報酬的資料集（{n_all:,} 則，<code>data/posts_labeled_2025.csv</code>）；
(2) 已訓練 SPY 與 QQQ 各自的 TF‑IDF＋Linear SVM 模型；(3) SVM 與 FinBERT 在兩個標的上的表現差距很小且方向不一致
（測試 Macro‑F1：SPY 為 SVM {S('SPY','all','SVM unigram','macro_f1'):.3f} 對 FinBERT {S('SPY','all','FinBERT','macro_f1'):.3f}；
QQQ 為 SVM {S('QQQ','all','SVM unigram','macro_f1'):.3f} 對 FinBERT {S('QQQ','all','FinBERT','macro_f1'):.3f}），
兩者都沒有超過亂猜；加入 bigram 沒有改善。就本實驗的設定而言，答案是否定的：未篩選的川普貼文文字無法預測 SPY、QQQ 的 30 分鐘漲跌方向。</p>
<h3>7.2　後續建議</h3>
<p><span class="tag">後續建議</span>以下尚未執行，僅供討論：</p>
<ul>
<li>先篩出與經濟、貿易、關稅、聯準會相關的貼文再建模，檢驗訊號是否只存在於這個子集。</li>
<li>把預測目標從方向改為波動幅度（發文後 |報酬| 是否異常放大），事件型貼文對波動的影響可能比對方向更穩定。</li>
<li>盤外貼文改用「發文後第一筆可用價格」起算，移除發文前價格變動造成的標籤汙染。</li>
<li>以 walk‑forward（滾動視窗）取代單一次切分，並延伸到 2024 與 2026 年，以取得更多獨立交易日。</li>
<li>對只有連結的貼文，加入連結網域或標題文字作為特徵。</li>
</ul>

<h2>附錄　重現方式與檔案</h2>
<div class="left"><p>完整流程與每個檔案的說明見專案資料夾的 <code>README.md</code>。依序執行 <code>src/01_fetch_posts.py</code> 至 <code>src/09_build_report.py</code>（或 <code>bash run_all.sh</code>）即可重現本報告的所有數字；
隨機種子固定為 {cfg.SEED}。本報告所有表格與圖均由 <code>results/</code> 內的 CSV 自動產生。</p>
<p>資料與模型來源：貼文 <code>huggingface.co/datasets/{cfg.POSTS_REPO}</code>；行情 <code>huggingface.co/datasets/{cfg.PRICES_REPO}</code>；
FinBERT <code>huggingface.co/{cfg.FINBERT_MODEL}</code>；核對用日線 Yahoo Finance。</p></div>
</body></html>"""

    out_html = REPORT_DIR / "IRTM_Final_Report.html"
    out_html.write_text(html, encoding="utf-8")
    print("wrote", out_html)

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed -> open the HTML in a browser and print to PDF")
        return
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(out_html.as_uri())
        page.pdf(path=str(REPORT_DIR / "IRTM_Final_Report.pdf"), format="A4", print_background=True,
                 display_header_footer=True, header_template="<span></span>",
                 footer_template='<div style="font-size:7.5pt;color:#777;width:100%;text-align:center;">'
                                 'IRTM Final Project · 第十七組 · <span class="pageNumber"></span> / '
                                 '<span class="totalPages"></span></div>',
                 margin=dict(top="17mm", bottom="17mm", left="16mm", right="16mm"))
        browser.close()
    print("wrote", REPORT_DIR / "IRTM_Final_Report.pdf")


if __name__ == "__main__":
    main()
