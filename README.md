# 基於川普 Truth Social 貼文的美股短期漲跌預測

資訊檢索與文字探勘導論（IRTM）Final Project　第十七組
資管三 林宇婕、資管四 梁德銘、資管四 張佑丞、資管四 林志欣

這個資料夾是 proposal 的完整實作：資料下載、貼文與行情配對、標籤建立、TF‑IDF＋Linear SVM、FinBERT 與多數類別基準、評估、報告。
實驗報告在 `report/IRTM_Final_Report.pdf`，本文件說明每個檔案是什麼、每一步怎麼定義、怎麼重跑。

---

## 1. 一段話結論

在測試集（1,238 則貼文、40 個交易日，trade_date 2025‑11‑03 至 2026‑01‑02）上，**沒有任何方法顯示出可靠的預測能力**。

| 標的 | 方法 | Accuracy | Macro‑F1 | Cohen's κ |
|---|---|---|---|---|
| SPY | Majority（多數類別） | 0.170 | 0.097 | 0.000 |
| SPY | FinBERT | 0.267 | 0.236 | −0.015 |
| SPY | SVM unigram | 0.215 | 0.211 | −0.062 |
| SPY | SVM unigram+bigram | 0.211 | 0.206 | −0.074 |
| QQQ | Majority（多數類別） | 0.237 | 0.128 | 0.000 |
| QQQ | FinBERT | 0.200 | 0.188 | −0.067 |
| QQQ | SVM unigram | 0.350 | 0.247 | −0.066 |
| QQQ | SVM unigram+bigram | 0.350 | 0.247 | −0.066 |

* 評分條件：三分類（up / flat / down），測試集全部貼文，無文字貼文一律預測訓練集多數類別。數字來自 `results/metrics.csv`（`split=test, subset=all`）。
* 參考值：均勻亂猜的 Macro‑F1 期望值約 0.32、κ = 0（`results/random_reference.csv`）。所有方法的 Macro‑F1 都低於這個值，κ 都不大於 0。
* 加入 bigram 沒有改善。QQQ 的 SVM 在驗證集選到最小的 C，退化成對所有有文字貼文都預測 up 的常數預測器。
* 只看盤中貼文（230 則、33 個交易日）時 Macro‑F1 為 0.282–0.380，但 κ 的 95% 信賴區間都包含 0。
* 多數類別基準特別低，是因為訓練期間最常見的 down 在測試期間變成最少見的類別（標籤分布漂移）。

完整的表格、信賴區間、PR curve、precision@k、KL divergence 與限制，請看報告。

---

## 2. 資料夾結構

```
IRTM_Final_Project_G17/
├── README.md                      本文件
├── requirements.txt               套件版本
├── run_all.sh                     一鍵重跑整個流程
├── IRTM_Proposal.pdf              原始 proposal
├── report/
│   ├── IRTM_Final_Report.pdf      實驗報告（11 頁）
│   └── IRTM_Final_Report.html     報告的 HTML 原始檔（由 09 產生）
├── src/
│   ├── config.py                  所有實驗設定（期間、門檻、切分日期、C 的格點…）
│   ├── 01_fetch_posts.py          下載貼文、篩選 2025 年、清理文字
│   ├── 02_fetch_prices.py         下載 SPY / QQQ 1 分鐘行情
│   ├── 03_build_labels.py         貼文與行情配對、建立漲跌標籤、切分資料
│   ├── 04_train_svm.py            TF‑IDF＋Linear SVM（unigram 與 unigram+bigram）
│   ├── 05_finbert.py              FinBERT 情緒分數
│   ├── 06_evaluate.py             所有評估指標與圖
│   ├── 07_threshold_sensitivity.py  門檻敏感度分析
│   ├── 08_check_prices.py         用 Yahoo Finance 日線核對行情（選用）
│   └── 09_build_report.py         由 results/ 產生報告 PDF
├── data/
│   ├── posts_2025.parquet         2025 年貼文（清理後，尚未配對）
│   ├── prices_1min.parquet        SPY / QQQ 1 分鐘 K 棒，2024‑12 至 2026‑01
│   ├── posts_labeled_2025.csv     ★ 成果 1：貼文 × 報酬 × 標籤的資料集（Excel 可直接開）
│   ├── posts_labeled_2025.parquet 同上，parquet 格式（程式讀這個）
│   └── finbert_scores.parquet     每則有文字貼文的 FinBERT 三類機率
└── results/
    ├── metrics.csv                主要結果表
    ├── …（其餘見第 6 節）
    └── figures/                   報告用的四張圖
```

`data/raw/` 是下載暫存區，沒有放進這個資料夾；重跑時 01、02 會自動重新下載。

---

## 3. 如何執行

### 3.1 只想看結果
直接開 `report/IRTM_Final_Report.pdf`。要自己查數字就開 `results/*.csv`，要看資料集就開 `data/posts_labeled_2025.csv`。

### 3.2 重跑整個流程

```bash
cd IRTM_Final_Project_G17
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium        # 只有產生 PDF 報告（步驟 9）需要
bash run_all.sh
```

各步驟也可以單獨執行（要在 `src/` 目錄下）：

```bash
cd src
python3 03_build_labels.py
```

| 步驟 | 需要網路 | 大約時間 | 備註 |
|---|---|---|---|
| 01 貼文 | 是（Hugging Face，15 MB） | 數秒 | |
| 02 行情 | 是（Hugging Face，14 個檔各約 350–450 MB） | 視網速，約 1–10 分鐘 | 每個月份檔過濾出 SPY、QQQ 後就刪除，最後只留約 10 MB。加 `--keep-raw` 可保留原檔 |
| 03 標籤 | 否 | 數秒 | |
| 04 SVM | 否 | 約 10 秒 | |
| 05 FinBERT | 第一次要下載模型（數百 MB） | CPU 約 5–20 分鐘 | 有 CUDA GPU 會自動使用。與 02–04 無關，01 跑完就能跑 |
| 06 評估 | 否 | 約 30 秒 | 含 2,000 次 bootstrap |
| 07 敏感度 | 否 | 約 30 秒 | |
| 08 核對行情 | 是（Yahoo Finance） | 數秒 | 選用，失敗不影響其他步驟 |
| 09 報告 | 否 | 數秒 | 需要 playwright＋Chromium 與繁體中文字型；沒有 playwright 時只會輸出 HTML，可用瀏覽器列印成 PDF |

資料集與模型都固定在特定 revision（`config.py` 的 `*_REVISION`），隨機種子固定為 0，重跑應得到相同數字。
貼文資料集每週更新；如果想用最新版，把 `POSTS_REVISION` 改成 `"main"`。

---

## 4. 每一步在做什麼

### 4.1 貼文（`01_fetch_posts.py`）

* 來源：Hugging Face `Cameronk199/donald-trump-truth-social-posts`，子集 `full_archive_posts`（proposal 指定）。
* 使用欄位：`created_at_utc`（發文時間，精確到分鐘）、`content_text`、`post_type`（original / quote / reblog）。
* 時間換算成美東時間（`America/New_York`，自動處理日光節約時間），取美東 2025‑01‑01 00:00 至 2025‑12‑31 23:59，共 **6,454 則**
  （original 5,867、quote 292、reblog 295）。
* 文字清理（`text_clean`）：移除 URL、移除開頭的 `RT:` 或 `RT @帳號`、合併空白。
* `has_text`：清理後至少還有一個兩個字母以上的英文單詞。有文字 3,464 則；無文字 2,990 則，其中 1,500 則原始內容為空（純圖片／影片），
  1,490 則只有連結或 RT 標記。

### 4.2 行情（`02_fetch_prices.py`）

* 來源：Hugging Face `mito0o852/OHLCV-1m`（美股 1 分鐘 OHLCV，資料集說明其原始來源為 Finnhub，含盤前盤後）。
* 為什麼不用 Yahoo Finance：Yahoo 的 30 分鐘以下 K 棒只提供最近 60 天，抓不到 2025 年。
* 下載 2024‑12 到 2026‑01（前後各多一個月：1 月 1 日的貼文需要 2024 年最後一個收盤價，12 月 31 日收盤後的貼文需要 2026 年第一個開盤）。
* K 棒的 `timestamp` 是該分鐘的**起始時間**（UTC）。

### 4.3 配對與標籤（`03_build_labels.py`）

**價格取法。**「時間 T 的價格」＝ 起始時間早於 T 的最後一根 K 棒的收盤價，也就是 T 之前最後一筆可用價格。
若這個價格距離 T 超過 5 分鐘（`MAX_STALE_MIN`），該貼文記為無法配對。實際結果：**無法配對 0 則**。

**交易時段。** 用 `pandas_market_calendars` 的 NYSE 行事曆判斷，會處理假日（例如 2025‑01‑09 國殤日休市）與 13:00 提早收盤日
（2025‑07‑03、11‑28、12‑24）。

| 貼文類型 | 判斷方式 | 報酬定義 | 則數 |
|---|---|---|---|
| 盤中 intraday | 發文那一分鐘 NYSE 正常時段開盤中 | 價格(t＋30 分) ÷ 價格(t) − 1 | 1,617 |
| 盤外 offhours | 其餘：開盤前 897、收盤後 2,095、週末／休市日 1,845 | 價格(下次開盤＋30 分) ÷ 價格(最近一次收盤) − 1 | 4,837 |

* 盤中的 價格(t) 是發文那一分鐘**之前**的最後成交價，不含發文後的資訊。
* 「最近一次收盤」取收盤前最後一根 K 棒（一般日為 15:59）的收盤價；「下次開盤＋30 分」一般日為 10:00 的價格。
* 發文時間在 15:30 之後的盤中貼文（102 則），發文後 30 分鐘會超過 16:00，此時使用盤後成交價。

**標籤。** 報酬 > ＋θ → `up`；報酬 < −θ → `down`；其餘 → `flat`。SPY、QQQ 各自標記。

| 時段 | θ | 理由 |
|---|---|---|
| 盤中 | ±0.05% | 30 分鐘報酬 |
| 盤外 | ±0.15% | 跨越隔夜，波動幅度較大 |

門檻是事先設定的固定值（`config.THRESHOLDS`），不是用測試集調出來的；改成 0.5 倍或 2 倍的結果見 `results/threshold_sensitivity.csv`。

**trade_date。** 報酬實現的交易日：盤中貼文為當日，盤外貼文為下一個交易日。

### 4.4 資料切分

依 trade_date 先後切分，同一交易日的貼文一定在同一組（同一天的盤外貼文共用同一段報酬，拆開會造成洩漏）。

| 資料集 | trade_date | 交易日數 | 貼文數 | 其中有文字 |
|---|---|---|---|---|
| train | 2025‑01‑02 – 2025‑08‑29 | 165 | 4,242 | 2,297 |
| val | 2025‑09‑02 – 2025‑10‑31 | 44 | 974 | 513 |
| test | 2025‑11‑03 – 2026‑01‑02 | 40 | 1,238 | 654 |

### 4.5 TF‑IDF＋Linear SVM（`04_train_svm.py`）

* `TfidfVectorizer`：小寫化、`sublinear_tf=True`、`min_df=2`、`max_df=0.9`、只取英文字詞。**詞彙表與 IDF 只用訓練集建立**。
* `LinearSVC(class_weight="balanced")`，SPY、QQQ 各一個模型。
* 比較兩種設定：unigram（5,021 個特徵）與 unigram+bigram（21,073 個特徵）。
* C 的格點：0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10；以**驗證集 Macro‑F1** 選定（同分時取較小的 C）。
* 測試用的模型只用訓練集擬合，不併入驗證集重訓。
* 無文字貼文不進 SVM，直接給訓練集的多數類別。

選定結果（`results/svm_selected.csv`）：SPY 兩種設定都是 C = 0.1；QQQ 兩種設定都是 C = 0.001。

### 4.6 FinBERT（`05_finbert.py`）

* 模型：`ProsusAI/finbert`，不做微調，輸入 `text_clean`，超過 512 tokens 截斷（3,464 則中有 14 則被截斷）。
* 對應：positive → up、negative → down、neutral → flat（proposal 設定）。
* 無文字貼文同樣給訓練集的多數類別。

### 4.7 評估（`06_evaluate.py`）

三種方法用**同一批測試貼文**評分，並分成四個子集呈現：`all`（全部）、`intraday`（盤中）、`offhours`（盤外）、`has_text`（只含有文字貼文）。

| 指標 | 說明 | 在這個任務上有沒有用 |
|---|---|---|
| Accuracy、Macro‑F1、混淆矩陣 | proposal 指定 | 必要。但 Accuracy 會被類別占比左右 |
| **Cohen's κ** | 扣除隨機一致後的一致程度，0 = 與亂猜無異 | **有用**，類別不平衡且會漂移時比 Accuracy 可靠 |
| **Precision–Recall curve、Average Precision** | 把 up、down 各自當 one‑vs‑rest，依模型分數排序 | **有用**，可檢查「最有把握的預測是否比較準」；隨機排序的 AP ＝ 類別占比 |
| **Precision@k**（k = 10, 20, 50, 100） | 分數最高的 k 則中實際為該類的比例 | **部分有用**。前 k 則常集中在少數交易日，所以同時列出涵蓋的交易日數 |
| **KL divergence** | 兩個機率分布的差異（bits） | **作為診斷有用**：量化標籤分布漂移、用詞分布差異。不是分類表現指標；「真實 vs 預測標籤分布」的 KL 參考價值低 |
| 信賴區間 | 以**交易日**為單位重抽的 bootstrap（2,000 次） | 同一天的貼文不獨立，有效樣本數接近交易日數（40）而不是貼文數 |

排序類指標（PR、AP、P@k）只在有文字的測試貼文（654 則）上計算，因為無文字貼文沒有模型分數。
SVM 用該類別的 decision score，FinBERT 用 positive／negative 的機率。

KL divergence 的三種用法：
1. `kl_label_shift.csv`：KL(驗證或測試的標籤分布 ‖ 訓練的標籤分布)。
2. `kl_vocabulary.csv`：以訓練集詞彙表建立加一平滑的 unigram 分布，比較 (a) 上漲前 vs 下跌前貼文的用詞，(b) 測試／驗證期間 vs 訓練期間的用詞。
   每個比較都附虛無分布（(a) 把標籤沿時間循環位移 200 次；(b) 隨機抽相同數量的交易日 200 次），用來判斷觀察到的 KL 是否只是抽樣雜訊。
3. `kl_prediction.csv`：KL(測試集真實標籤分布 ‖ 各方法的預測標籤分布)。

### 4.8 門檻敏感度（`07_threshold_sensitivity.py`）

把兩個門檻同時乘上 0.5、1、2，重新標記、重新在驗證集選 C、重新評分。SVM 與 FinBERT 的 κ 都落在 −0.169 到 +0.075 之間，結論不變。

### 4.9 行情核對（`08_check_prices.py`，選用）

行情來自第三方資料集，所以用 Yahoo Finance 日線逐日核對 291 個交易日的開盤價與收盤價：開盤價差距中位數 0.00 bp、最大 1.9 bp；
收盤價差距中位數約 0.7 bp、第 99 百分位約 10 bp；最大 96 bp 出現在 2025‑04‑09 的 SPY（收盤前一分鐘劇烈波動）。
逐日結果在 `results/price_check_vs_yahoo.csv`。

### 4.10 報告（`09_build_report.py`）

讀 `results/*.csv` 與 `results/figures/*.png` 產生 HTML 再轉成 PDF。報告裡的數字都是程式從結果檔讀出來的；
如果重跑後結果改變到與文字敘述矛盾（例如某個 κ 變成顯著大於 0），腳本裡的 `assert` 會直接報錯，提醒要改寫敘述。

---

## 5. 資料集欄位（`data/posts_labeled_2025.csv`）

一列是一則貼文，共 6,454 列。

| 欄位 | 說明 |
|---|---|
| `truth_id` | Truth Social 貼文 ID |
| `created_at_utc`, `created_at_et` | 發文時間（UTC／美東） |
| `post_type` | original / quote / reblog |
| `content_text` | 原始文字 |
| `text_clean` | 移除 URL 與 RT 標記後的文字（模型的輸入） |
| `has_text` | 是否有文字（見 4.1） |
| `raw_empty` | 原始內容是否為空 |
| `session` | intraday / offhours |
| `session_detail` | intraday / pre-market / after-close / weekend/holiday |
| `trade_date` | 報酬實現的交易日 |
| `ret_start_utc`, `ret_end_utc` | 報酬的起點與終點時間 |
| `split` | train / val / test |
| `paired_all` | SPY 與 QQQ 是否都配對成功（本資料全部為 True） |
| `spy_p0`, `spy_p1` | SPY 起點與終點價格 |
| `spy_ret` | SPY 報酬（小數，0.001 = 0.1%） |
| `spy_label` | SPY 標籤：up / flat / down |
| `spy_paired` | SPY 是否配對成功 |
| `qqq_*` | QQQ 的對應欄位 |
| `truth_url`, `source_url` | 原始貼文與存檔連結 |

---

## 6. `results/` 檔案

| 檔案 | 內容 |
|---|---|
| `metrics.csv` | **主要結果**。ticker × split（val/test）× subset × method 的 Accuracy、Macro‑F1、κ、各類別 precision/recall/F1；test 另有 95% CI 以及與多數類別基準差距的 CI |
| `random_reference.csv` | 亂猜（均勻／依訓練集比例）的 Accuracy、Macro‑F1 期望值，作為參考 |
| `confusion_matrices.csv` | 測試集混淆矩陣（長表格式） |
| `svm_grid.csv` | 每個 (ticker, n‑gram, C) 的驗證集分數 |
| `svm_selected.csv` | 每個 (ticker, n‑gram) 選到的 C |
| `svm_predictions.parquet` | SVM 在 val、test 的預測與三類 decision score |
| `svm_top_features.csv` | 每個類別權重最高的 20 個詞 |
| `pr_average_precision.csv` | up、down 的 Average Precision 與類別占比 |
| `precision_at_k.csv` | Precision@k 與前 k 則涵蓋的交易日數 |
| `kappa_between_methods.csv` | 方法兩兩之間的 κ 與預測一致比例 |
| `kl_label_shift.csv` | 標籤分布漂移的 KL |
| `kl_vocabulary.csv` | 用詞分布的 KL 與虛無分布 |
| `kl_prediction.csv` | 真實 vs 預測標籤分布的 KL |
| `threshold_sensitivity.csv` | 三組門檻下的測試表現 |
| `label_distribution.csv` | 各資料集、各時段的標籤數量 |
| `pairing_summary.csv` | 各時段的貼文數與無法配對數 |
| `price_check_vs_yahoo.csv` | 與 Yahoo 日線逐日核對 |
| `figures/label_distribution.png` | 圖 1：標籤比例 |
| `figures/macro_f1_by_method.png` | 圖 2：Macro‑F1 與信賴區間 |
| `figures/confusion_matrices.png` | 圖 3：混淆矩陣 |
| `figures/pr_curves.png` | 圖 4：PR 曲線 |

---

## 7. 與 proposal 的對應

| proposal 內容 | 實作位置 | 狀態 |
|---|---|---|
| 使用 HF Truth Social 資料集 `full_archive_posts`，2025 年 | `01_fetch_posts.py` | 完成 |
| 擷取文字、時間、類型，換算美東時間 | `01_fetch_posts.py` | 完成 |
| 與 SPY、QQQ 盤中行情配對 | `02`、`03` | 完成 |
| 盤中：發文前最後一筆價格 → 發文後 30 分鐘 | `03_build_labels.py` | 完成 |
| 盤外：最近一次收盤 → 下次開盤後 30 分鐘 | `03_build_labels.py` | 完成 |
| 依門檻標記上漲／下跌／持平 | `03_build_labels.py`、`config.THRESHOLDS` | 完成（門檻值為實作時設定） |
| 盤中與盤外結果分開呈現 | `metrics.csv` 的 `subset`、報告 4.2 節 | 完成 |
| 記錄無法配對的樣本數 | `pairing_summary.csv` | 完成（0 則） |
| 按交易日順序切分，同一交易日同組 | `03_build_labels.py` | 完成 |
| 訓練集建 TF‑IDF；SPY、QQQ 各一個 Linear SVM | `04_train_svm.py` | 完成 |
| 驗證集調 C；比較 unigram 與加入 bigram | `04_train_svm.py` | 完成 |
| FinBERT 正面／負面／中性對應漲／跌／持平 | `05`、`06` | 完成 |
| 多數類別基準；無文字貼文採多數類別 | `06_evaluate.py` | 完成 |
| Accuracy、Macro‑F1、混淆矩陣 | `06_evaluate.py` | 完成 |
| 額外：PR curve、precision@k、κ、KL divergence | `06_evaluate.py` | 完成 |

---

## 8. 需要組員確認的實作決定

proposal 沒有明訂下面這些細節，是實作時補上的。全部都在 `src/config.py` 或對應腳本開頭，改完重跑 `run_all.sh` 即可。

1. **行情來源**用的是 Hugging Face 上的第三方 1 分鐘資料（不是交易所官方資料），已用 Yahoo 日線核對。
2. **門檻** θ：盤中 ±0.05%、盤外 ±0.15%。
3. **切分日期**：8 月底以前訓練、9–10 月驗證、11 月以後測試。
4. **只有連結或 RT 標記的貼文（1,490 則）算作無文字**，沒有使用連結網域或網址裡的字。
5. **SVM** 使用 `class_weight="balanced"`，用驗證集 Macro‑F1 選 C，測試用模型不併入驗證集重訓。
6. **15:30 之後的盤中貼文**使用盤後成交價當作「發文後 30 分鐘」的價格。
7. **2025 年**以美東時間的發文日期界定。

---

## 9. 已知限制

* **盤外標籤包含發文前的價格變動。** 盤外報酬從最近一次收盤算起，早上 9:25 的貼文，其標籤大部分由發文前的隔夜走勢決定。這是 proposal 的定義。
* **有效樣本數小。** 同一交易日的盤外貼文共用同一個標籤，測試集實際上只有 40 個交易日的獨立資訊。
* **只有一年、單一次時間切分**，測試期間（2025 年 11–12 月）的市場狀態與訓練期間不同。
* **行情與官方收盤價的差距**在波動劇烈的日子可達數十 bp，少數盤外標籤可能因此不同。
* **貼文時間只精確到分鐘**；貼文資料集來自第三方存檔（Trump's Truth），可能有缺漏。
* **FinBERT 是用財經新聞訓練的**，套用在政治貼文屬於領域外使用。

---

## 10. 資料來源

| 用途 | 來源 | 固定版本 |
|---|---|---|
| 貼文 | https://huggingface.co/datasets/Cameronk199/donald-trump-truth-social-posts | `4bbddc1379…` |
| 1 分鐘行情 | https://huggingface.co/datasets/mito0o852/OHLCV-1m | `776328445b…` |
| FinBERT | https://huggingface.co/ProsusAI/finbert | `0bc2ac10dd…` |
| 核對用日線 | Yahoo Finance chart API | – |
| 交易日曆 | `pandas_market_calendars`（NYSE） | 5.6.1 |

貼文資料集標示 `license: other`，其說明提到資料不附帶轉授權；`data/` 內的貼文文字與行情僅供本課程專案使用，若要公開發布（例如放上 GitHub）請先確認來源條款。

執行環境：Python 3.13，套件版本見 `requirements.txt`。
