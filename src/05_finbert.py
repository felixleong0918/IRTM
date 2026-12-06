"""Step 5 - FinBERT sentiment for every post that has text (comparison baseline).

FinBERT (ProsusAI/finbert) is used as-is, with no fine-tuning on our labels.
Its three sentiment classes are later mapped to the three price classes:
    positive -> up,  negative -> down,  neutral -> flat

Input : data/posts_2025.parquet
Output: data/finbert_scores.parquet (truth_id, p_positive, p_negative, p_neutral)

Runs on CPU in roughly 10-20 minutes; a GPU is used automatically if present.
This step does not depend on prices or labels, so it can run at any time after
step 1.
"""
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config as cfg

BATCH = 16
MAX_LEN = 512          # BERT limit; longer posts are truncated


def main():
    posts = pd.read_parquet(cfg.DATA / "posts_2025.parquet")
    posts = posts[posts.has_text][["truth_id", "text_clean"]]
    # sort by length so each batch needs little padding
    posts = posts.assign(n=posts.text_clean.str.len()).sort_values("n").reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.FINBERT_MODEL, revision=cfg.FINBERT_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.FINBERT_MODEL, revision=cfg.FINBERT_REVISION).to(device).eval()
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}
    print("device:", device, "| labels:", id2label, "| posts:", len(posts))

    rows, n_trunc = [], 0
    with torch.no_grad():
        for i in range(0, len(posts), BATCH):
            texts = posts.text_clean.iloc[i:i + BATCH].tolist()
            enc = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            n_trunc += int((enc["attention_mask"].sum(1) == MAX_LEN).sum())
            probs = torch.softmax(model(**enc.to(device)).logits, dim=-1).cpu().numpy()
            rows.append(probs)
            if (i // BATCH) % 20 == 0:
                print(f"  {i}/{len(posts)}", flush=True)

    import numpy as np
    probs = np.vstack(rows)
    out = pd.DataFrame({"truth_id": posts.truth_id})
    for i, lab in id2label.items():
        out[f"p_{lab}"] = probs[:, i]
    out.to_parquet(cfg.DATA / "finbert_scores.parquet", index=False)
    print(f"posts hitting the {MAX_LEN}-token limit (truncated): {n_trunc}")
    print(out[["p_positive", "p_negative", "p_neutral"]].idxmax(axis=1).value_counts().to_string())


if __name__ == "__main__":
    main()
