#!/usr/bin/env python3
"""
predict_from_embedding_model.py
--------------------------------
Make predictions from a trained classifier on sentence-transformer embeddings
and choose positives by:
  - fixed threshold, OR
  - Top-K, OR
  - Top-p% (percent of the test set)

Outputs a CSV with the original columns plus:
  pred_proba (P(y=1)), pred_label (0/1), selector, threshold, k, p_percent.

Examples
--------
# Threshold 0.35
python predict_from_embedding_model.py \
  --in /path/test_issues.csv \
  --text-cols title description \
  --label-col is_cup \
  --embed-model intfloat/e5-small-v2 \
  --model /path/model.joblib \
  --selector threshold --threshold 0.35 \
  --out /path/preds_test.csv

# Top-K (take the 25 highest scores)
python predict_from_embedding_model.py \
  --in /path/test_issues.csv \
  --text-cols title description \
  --label-col is_cup \
  --embed-model intfloat/e5-small-v2 \
  --model /path/model.joblib \
  --selector topk --k 25 \
  --out /path/preds_test.csv

# Top-p% (take the top 1.7% by score; p_percent is a percent, not a fraction)
python predict_from_embedding_model.py \
  --in /path/test_issues.csv \
  --text-cols title description \
  --label-col is_cup \
  --embed-model intfloat/e5-small-v2 \
  --model /path/model.joblib \
  --selector topp --p 1.7 \
  --out /path/preds_test.csv

Notes
-----
- If you already computed embeddings separately, you can pass them with --X and (optionally) --y.
  In that case the script still needs --in to copy the original columns into the output.
- The classifier should be an sklearn model saved with joblib that supports predict_proba.
"""

import argparse
import os
import sys
import math
import logging
from typing import List, Optional

import numpy as np
import pandas as pd

def setup_logger(verbosity: int = 1):
    level = logging.INFO if verbosity == 1 else logging.DEBUG if verbosity >= 2 else logging.WARNING
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(message)s",
        level=level,
        datefmt="%H:%M:%S",
    )

def load_embeddings_from_csv(df: pd.DataFrame, text_cols: List[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        logging.error("sentence-transformers is required to embed from text. pip install sentence-transformers")
        raise

    model = SentenceTransformer(model_name)
    texts = (df[text_cols[0]].fillna("").astype(str) if len(text_cols) == 1
             else (df[text_cols[0]].fillna("").astype(str) + " [SEP] " + df[text_cols[1]].fillna("").astype(str)))

    logging.info(f"Encoding {len(df)} rows with '{model_name}'...")
    emb = model.encode(texts.tolist(), batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    return np.asarray(emb)

def choose_labels(probas: np.ndarray, selector: str,
                  threshold: Optional[float] = None,
                  k: Optional[int] = None,
                  p_percent: Optional[float] = None) -> np.ndarray:
    n = len(probas)
    order = np.argsort(-probas)  # descending

    if selector == "threshold":
        if threshold is None:
            threshold = 0.5
        labels = (probas >= float(threshold)).astype(int)
        logging.info(f"Selector=threshold, threshold={threshold:.4f}, positives={labels.sum()}/{n}")
        return labels

    elif selector == "topk":
        if k is None:
            raise ValueError("--selector topk requires --k")
        k = int(k)
        if k < 0:
            raise ValueError("--k must be >= 0")
        k = min(k, n)
        labels = np.zeros(n, dtype=int)
        if k > 0:
            labels[order[:k]] = 1
        logging.info(f"Selector=topk, k={k}, positives={labels.sum()}/{n}")
        return labels

    elif selector == "topp":
        if p_percent is None:
            raise ValueError("--selector topp requires --p (percent of rows to mark positive)")
        if p_percent < 0:
            raise ValueError("--p (percent) must be >= 0")
        k = int(math.ceil((p_percent / 100.0) * n))
        k = min(max(k, 0), n)
        labels = np.zeros(n, dtype=int)
        if k > 0:
            labels[order[:k]] = 1
        logging.info(f"Selector=topp, p={p_percent:.3f}%, k={k}, positives={labels.sum()}/{n}")
        return labels

    else:
        raise ValueError(f"Unknown selector: {selector}")

def main():
    ap = argparse.ArgumentParser(description="Predict and select positives by threshold / top-K / top-p%")
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV with test issues (for text + metadata)")
    ap.add_argument("--text-cols", nargs="+", default=["title", "description"], help="Text columns (1 or 2).")
    ap.add_argument("--label-col", default=None, help="Ground-truth label column (optional; copied to true_label).")
    ap.add_argument("--X", default=None, help="Optional .npy with precomputed embeddings for the rows in --in")
    ap.add_argument("--y", default=None, help="Optional .npy with true labels (if not using --label-col)")
    ap.add_argument("--embed-model", default=None, help="sentence-transformers model to embed from text (if --X not given)")
    ap.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    ap.add_argument("--model", required=True, help="Path to trained sklearn model (joblib)")
    ap.add_argument("--selector", choices=["threshold", "topk", "topp"], required=True,
                   help="How to convert scores to 0/1 labels")
    ap.add_argument("--threshold", type=float, default=None, help="Decision threshold for selector=threshold")
    ap.add_argument("--k", type=int, default=None, help="Top-K (for selector=topk)")
    ap.add_argument("--p", dest="p_percent", type=float, default=None, help="Top-p percent (e.g., 1.7 for 1.7%%) for selector=topp")
    ap.add_argument("--out", required=True, help="Output CSV path for predictions")
    ap.add_argument("--verbosity", type=int, default=1, help="0=warn,1=info,2=debug")
    args = ap.parse_args()

    setup_logger(args.verbosity)

    if not os.path.exists(args.in_csv):
        logging.error(f"Input CSV not found: {args.in_csv}")
        sys.exit(1)

    df = pd.read_csv(args.in_csv)
    for c in args.text_cols:
        if c not in df.columns:
            logging.error(f"Missing text column '{c}' in CSV.")
            sys.exit(1)

    # Ground truth (optional)
    y_true = None
    if args.y:
        if not os.path.exists(args.y):
            logging.error(f"--y not found: {args.y}")
            sys.exit(1)
        y_true = np.load(args.y)
        if len(y_true) != len(df):
            logging.warning(f"--y length {len(y_true)} != rows in CSV {len(df)}; continuing, but metrics may be off.")
    elif args.label_col and args.label_col in df.columns:
        y_true = df[args.label_col].astype(int).to_numpy()
    else:
        logging.info("No ground-truth provided (--y or --label-col). 'true_label' will be NaN in the output.")

    # Features X
    if args.X:
        if not os.path.exists(args.X):
            logging.error(f"--X not found: {args.X}")
            sys.exit(1)
        X = np.load(args.X)
        if X.shape[0] != len(df):
            logging.warning(f"--X rows {X.shape[0]} != CSV rows {len(df)}; predictions will align by row order.")
    else:
        if not args.embed_model:
            logging.error("Either provide --X (precomputed embeddings) OR set --embed-model to embed from text.")
            sys.exit(1)
        X = load_embeddings_from_csv(df, args.text_cols, args.embed_model, batch_size=args.batch_size)

    # Load model
    try:
        import joblib
    except Exception as e:
        logging.error("joblib is required to load the trained model. pip install joblib")
        raise
    clf = joblib.load(args.model)

    # Predict probabilities for class 1
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)[:, 1]
    else:
        # Fallback to decision_function -> min-max scale to [0,1] to behave like a "probability"
        logging.warning("Model has no predict_proba; using decision_function scaled to [0,1].")
        scores = clf.decision_function(X)
        smin, smax = scores.min(), scores.max()
        if smax > smin:
            proba = (scores - smin) / (smax - smin)
        else:
            proba = np.zeros_like(scores)

    # Select positives
    y_pred = choose_labels(proba, selector=args.selector,
                           threshold=args.threshold, k=args.k, p_percent=args.p_percent)

    # Build output
    out = df.copy()
    out["pred_proba"] = proba
    out["pred_label"] = y_pred
    if y_true is not None:
        out["true_label"] = y_true
    else:
        out["true_label"] = np.nan

    out["selector"] = args.selector
    out["threshold"] = np.nan if args.selector != "threshold" else (args.threshold if args.threshold is not None else 0.5)
    out["k"] = np.nan if args.selector != "topk" else (args.k if args.k is not None else 0)
    out["p_percent"] = np.nan if args.selector != "topp" else (args.p_percent if args.p_percent is not None else 0.0)

    # Small summary in logs
    pos_rate_true = float(np.nan) if y_true is None else float((y_true == 1).mean())
    pos_rate_pred = float((y_pred == 1).mean())
    logging.info(f"True + rate: {pos_rate_true:.6f} | Pred + rate: {pos_rate_pred:.6f} | n={len(df)}")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    out.to_csv(args.out, index=False)
    logging.info(f"Wrote predictions to: {args.out}")

if __name__ == "__main__":
    main()

