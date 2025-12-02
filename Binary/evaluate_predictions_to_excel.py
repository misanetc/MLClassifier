#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score
)

def coerce_binary(series, positive_value="1"):
    s = series.copy()
    # Try numeric first
    try:
        sn = pd.to_numeric(s)
        # Map to 0/1 if values are already 0/1 or booleans
        uniq = sorted(pd.unique(sn.dropna()))
        if set(uniq).issubset({0, 1}):
            return sn.astype(int)
    except Exception:
        pass
    # Fallback: string-based mapping
    s = s.astype(str).str.strip().str.lower()
    pos_tokens = {str(positive_value).lower(), "1", "true", "yes", "y", "pos", "positive"}
    return s.apply(lambda x: 1 if x in pos_tokens else 0).astype(int)

def main():
    ap = argparse.ArgumentParser(description="Evaluate binary predictions and export metrics to Excel.")
    ap.add_argument("--preds", required=True, help="Path to CSV with predictions")
    ap.add_argument("--label-col", required=True, help="Column with true labels")
    ap.add_argument("--pred-col", required=True, help="Column with predicted labels (0/1)")
    ap.add_argument("--score-col", required=False, default=None, help="Column with predicted probability for the positive class (optional but recommended)")
    ap.add_argument("--positive-value", default="1", help="Value that represents the positive class in label-col (default: '1')")
    ap.add_argument("--out", required=True, help="Path to output .xlsx")
    args = ap.parse_args()

    if not os.path.exists(args.preds):
        print(f"[ERROR] Predictions CSV not found: {args.preds}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.preds)

    for col in [args.label_col, args.pred_col]:
        if col not in df.columns:
            print(f"[ERROR] Column '{col}' not found in {args.preds}. Available: {list(df.columns)}", file=sys.stderr)
            sys.exit(1)

    if args.score_col and args.score_col not in df.columns:
        print(f"[WARN] score-col '{args.score_col}' not found. Continuing without score-based metrics.")
        args.score_col = None

    y_true = coerce_binary(df[args.label_col], positive_value=args.positive_value)
    y_pred = coerce_binary(df[args.pred_col], positive_value=args.positive_value)

    # Basic counts
    n = len(df)
    pos_rate = y_true.mean()
    pred_pos_rate = y_pred.mean()

    # Confusion matrix (TN, FP, FN, TP)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()

    # Threshold-free label metrics
    metrics = {
        "n": n,
        "positives_rate_true": pos_rate,
        "positives_rate_pred": pred_pos_rate,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) == 2 else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }

    # Score-based metrics + curves
    roc_auc = np.nan
    pr_auc = np.nan
    thresh_df = pd.DataFrame()
    roc_df = pd.DataFrame()
    pr_df = pd.DataFrame()

    if args.score_col is not None:
        # Coerce scores to float in [0,1]
        y_score = pd.to_numeric(df[args.score_col], errors="coerce").astype(float).clip(0,1)
        valid = y_score.notna()
        if valid.any():
            y_true_s = y_true[valid]
            y_score_s = y_score[valid]
            try:
                roc_auc = roc_auc_score(y_true_s, y_score_s)
            except Exception:
                roc_auc = np.nan
            try:
                pr_auc = average_precision_score(y_true_s, y_score_s)
            except Exception:
                pr_auc = np.nan

            # Threshold sweep (0.00..1.00)
            rows = []
            thresholds = np.linspace(0.0, 1.0, 101)
            for t in thresholds:
                yp = (y_score_s >= t).astype(int)
                tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_true_s, yp, labels=[0,1]).ravel()
                prec = precision_score(y_true_s, yp, zero_division=0)
                rec = recall_score(y_true_s, yp, zero_division=0)
                f1t = f1_score(y_true_s, yp, zero_division=0)
                fpr = fp_t / (fp_t + tn_t) if (fp_t + tn_t) > 0 else np.nan
                tpr = rec
                rows.append({
                    "threshold": t,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1t,
                    "tpr": tpr,
                    "fpr": fpr,
                    "tp": tp_t, "fp": fp_t, "tn": tn_t, "fn": fn_t
                })
            thresh_df = pd.DataFrame(rows)

            # ROC points from threshold sweep
            roc_df = thresh_df[["threshold", "fpr", "tpr"]].copy()

            # PR points from threshold sweep
            pr_df = thresh_df[["threshold", "precision", "recall"]].copy()

    # Summaries
    overall_df = pd.DataFrame([{
        **metrics,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }])

    conf_df = pd.DataFrame([{"tn": tn, "fp": fp, "fn": fn, "tp": tp}])

    # Write Excel
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as xl:
        overall_df.to_excel(xl, index=False, sheet_name="overall_metrics")
        conf_df.to_excel(xl, index=False, sheet_name="confusion_matrix")
        df.to_excel(xl, index=False, sheet_name="predictions_sample")  # your input rows
        if not thresh_df.empty:
            thresh_df.to_excel(xl, index=False, sheet_name="threshold_sweep")
        if not roc_df.empty:
            roc_df.to_excel(xl, index=False, sheet_name="roc_curve")
        if not pr_df.empty:
            pr_df.to_excel(xl, index=False, sheet_name="pr_curve")

    print(f"[OK] Wrote metrics to: {out_path}")

if __name__ == "__main__":
    main()
