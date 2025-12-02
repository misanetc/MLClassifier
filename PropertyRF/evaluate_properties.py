#!/usr/bin/env python3
"""
Evaluate property predictions and export metrics to Excel.
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def main():
    parser = argparse.ArgumentParser(description="Evaluate property predictions")
    parser.add_argument("--preds", required=True, help="Path to CSV with predictions")
    parser.add_argument("--out", required=True, help="Output Excel path")
    
    args = parser.parse_args()
    
    # Load predictions
    df = pd.read_csv(args.preds)
    print(f"Loaded predictions: {len(df)} issues")
    
    # Property columns
    property_cols = [
        'Size of project',
        'Main focus',
        'Issue understanding effort',
        'Implementation effort',
        'Testing effort'
    ]
    
    # Evaluate each property
    all_metrics = []
    all_confusion_matrices = []
    
    for prop_col in property_cols:
        true_col = prop_col
        pred_col = f"predicted_{prop_col.lower().replace(' ', '_')}"
        
        if pred_col not in df.columns:
            print(f"Warning: Prediction column not found: {pred_col}")
            continue
        
        if true_col not in df.columns:
            print(f"Warning: True label column not found: {true_col}")
            continue
        
        # Get true and predicted labels
        y_true = df[true_col].astype(str).values
        y_pred = df[pred_col].astype(str).values
        
        # Remove any NaN values
        mask = ~(pd.isna(y_true) | pd.isna(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            print(f"Warning: No valid predictions for {prop_col}")
            continue
        
        # Calculate metrics
        acc = accuracy_score(y_true_clean, y_pred_clean)
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true_clean, y_pred_clean, average='macro', zero_division=0
        )
        prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true_clean, y_pred_clean, average='weighted', zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_true_clean, y_pred_clean, labels=sorted(np.unique(np.concatenate([y_true_clean, y_pred_clean]))))
        classes = sorted(np.unique(np.concatenate([y_true_clean, y_pred_clean])))
        
        print(f"\n{prop_col}:")
        print(f"  Accuracy: {acc:.3f}")
        print(f"  Precision (macro): {prec_macro:.3f}")
        print(f"  Recall (macro): {rec_macro:.3f}")
        print(f"  F1 (macro): {f1_macro:.3f}")
        
        # Store metrics
        all_metrics.append({
            'Property': prop_col,
            'Accuracy': acc,
            'Precision_macro': prec_macro,
            'Recall_macro': rec_macro,
            'F1_macro': f1_macro,
            'Precision_weighted': prec_weighted,
            'Recall_weighted': rec_weighted,
            'F1_weighted': f1_weighted,
            'n_samples': len(y_true_clean)
        })
        
        # Store confusion matrix
        cm_df = pd.DataFrame(cm, index=classes, columns=classes)
        cm_df.index.name = 'True'
        cm_df.columns.name = 'Predicted'
        all_confusion_matrices.append((prop_col, cm_df))
    
    # Create Excel output
    metrics_df = pd.DataFrame(all_metrics)
    
    out_dir = os.path.dirname(args.out) if os.path.dirname(args.out) else "."
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    with pd.ExcelWriter(args.out, engine='openpyxl') as writer:
        metrics_df.to_excel(writer, sheet_name='Overall Metrics', index=False)
        df.to_excel(writer, sheet_name='Predictions', index=False)
        
        # Add confusion matrices
        for prop_name, cm_df in all_confusion_matrices:
            sheet_name = f'CM_{prop_name[:30]}'  # Excel sheet name limit
            cm_df.to_excel(writer, sheet_name=sheet_name)
    
    print(f"\n{'='*60}")
    print(f"Results saved: {args.out}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()


