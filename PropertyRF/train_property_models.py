#!/usr/bin/env python3
"""
Train Random Forest models for each property prediction task.
Trains 5 separate models: Size of project, Main focus, Issue understanding effort,
Implementation effort, Testing effort.
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def main():
    parser = argparse.ArgumentParser(description="Train Random Forest models for property prediction")
    parser.add_argument("--train-x", required=True, help="Path to training embeddings (.npy)")
    parser.add_argument("--train-csv", required=True, help="Path to training CSV with property labels")
    parser.add_argument("--out-dir", required=True, help="Output directory for saved models")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    
    args = parser.parse_args()
    
    # Load embeddings
    X = np.load(args.train_x)
    print(f"Loaded embeddings: {X.shape}")
    
    # Load training CSV with property labels
    df = pd.read_csv(args.train_csv)
    print(f"Loaded training data: {len(df)} issues")
    
    # Property columns to predict
    property_cols = [
        'Size of project',
        'Main focus',
        'Issue understanding effort',
        'Implementation effort',
        'Testing effort'
    ]
    
    # Validate all property columns exist
    missing = [col for col in property_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing property columns: {missing}. Available: {list(df.columns)}")
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Train a model for each property
    results = []
    
    for prop_col in property_cols:
        print(f"\n{'='*60}")
        print(f"Training model for: {prop_col}")
        print(f"{'='*60}")
        
        # Extract labels
        y = df[prop_col].astype(str).values
        
        # Check class distribution
        unique, counts = np.unique(y, return_counts=True)
        print(f"Class distribution: {dict(zip(unique, counts))}")
        
        # Train Random Forest
        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced",
            random_state=args.seed
        )
        
        # Cross-validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        cv_accs, cv_precs, cv_recs, cv_f1s = [], [], [], []
        
        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]
            
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_val)
            
            acc = accuracy_score(y_val, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_val, y_pred, average='macro', zero_division=0
            )
            
            cv_accs.append(acc)
            cv_precs.append(prec)
            cv_recs.append(rec)
            cv_f1s.append(f1)
            
            print(f"  Fold {fold}: Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}")
        
        # Print CV summary
        print(f"\nCV Average: Acc={np.mean(cv_accs):.3f} (+/- {np.std(cv_accs):.3f})")
        print(f"            Prec={np.mean(cv_precs):.3f} (+/- {np.std(cv_precs):.3f})")
        print(f"            Rec={np.mean(cv_recs):.3f} (+/- {np.std(cv_recs):.3f})")
        print(f"            F1={np.mean(cv_f1s):.3f} (+/- {np.std(cv_f1s):.3f})")
        
        # Train on full training set
        clf.fit(X, y)
        
        # Save model
        model_path = os.path.join(args.out_dir, f"rf_model_{prop_col.lower().replace(' ', '_')}.joblib")
        joblib.dump(clf, model_path)
        print(f"Saved model: {model_path}")
        
        # Store results
        results.append({
            'Property': prop_col,
            'CV_Accuracy': np.mean(cv_accs),
            'CV_Accuracy_std': np.std(cv_accs),
            'CV_Precision': np.mean(cv_precs),
            'CV_Precision_std': np.std(cv_precs),
            'CV_Recall': np.mean(cv_recs),
            'CV_Recall_std': np.std(cv_recs),
            'CV_F1': np.mean(cv_f1s),
            'CV_F1_std': np.std(cv_f1s),
        })
    
    # Save summary results
    results_df = pd.DataFrame(results)
    results_path = os.path.join(args.out_dir, "training_summary.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\n{'='*60}")
    print(f"Training summary saved: {results_path}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()


