#!/usr/bin/env python3
"""
Predict properties for test issues using trained Random Forest models.
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Predict properties for test issues")
    parser.add_argument("--test-x", required=True, help="Path to test embeddings (.npy)")
    parser.add_argument("--test-csv", required=True, help="Path to test CSV")
    parser.add_argument("--models-dir", required=True, help="Directory containing trained models")
    parser.add_argument("--out", required=True, help="Output CSV path with predictions")
    
    args = parser.parse_args()
    
    # Load test embeddings
    X_test = np.load(args.test_x)
    print(f"Loaded test embeddings: {X_test.shape}")
    
    # Load test CSV
    df_test = pd.read_csv(args.test_csv)
    print(f"Loaded test data: {len(df_test)} issues")
    
    # Property columns
    property_cols = [
        'Size of project',
        'Main focus',
        'Issue understanding effort',
        'Implementation effort',
        'Testing effort'
    ]
    
    # Create output dataframe
    df_out = df_test.copy()
    
    # Predict each property
    for prop_col in property_cols:
        model_path = os.path.join(args.models_dir, f"rf_model_{prop_col.lower().replace(' ', '_')}.joblib")
        
        if not os.path.exists(model_path):
            print(f"Warning: Model not found: {model_path}")
            df_out[f"predicted_{prop_col.lower().replace(' ', '_')}"] = None
            continue
        
        # Load model
        clf = joblib.load(model_path)
        
        # Predict
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)
        
        # Store predictions
        df_out[f"predicted_{prop_col.lower().replace(' ', '_')}"] = y_pred
        
        # Store probabilities for each class
        classes = clf.classes_
        for i, cls in enumerate(classes):
            df_out[f"pred_{prop_col.lower().replace(' ', '_')}_{cls}_prob"] = y_proba[:, i]
        
        print(f"Predicted {prop_col}: {len(y_pred)} predictions")
    
    # Save predictions
    df_out.to_csv(args.out, index=False)
    print(f"\nSaved predictions: {args.out}")

if __name__ == "__main__":
    main()


