#!/usr/bin/env python3
"""
Complete pipeline script for property prediction.
Runs all steps: extract → embeddings → train → predict → evaluate
"""

import subprocess
import sys
import os

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Step: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"ERROR: {description} failed!")
        sys.exit(1)
    return result

def main():
    # Check if properties source exists
    properties_source = "cup_issues_with_properties.csv"
    
    if not os.path.exists(properties_source):
        print(f"Warning: Properties source file '{properties_source}' not found.")
        print("Running extraction without properties merge...")
        print("You'll need to manually add property columns to the output CSVs.")
        
        # Step 1: Extract and split
        run_command(
            ["python3", "extract_and_split_cup.py"],
            "Extract 53 CUP issues and split 80:20"
        )
    else:
        # Step 1: Extract, merge properties, and split
        run_command(
            ["python3", "prepare_cup_dataset.py",
             "--train-binary", "../Binary/train_issues.csv",
             "--test-binary", "../Binary/test_issues.csv",
             "--properties-source", properties_source,
             "--out-train", "train_cup_properties.csv",
             "--out-test", "test_cup_properties.csv"],
            "Extract CUP issues, merge properties, and split 80:20"
        )
    
    # Step 2: Generate embeddings
    run_command(
        ["python3", "make_embeddings.py",
         "--in", "train_cup_properties.csv",
         "--text-cols", "title", "description",
         "--model", "intfloat/e5-small-v2",
         "--out-x", "train_X.npy",
         "--out-ids", "train_ids.csv",
         "--id-col", "number"],
        "Generate train embeddings"
    )
    
    run_command(
        ["python3", "make_embeddings.py",
         "--in", "test_cup_properties.csv",
         "--text-cols", "title", "description",
         "--model", "intfloat/e5-small-v2",
         "--out-x", "test_X.npy",
         "--out-ids", "test_ids.csv",
         "--id-col", "number"],
        "Generate test embeddings"
    )
    
    # Step 3: Train models
    os.makedirs("models", exist_ok=True)
    run_command(
        ["python3", "train_property_models.py",
         "--train-x", "train_X.npy",
         "--train-csv", "train_cup_properties.csv",
         "--out-dir", "models/",
         "--seed", "1337"],
        "Train Random Forest models for each property"
    )
    
    # Step 4: Predict
    run_command(
        ["python3", "predict_properties.py",
         "--test-x", "test_X.npy",
         "--test-csv", "test_cup_properties.csv",
         "--models-dir", "models/",
         "--out", "predictions.csv"],
        "Predict properties for test set"
    )
    
    # Step 5: Evaluate
    run_command(
        ["python3", "evaluate_properties.py",
         "--preds", "predictions.csv",
         "--out", "evaluation_results.xlsx"],
        "Evaluate predictions and export metrics"
    )
    
    print(f"\n{'='*60}")
    print("✅ Pipeline complete!")
    print(f"{'='*60}")
    print("\nOutput files:")
    print("  - train_cup_properties.csv (42 issues)")
    print("  - test_cup_properties.csv (11 issues)")
    print("  - train_X.npy, test_X.npy (embeddings)")
    print("  - models/*.joblib (5 trained models)")
    print("  - predictions.csv (test predictions)")
    print("  - evaluation_results.xlsx (metrics)")

if __name__ == "__main__":
    main()


