#!/usr/bin/env python3
"""
Extract all 53 CUP issues from train and test sets, merge with property labels,
and split 80:20 (42:11) for property prediction.
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser(description="Extract CUP issues and split 80:20")
    parser.add_argument("--train-binary", required=True, help="Path to Binary/train_issues.csv")
    parser.add_argument("--test-binary", required=True, help="Path to Binary/test_issues.csv")
    parser.add_argument("--properties-source", required=True, 
                       help="Path to CSV with all 53 CUP issues and their properties")
    parser.add_argument("--out-train", required=True, help="Output path for train CSV")
    parser.add_argument("--out-test", required=True, help="Output path for test CSV")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for splitting")
    
    args = parser.parse_args()
    
    # Load binary classification datasets
    train_binary = pd.read_csv(args.train_binary)
    test_binary = pd.read_csv(args.test_binary)
    
    # Extract CUP issues (is_cup == 1)
    train_cup = train_binary[train_binary['is_cup'] == 1].copy()
    test_cup = test_binary[test_binary['is_cup'] == 1].copy()
    
    print(f"Found {len(train_cup)} CUP issues in train set")
    print(f"Found {len(test_cup)} CUP issues in test set")
    print(f"Total: {len(train_cup) + len(test_cup)} CUP issues")
    
    # Combine all CUP issues
    all_cup = pd.concat([train_cup, test_cup], ignore_index=True)
    
    # Load properties source file
    properties_df = pd.read_csv(args.properties_source)
    
    # Merge properties with CUP issues by issue number
    # Assuming properties file has 'Number' or 'number' column
    number_col = 'Number' if 'Number' in properties_df.columns else 'number'
    if number_col not in properties_df.columns:
        raise ValueError(f"Properties file must have 'Number' or 'number' column. Found: {list(properties_df.columns)}")
    
    # Merge on issue number
    merged = all_cup.merge(
        properties_df,
        left_on='number',
        right_on=number_col,
        how='left',
        suffixes=('', '_prop')
    )
    
    # Check for missing properties
    property_cols = ['Size of project', 'Main focus', 'Issue understanding effort', 
                     'Implementation effort', 'Testing effort']
    missing_props = merged[property_cols].isna().any(axis=1).sum()
    if missing_props > 0:
        print(f"Warning: {missing_props} issues missing property labels")
    
    # Keep only issues with all properties
    merged = merged.dropna(subset=property_cols)
    print(f"After merging properties: {len(merged)} issues with complete property labels")
    
    if len(merged) != 53:
        print(f"Note: Expected 53 issues, got {len(merged)}. Using available issues.")
    
    # Calculate split: approximately 80:20
    n_test = max(1, int(len(merged) * 0.2))  # At least 1 test sample
    n_train = len(merged) - n_test
    
    # Split 80:20 randomly
    train_df, test_df = train_test_split(
        merged,
        test_size=n_test/len(merged),
        random_state=args.seed,
        shuffle=True
    )
    
    print(f"Split: {len(train_df)} train, {len(test_df)} test ({len(train_df)/len(merged)*100:.1f}% / {len(test_df)/len(merged)*100:.1f}%)")
    
    print(f"\nSplit complete:")
    print(f"  Train: {len(train_df)} issues")
    print(f"  Test: {len(test_df)} issues")
    
    # Save splits
    train_df.to_csv(args.out_train, index=False)
    test_df.to_csv(args.out_test, index=False)
    
    print(f"\nSaved:")
    print(f"  Train: {args.out_train}")
    print(f"  Test: {args.out_test}")

if __name__ == "__main__":
    main()

