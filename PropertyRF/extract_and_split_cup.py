#!/usr/bin/env python3
"""
Extract all 53 CUP issues from Binary train/test sets and split 80:20 (42:11).
This creates the base dataset for property prediction.
"""

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser(description="Extract CUP issues and split 80:20")
    parser.add_argument("--train-binary", default="../Binary/train_issues.csv",
                       help="Path to Binary/train_issues.csv")
    parser.add_argument("--test-binary", default="../Binary/test_issues.csv",
                       help="Path to Binary/test_issues.csv")
    parser.add_argument("--out-train", default="train_cup_properties.csv",
                       help="Output path for train CSV (42 issues)")
    parser.add_argument("--out-test", default="test_cup_properties.csv",
                       help="Output path for test CSV (11 issues)")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    
    args = parser.parse_args()
    
    # Load binary classification datasets
    print(f"Loading {args.train_binary}...")
    train_binary = pd.read_csv(args.train_binary)
    print(f"Loading {args.test_binary}...")
    test_binary = pd.read_csv(args.test_binary)
    
    # Extract CUP issues (is_cup == 1)
    train_cup = train_binary[train_binary['is_cup'] == 1].copy()
    test_cup = test_binary[test_binary['is_cup'] == 1].copy()
    
    print(f"\nFound {len(train_cup)} CUP issues in train set")
    print(f"Found {len(test_cup)} CUP issues in test set")
    print(f"Total: {len(train_cup) + len(test_cup)} CUP issues")
    
    # Combine all CUP issues
    all_cup = pd.concat([train_cup, test_cup], ignore_index=True)
    
    if len(all_cup) != 53:
        print(f"Warning: Expected 53 CUP issues, found {len(all_cup)}")
    
    # Split 80:20 (42:11) randomly
    # Use StratifiedKFold-like approach but simpler: just random split
    train_df, test_df = train_test_split(
        all_cup,
        test_size=11/53,
        random_state=args.seed,
        shuffle=True
    )
    
    # Ensure exact split: 42 train, 11 test
    if len(train_df) != 42 or len(test_df) != 11:
        # Resample to get exactly 42:11
        train_df = all_cup.sample(n=42, random_state=args.seed)
        test_df = all_cup.drop(train_df.index)
    
    print(f"\nSplit complete:")
    print(f"  Train: {len(train_df)} issues")
    print(f"  Test: {len(test_df)} issues")
    print(f"\nTrain issue numbers: {sorted(train_df['number'].tolist())}")
    print(f"Test issue numbers: {sorted(test_df['number'].tolist())}")
    
    # Save splits
    train_df.to_csv(args.out_train, index=False)
    test_df.to_csv(args.out_test, index=False)
    
    print(f"\nSaved:")
    print(f"  Train: {args.out_train}")
    print(f"  Test: {args.out_test}")
    print(f"\nNote: You need to add property columns to these files:")
    print(f"  - Size of project")
    print(f"  - Main focus")
    print(f"  - Issue understanding effort")
    print(f"  - Implementation effort")
    print(f"  - Testing effort")

if __name__ == "__main__":
    main()


