#!/usr/bin/env python3
"""
Split the 53 CUP issues with properties into train/test sets (80:20).
This should be done BEFORE generating embeddings to ensure test set is held out.
"""

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser(description="Split CUP issues with properties into train/test")
    parser.add_argument("--in", dest="in_csv", required=True, 
                       help="Input CSV with all 53 CUP issues and properties")
    parser.add_argument("--out-train", required=True, 
                       help="Output path for train CSV")
    parser.add_argument("--out-test", required=True, 
                       help="Output path for test CSV")
    parser.add_argument("--seed", type=int, default=1337, 
                       help="Random seed for splitting")
    parser.add_argument("--test-size", type=float, default=0.2, 
                       help="Test set size (default: 0.2 for 80:20 split)")
    
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} CUP issues")
    
    # Check for property columns
    property_cols = ['Size of project', 'Main focus', 'Issue understanding effort', 
                     'Implementation effort', 'Testing effort']
    available_props = [col for col in property_cols if col in df.columns]
    print(f"Property columns found: {len(available_props)}/5")
    
    # Split 80:20 (or specified ratio)
    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True
    )
    
    print(f"\nSplit complete:")
    print(f"  Train: {len(train_df)} issues ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Test: {len(test_df)} issues ({len(test_df)/len(df)*100:.1f}%)")
    
    # Save splits
    train_df.to_csv(args.out_train, index=False)
    test_df.to_csv(args.out_test, index=False)
    
    print(f"\nSaved:")
    print(f"  Train: {args.out_train}")
    print(f"  Test: {args.out_test}")
    
    # Show property completeness
    print(f"\nProperty completeness:")
    for col in available_props:
        train_has = train_df[col].notna().sum()
        test_has = test_df[col].notna().sum()
        print(f"  {col}:")
        print(f"    Train: {train_has}/{len(train_df)} ({train_has/len(train_df)*100:.1f}%)")
        print(f"    Test: {test_has}/{len(test_df)} ({test_has/len(test_df)*100:.1f}%)")

if __name__ == "__main__":
    main()


