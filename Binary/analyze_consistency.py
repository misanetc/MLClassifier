#!/usr/bin/env python3
"""
Analyze consistency across multiple ranking runs.
"""

import pandas as pd
import glob
import os
import argparse
from collections import defaultdict

def analyze_consistency(file_pattern="ranked_issues_together*.csv", top_k=30):
    """
    Analyze consistency across multiple ranking runs.
    """
    # Find all matching files
    all_files = glob.glob(file_pattern)
    
    # Filter to only run files (or include original)
    run_files = [f for f in all_files if 'run' in os.path.basename(f) or os.path.basename(f) == 'ranked_issues_together.csv']
    
    if len(run_files) < 2:
        print(f"Need at least 2 runs to compare. Found {len(run_files)} files.")
        return
    
    # Load all runs
    runs = {}
    for f in sorted(run_files):
        name = os.path.basename(f)
        runs[name] = pd.read_csv(f)
        print(f"Loaded {name}: {len(runs[name])} issues")
    
    print("\n" + "=" * 80)
    print(f"CONSISTENCY ANALYSIS (Top {top_k})")
    print("=" * 80)
    
    run_names = sorted(runs.keys())
    
    # Pairwise comparisons
    print("\n1. Top K Overlap (Same Issues)")
    print("-" * 80)
    overlaps = []
    for i, name1 in enumerate(run_names):
        for name2 in run_names[i+1:]:
            top1 = set(runs[name1].head(top_k)['issue_number'].tolist())
            top2 = set(runs[name2].head(top_k)['issue_number'].tolist())
            overlap = top1 & top2
            overlap_pct = len(overlap) / top_k * 100
            overlaps.append((name1, name2, len(overlap), overlap_pct))
            print(f"  {name1[:30]:30s} vs {name2[:30]:30s}: {len(overlap):2d}/{top_k} ({overlap_pct:5.1f}%)")
    
    # Average overlap
    avg_overlap = sum(o[2] for o in overlaps) / len(overlaps) if overlaps else 0
    print(f"\n  Average overlap: {avg_overlap:.1f}/{top_k} ({avg_overlap/top_k*100:.1f}%)")
    
    # Ranking consistency
    print("\n2. Ranking Consistency (Same Issues)")
    print("-" * 80)
    rank_diffs = []
    for i, name1 in enumerate(run_names):
        for name2 in run_names[i+1:]:
            top1_df = runs[name1].head(top_k)[['ranking', 'issue_number']].copy()
            top1_df.columns = ['rank1', 'issue_number']
            top2_df = runs[name2].head(top_k)[['ranking', 'issue_number']].copy()
            top2_df.columns = ['rank2', 'issue_number']
            
            merged = top1_df.merge(top2_df, on='issue_number', how='inner')
            if len(merged) > 0:
                merged['rank_diff'] = abs(merged['rank1'] - merged['rank2'])
                avg_diff = merged['rank_diff'].mean()
                max_diff = merged['rank_diff'].max()
                rank_diffs.append((name1, name2, avg_diff, max_diff))
                print(f"  {name1[:30]:30s} vs {name2[:30]:30s}: Avg diff={avg_diff:.2f}, Max diff={max_diff:.0f}")
    
    # Track issue positions across runs
    print("\n3. Issue Position Stability")
    print("-" * 80)
    
    # Get all issues that appear in top K of any run
    all_top_issues = set()
    for name in run_names:
        all_top_issues.update(runs[name].head(top_k)['issue_number'].tolist())
    
    issue_positions = defaultdict(list)
    for issue_num in all_top_issues:
        for name in run_names:
            issue_df = runs[name][runs[name]['issue_number'] == issue_num]
            if len(issue_df) > 0:
                rank = issue_df.iloc[0]['ranking']
                if rank <= top_k:
                    issue_positions[issue_num].append(rank)
    
    # Calculate stability (std dev of ranks)
    stability_scores = []
    for issue_num, positions in issue_positions.items():
        if len(positions) >= 2:
            import numpy as np
            std_dev = np.std(positions)
            stability_scores.append((issue_num, std_dev, positions))
    
    stability_scores.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n  Most stable issues (low std dev):")
    for issue_num, std_dev, positions in stability_scores[:5]:
        print(f"    Issue #{issue_num}: std={std_dev:.2f}, positions={positions}")
    
    print(f"\n  Least stable issues (high std dev):")
    for issue_num, std_dev, positions in stability_scores[-5:]:
        print(f"    Issue #{issue_num}: std={std_dev:.2f}, positions={positions}")
    
    # Summary statistics
    print("\n4. Summary Statistics")
    print("-" * 80)
    if rank_diffs:
        avg_rank_diff = sum(d[2] for d in rank_diffs) / len(rank_diffs)
        max_rank_diff = max(d[3] for d in rank_diffs)
        print(f"  Average rank difference: {avg_rank_diff:.2f} positions")
        print(f"  Maximum rank difference: {max_rank_diff:.0f} positions")
    
    if stability_scores:
        avg_std = sum(s[1] for s in stability_scores) / len(stability_scores)
        print(f"  Average position std dev: {avg_std:.2f}")
        print(f"  Max position std dev: {max(s[1] for s in stability_scores):.2f}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze consistency across multiple ranking runs"
    )
    parser.add_argument(
        "--pattern",
        "-p",
        default="ranked_issues_together*.csv",
        help="File pattern to match (default: ranked_issues_together*.csv)"
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=30,
        help="Top K issues to analyze (default: 30)"
    )
    
    args = parser.parse_args()
    
    analyze_consistency(args.pattern, args.top_k)


