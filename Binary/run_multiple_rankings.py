#!/usr/bin/env python3
"""
Run ranking script multiple times to check consistency.
Each run saves to a separate file with timestamp and run number.
"""

import subprocess
import sys
import time
import argparse

def run_multiple_rankings(input_csv, num_runs=3, delay_between_runs=60):
    """
    Run the ranking script multiple times.
    
    Args:
        input_csv: Path to input CSV file
        num_runs: Number of times to run (default: 3)
        delay_between_runs: Delay between runs in seconds (default: 60)
    """
    print("=" * 80)
    print(f"Running GPT-4o ranking {num_runs} times for consistency check")
    print("=" * 80)
    print()
    
    results_files = []
    
    for run_num in range(1, num_runs + 1):
        print(f"\n{'='*80}")
        print(f"RUN {run_num}/{num_runs}")
        print(f"{'='*80}\n")
        
        # Run the ranking script
        cmd = [
            sys.executable,
            "rank_issues_with_gpt4o.py",
            "--input", input_csv,
            "--together",
            "--run-id", str(run_num)
        ]
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            print(f"\n✅ Run {run_num} completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Run {run_num} failed with exit code {e.returncode}")
            continue
        
        # Wait between runs (except after the last run)
        if run_num < num_runs:
            print(f"\nWaiting {delay_between_runs} seconds before next run...")
            time.sleep(delay_between_runs)
    
    print("\n" + "=" * 80)
    print("ALL RUNS COMPLETE")
    print("=" * 80)
    print("\nCheck the generated CSV files for consistency analysis.")
    print("Files are named: ranked_issues_together_run{N}_{timestamp}.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ranking script multiple times for consistency check"
    )
    parser.add_argument(
        "--input",
        "-i",
        default="test_issues.csv",
        help="Input CSV file (default: test_issues.csv)"
    )
    parser.add_argument(
        "--runs",
        "-n",
        type=int,
        default=3,
        help="Number of runs (default: 3)"
    )
    parser.add_argument(
        "--delay",
        "-d",
        type=int,
        default=60,
        help="Delay between runs in seconds (default: 60)"
    )
    
    args = parser.parse_args()
    
    run_multiple_rankings(args.input, args.runs, args.delay)


