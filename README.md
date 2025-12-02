# MLClassifier

This repository contains code for classifying GitHub issues using Machine Learning and Large Language Models.

## Structure

- **Binary/**: Binary classification code (CUP vs NOT CUP)
  - `rank_issues_with_gpt4o.py`: Main script for LLM-based ranking and binary classification
  - `run_multiple_rankings.py`: Helper script to run multiple ranking iterations for consistency checks
  - `analyze_consistency.py`: Script to analyze consistency across multiple ranking runs
  - Other ML model training and evaluation scripts

- **Property/**: Property classification datasets

- **PropertyRF/**: Random Forest models for property classification

## LLM Binary Classification

The LLM binary classification uses GPT-4o to rank and classify GitHub issues as "Candidates for University Projects" (CUP) or not.

### Usage

```bash
# Run ranking and classification
python3 rank_issues_with_gpt4o.py --input test_issues.csv --together --run-id 1

# Run multiple times for consistency
python3 run_multiple_rankings.py --input test_issues.csv --runs 3

# Analyze consistency
python3 analyze_consistency.py
```

### Requirements

- Python 3.x
- pandas
- openai
- OPENAI_API_KEY environment variable

