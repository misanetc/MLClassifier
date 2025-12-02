#!/usr/bin/env python3
"""
Generate sentence embeddings for property prediction dataset.
Similar to Binary/make_embeddings.py but for property prediction.
"""

import argparse
import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    ap = argparse.ArgumentParser(description="Generate sentence embeddings for property prediction")
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV with CUP issues")
    ap.add_argument("--text-cols", nargs="+", default=["title", "description"],
                    help="Text columns to embed (default: title description)")
    ap.add_argument("--model", default="intfloat/e5-small-v2",
                    help="Sentence transformer model (default: intfloat/e5-small-v2)")
    ap.add_argument("--out-x", required=True, help="Output path for embeddings (.npy)")
    ap.add_argument("--out-ids", default=None, help="Optional: output CSV with issue numbers")
    ap.add_argument("--id-col", default="number", help="Column name for issue ID")
    
    args = ap.parse_args()
    
    # Load data
    df = pd.read_csv(args.in_csv)
    
    # Validate text columns
    for c in args.text_cols:
        if c not in df.columns:
            raise SystemExit(f"Missing text column: {c}. Available: {list(df.columns)}")
        df[c] = df[c].fillna("").astype(str)
    
    # Concatenate text columns
    texts = (df[args.text_cols[0]].str.strip() + " || " +
             (df[args.text_cols[1]].str.strip() if len(args.text_cols) > 1 else ""))
    
    # Generate embeddings
    print(f"Loading model: {args.model}")
    model = SentenceTransformer(args.model)
    print(f"Encoding {len(df)} issues...")
    X = model.encode(texts.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    
    # Save embeddings
    out_dir = os.path.dirname(args.out_x) if os.path.dirname(args.out_x) else "."
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    np.save(args.out_x, X)
    print(f"Saved embeddings: {args.out_x} (shape: {X.shape})")
    
    # Save IDs if requested
    if args.out_ids and args.id_col and args.id_col in df.columns:
        df[[args.id_col]].to_csv(args.out_ids, index=False)
        print(f"Saved IDs: {args.out_ids}")

if __name__ == "__main__":
    main()


