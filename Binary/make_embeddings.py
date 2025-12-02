#!/usr/bin/env python3
import argparse, os, pandas as pd, numpy as np
from sentence_transformers import SentenceTransformer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True)
    ap.add_argument("--text-cols", nargs="+", default=["title","description"])
    ap.add_argument("--label-col", default="is_cup")
    ap.add_argument("--model", default="intfloat/e5-small-v2")
    ap.add_argument("--out-x", required=True)   # .npy
    ap.add_argument("--out-y", required=True)   # .npy
    ap.add_argument("--out-ids", default=None)  # optional .csv for ids
    ap.add_argument("--id-col", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    for c in args.text_cols:
        if c not in df.columns: raise SystemExit(f"Missing text col: {c}")
        df[c] = df[c].fillna("").astype(str)
    if args.label_col not in df.columns:
        raise SystemExit(f"Missing label col: {args.label_col}")

    texts = (df[args.text_cols[0]].str.strip() + " || " +
             (df[args.text_cols[1]].str.strip() if len(args.text_cols)>1 else ""))
    model = SentenceTransformer(args.model)
    X = model.encode(texts.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    y = df[args.label_col].astype(int).to_numpy()

    out_dir = os.path.dirname(args.out_x)
    if out_dir:  # Only create directory if there is one
        os.makedirs(out_dir, exist_ok=True)
    np.save(args.out_x, X)
    np.save(args.out_y, y)

    if args.out_ids and args.id_col and args.id_col in df.columns:
        df[[args.id_col]].to_csv(args.out_ids, index=False)
    print(f"Saved: {args.out_x}, {args.out_y}" + (f", {args.out_ids}" if args.out_ids else ""))

if __name__ == "__main__":
    main()
