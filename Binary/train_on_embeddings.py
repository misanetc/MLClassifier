#!/usr/bin/env python3
import argparse, joblib, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, f1_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-x", required=True)
    ap.add_argument("--train-y", required=True)
    ap.add_argument("--clf", choices=["rf","logreg"], default="rf")
    ap.add_argument("--out-model", required=True)
    args = ap.parse_args()

    X = np.load(args.train_x)
    y = np.load(args.train_y)

    if args.clf == "rf":
        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced",  # helps on imbalance
            random_state=1337
        )
    else:
        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1
        )

    # quick CV sanity check
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1337)
    aps, f1s = [], []
    for tr, va in skf.split(X,y):
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[va])[:,1]
        pred = (proba >= 0.5).astype(int)   # you said “skip threshold tuning”
        aps.append(average_precision_score(y[va], proba))
        f1s.append(f1_score(y[va], pred, zero_division=0))
    print(f"CV avg PR-AUC: {np.mean(aps):.4f} (+/- {np.std(aps):.4f})")
    print(f"CV avg F1:     {np.mean(f1s):.4f} (+/- {np.std(f1s):.4f})")

    clf.fit(X, y)
    joblib.dump(clf, args.out_model)
    print(f"Saved model: {args.out_model}")

if __name__ == "__main__":
    main()

