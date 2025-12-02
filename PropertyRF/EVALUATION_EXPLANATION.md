# Evaluation Methods Explained

## Two Different Approaches

### Method 1: CV-Only (What Paper Suggests)

**How it works:**
- Start with all 53 issues
- Do 5-fold cross-validation:
  - Fold 1: Train on issues 1-42, validate on issues 43-53 (11 issues)
  - Fold 2: Train on issues 1-32 + 44-53, validate on issues 33-43 (11 issues)
  - Fold 3: Train on issues 1-21 + 33-53, validate on issues 22-32 (11 issues)
  - Fold 4: Train on issues 1-11 + 22-53, validate on issues 12-21 (10 issues)
  - Fold 5: Train on issues 12-53, validate on issues 1-11 (11 issues)
- Report average metrics across all 5 folds
- **No separate test set** - all 53 issues participate in CV

**Result:** One set of metrics (average across 5 folds)

---

### Method 2: Train/Test Split + CV (What We Did)

**How it works:**
- Start with all 53 issues
- **First, split:** 42 issues → train set, 11 issues → test set
- **Then, do CV on train set only:**
  - Fold 1: Train on 34 train issues, validate on 8 train issues
  - Fold 2: Train on 34 train issues, validate on 8 train issues
  - ... (5 folds on the 42 train issues)
- **Finally, evaluate on test set:**
  - Train final model on all 42 train issues
  - Predict on 11 test issues
  - Report test metrics

**Result:** Two sets of metrics:
1. CV metrics (from train set)
2. Test metrics (from held-out test set)

---

## Visual Comparison

### CV-Only (Paper Approach)
```
All 53 Issues
    │
    ├─ Fold 1: Train 42, Validate 11
    ├─ Fold 2: Train 42, Validate 11  
    ├─ Fold 3: Train 42, Validate 11
    ├─ Fold 4: Train 43, Validate 10
    └─ Fold 5: Train 42, Validate 11
         │
         └─ Average metrics across 5 folds
```

### Train/Test Split + CV (Our Approach)
```
All 53 Issues
    │
    ├─ Split: 42 train, 11 test
    │
    ├─ Train Set (42 issues)
    │   ├─ Fold 1: Train 34, Validate 8
    │   ├─ Fold 2: Train 34, Validate 8
    │   ├─ Fold 3: Train 34, Validate 8
    │   ├─ Fold 4: Train 34, Validate 8
    │   └─ Fold 5: Train 34, Validate 8
    │        │
    │        └─ CV metrics
    │
    └─ Test Set (11 issues) - HELD OUT
        │
        └─ Final model → Test metrics
```

---

## Key Differences

| Aspect | CV-Only | Train/Test + CV |
|--------|---------|-----------------|
| **Test set** | None (all data in CV) | Yes (11 issues held out) |
| **CV data** | All 53 issues | Only 42 train issues |
| **Metrics** | One set (CV average) | Two sets (CV + test) |
| **Purpose** | Model selection/validation | Model selection + final evaluation |

---

## Why the Difference Matters

**CV-Only:**
- Uses all available data for both training and validation
- Better for small datasets (53 issues is small)
- Matches paper description: "5-fold stratified cross-validation during development"

**Train/Test + CV:**
- More conservative - holds out data for final evaluation
- Better for larger datasets
- Provides "unseen" test performance estimate
- But uses less data for training (42 vs 53)

---

## Which One Matches the Paper?

The paper says: **"employing 5-fold stratified cross-validation during development"**

This phrase suggests **CV-only** because:
- "during development" implies CV is the evaluation method
- No mention of a separate test set
- For n=53, CV-only makes more sense (don't waste data)

However, the earlier tables show results that might be from a different method (10-fold CV mentioned elsewhere).

---

## Our Current Results

We used **Train/Test + CV**, so we have:
- CV metrics on 42 train issues
- Test metrics on 11 test issues

To match the paper exactly, we should use **CV-only** on all 53 issues.


