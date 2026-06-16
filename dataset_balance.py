"""
dataset_balance.py
------------------
Checks class balance across all datasets for report.
"""
import numpy as np
import os

EMOTIONS = ['NORMAL','DROWSY','DISTRACTED','ANGRY','STRESS','FEAR','CONFUSED']

files = [
    ('data/features.npz',              'Personal webcam data (LSTM training)'),
    ('data/features_lstm_train.npz',   'Merged dataset (LSTM final training)'),
    ('data/features_combined.npz',     'XGBoost training data'),
    ('data/features_eval.npz',         'Holdout evaluation set'),
]

for path, label in files:
    if not os.path.exists(path):
        print(f"\n  MISSING: {path}")
        continue

    d     = np.load(path)
    y     = d['y']
    total = len(y)

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  File  : {path}")
    print(f"  Total : {total} sequences")
    print(f"{'='*60}")

    counts = []
    for i, e in enumerate(EMOTIONS):
        c = int((y == i).sum())
        counts.append(c)

    max_c = max(counts) if max(counts) > 0 else 1
    min_c = min(c for c in counts if c > 0) if any(c > 0 for c in counts) else 1
    imbalance_ratio = max_c / min_c

    for i, (e, c) in enumerate(zip(EMOTIONS, counts)):
        if c == 0:
            print(f"  {e:12s} [{i}]:     0  (not present)")
            continue
        bar  = "█" * (c // 50)
        pct  = c / total * 100
        print(f"  {e:12s} [{i}]: {c:>5}  ({pct:5.1f}%)  {bar}")

    print(f"\n  Max class : {EMOTIONS[counts.index(max_c)]} ({max_c})")
    print(f"  Min class : {EMOTIONS[counts.index(min(c for c in counts if c > 0))]} ({min_c})")
    print(f"  Imbalance ratio (max/min) : {imbalance_ratio:.2f}x")

    if imbalance_ratio < 1.5:
        verdict = "WELL BALANCED"
    elif imbalance_ratio < 3.0:
        verdict = "MODERATELY IMBALANCED"
    else:
        verdict = "HIGHLY IMBALANCED -- class weighting recommended"

    print(f"  Verdict   : {verdict}")