"""
merge_datasets.py
-----------------
Merges multiple .npz feature files into one combined file.
Handles class balancing and prints full distribution report.

Usage:
    python merge_datasets.py
    python merge_datasets.py --out data/features_combined.npz --max_per_class 3000
"""

import os
import sys
import argparse
import numpy as np
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

EMOTIONS = ["NORMAL", "DROWSY", "DISTRACTED", "ANGRY",
            "STRESS", "FEAR", "CONFUSED"]
NUM_CLASSES = len(EMOTIONS)


def load_npz(path):
    data = np.load(path)
    X, y = data["X"], data["y"]
    print(f"\n  Loaded: {os.path.basename(path)}")
    print(f"    Shape : X={X.shape}  y={y.shape}")
    dist = Counter(y.tolist())
    for i in range(NUM_CLASSES):
        count = dist.get(i, 0)
        if count > 0:
            bar = "█" * (count // 50)
            print(f"    {EMOTIONS[i]:12s} [{i}]: {count:>5}  {bar}")
    return X, y


def cap_per_class(X, y, max_per_class, seed=42):
    """Randomly subsample each class to max_per_class."""
    rng     = np.random.default_rng(seed)
    indices = []
    for cls in range(NUM_CLASSES):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) == 0:
            continue
        if len(cls_idx) > max_per_class:
            cls_idx = rng.choice(cls_idx, max_per_class, replace=False)
        indices.append(cls_idx)
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]


def main(args):
    files = [
        ("data/features_combined_original.npz", "Original (AffectNet+DR(EYE)VE)"),
        ("data/features_statefarmer.npz",        "Statefarmer (DISTRACTED)"),
    ]

    # Allow overriding via --inputs
    if args.inputs:
        files = [(f, os.path.basename(f)) for f in args.inputs]

    print("\n" + "="*60)
    print("  MERGING DATASETS")
    print("="*60)

    all_X, all_y = [], []
    for path, name in files:
        full_path = os.path.join(ROOT, path)
        if not os.path.exists(full_path):
            print(f"\n  WARNING: File not found, skipping: {full_path}")
            continue
        X, y = load_npz(full_path)
        all_X.append(X)
        all_y.append(y)

    if not all_X:
        print("\nERROR: No files loaded. Check paths.")
        sys.exit(1)

    X_merged = np.concatenate(all_X, axis=0)
    y_merged = np.concatenate(all_y, axis=0)

    print(f"\n  After merge: X={X_merged.shape}  y={y_merged.shape}")

    # Cap per class if requested
    if args.max_per_class:
        print(f"\n  Capping to {args.max_per_class} per class...")
        X_merged, y_merged = cap_per_class(
            X_merged, y_merged, args.max_per_class)
        print(f"  After capping: X={X_merged.shape}  y={y_merged.shape}")

    # Final distribution
    print(f"\n  Final class distribution:")
    dist = Counter(y_merged.tolist())
    for i in range(NUM_CLASSES):
        count = dist.get(i, 0)
        if count > 0:
            bar = "█" * (count // 50)
            print(f"    {EMOTIONS[i]:12s} [{i}]: {count:>5}  {bar}")
        else:
            print(f"    {EMOTIONS[i]:12s} [{i}]:     0  (not present -- covered by LSTM)")

    # Save
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    out_path = os.path.join(ROOT, args.out)
    np.savez_compressed(out_path, X=X_merged, y=y_merged)
    print(f"\n  Saved -> {out_path}")
    print(f"\n  Next step:")
    print(f"  py -3.11 train_xgboost.py --data {args.out} "
          f"--personal data/features.npz --normalize-per-session")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", default=None,
                        help="List of .npz files to merge. "
                             "Default: features_combined_original.npz + features_statefarmer.npz")
    parser.add_argument("--out", default="data/features_combined.npz",
                        help="Output path (default: data/features_combined.npz)")
    parser.add_argument("--max_per_class", type=int, default=3000,
                        help="Cap each class at this many samples for balance "
                             "(default: 3000). Set 0 to disable.")
    args = parser.parse_args()
    if args.max_per_class == 0:
        args.max_per_class = None
    main(args)