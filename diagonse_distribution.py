"""
diagnose_distribution.py
------------------------
Compares feature mean and std between features_combined.npz (XGBoost training)
and features.npz (personal LSTM / evaluation data).

This shows exactly WHY XGBoost fails on features.npz — the raw feature
values sit at completely different baselines across sessions.

Usage:
    python diagnose_distribution.py
    python diagnose_distribution.py --a data/features_combined.npz --b data/features.npz
"""

import os
import sys
import argparse
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from feature_extractor import FEATURE_NAMES


def load_mean_frame(path):
    """Load npz, collapse sequence dimension to mean frame. Returns (N, 15)."""
    data = np.load(path)
    X    = data["X"]          # (N, 30, 15)
    y    = data["y"]
    print(f"  {os.path.basename(path):35s} -> X={X.shape}  y={y.shape}")
    return X.mean(axis=1), y  # (N, 15)


def compare(X_a, name_a, X_b, name_b):
    F = X_a.shape[1]

    mean_a = X_a.mean(axis=0)
    std_a  = X_a.std(axis=0)
    mean_b = X_b.mean(axis=0)
    std_b  = X_b.std(axis=0)

    mean_gap = np.abs(mean_a - mean_b)
    std_gap  = np.abs(std_a  - std_b)

    # Relative mean shift: how many std-devs apart are the means?
    pooled_std = (std_a + std_b) / 2 + 1e-8
    shift      = mean_gap / pooled_std   # > 1.0 = severe mismatch

    print(f"\n{'='*90}")
    print(f"  FEATURE DISTRIBUTION COMPARISON")
    print(f"  A = {name_a}")
    print(f"  B = {name_b}")
    print(f"{'='*90}")
    print(f"\n  {'Feature':<22}  {'Mean A':>8}  {'Mean B':>8}  {'|Gap|':>8}  "
          f"{'Std A':>8}  {'Std B':>8}  {'Shift(σ)':>9}  {'Severity'}")
    print(f"  {'-'*88}")

    rows = []
    for i in range(F):
        sev = ("!!! SEVERE " if shift[i] > 2.0 else
               "!!  HIGH   " if shift[i] > 1.0 else
               "!   MEDIUM " if shift[i] > 0.5 else
               "    ok     ")
        rows.append((shift[i], FEATURE_NAMES[i],
                     mean_a[i], mean_b[i], mean_gap[i],
                     std_a[i],  std_b[i],  shift[i], sev))

    # Sort by severity descending
    rows.sort(key=lambda r: r[0], reverse=True)

    for _, fname, ma, mb, mg, sa, sb, sh, sev in rows:
        print(f"  {fname:<22}  {ma:>8.4f}  {mb:>8.4f}  {mg:>8.4f}  "
              f"{sa:>8.4f}  {sb:>8.4f}  {sh:>9.3f}  {sev}")

    print(f"\n  Shift(sigma) = |mean_A - mean_B| / avg_std")
    print(f"  > 2.0 = SEVERE  (XGBoost will completely fail on this feature)")
    print(f"  > 1.0 = HIGH    (major contribution to mismatch)")
    print(f"  > 0.5 = MEDIUM  (noticeable drift)")
    print(f"  < 0.5 = ok      (acceptable)")

    severe = [(r[1], r[7]) for r in rows if r[7] > 2.0]
    high   = [(r[1], r[7]) for r in rows if 1.0 < r[7] <= 2.0]

    print(f"\n  SUMMARY")
    print(f"  -------")
    print(f"  Severe mismatch features ({len(severe)}): "
          + (", ".join(f"{n} ({s:.2f}s)" for n, s in severe) or "none"))
    print(f"  High   mismatch features ({len(high)}):   "
          + (", ".join(f"{n} ({s:.2f}s)" for n, s in high)   or "none"))

    print(f"\n  RECOMMENDATION")
    print(f"  --------------")
    if len(severe) + len(high) >= 4:
        print(f"  The two datasets are in VERY different feature spaces.")
        print(f"  Per-session z-score normalization is required before merging.")
        print(f"  Run: python train_xgboost.py --normalize-per-session")
    elif len(severe) + len(high) >= 1:
        print(f"  Moderate drift detected. Per-session normalization will help.")
        print(f"  Alternatively, retrain XGBoost on features.npz alone.")
    else:
        print(f"  Distributions are close enough. Retraining on merged data")
        print(f"  without normalization should work.")

    return severe, high


def class_distribution(y, name):
    from collections import Counter
    try:
        from emotion_model import EMOTIONS
    except Exception:
        EMOTIONS = ["NORMAL","DROWSY","DISTRACTED","ANGRY","STRESS","FEAR","CONFUSED"]

    dist = Counter(y.tolist())
    print(f"\n  Class distribution — {name}:")
    for i, em in enumerate(EMOTIONS):
        count = dist.get(i, 0)
        bar   = "█" * (count // 20)
        print(f"    {em:12s} [{i}]: {count:>5}  {bar}")


def main(args):
    print(f"\nLoading datasets...")
    X_a, y_a = load_mean_frame(args.a)
    X_b, y_b = load_mean_frame(args.b)

    class_distribution(y_a, os.path.basename(args.a))
    class_distribution(y_b, os.path.basename(args.b))

    compare(X_a, os.path.basename(args.a),
            X_b, os.path.basename(args.b))

    print(f"\n  Next step: python train_xgboost.py  (after deciding on fix strategy)")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="data/features_combined.npz",
                        help="XGBoost training data")
    parser.add_argument("--b", default="data/features.npz",
                        help="Personal LSTM / evaluation data")
    args = parser.parse_args()
    main(args)