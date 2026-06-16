"""
dropout_ablation.py
-------------------
Trains LSTM with different dropout values and compares performance.
Tests: 0.1, 0.2, 0.3, 0.4, 0.5

Usage:
    python dropout_ablation.py --data data/features_lstm_train.npz
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from emotion_model import EmotionLSTM, EmotionDataset, train_epoch, eval_epoch

EMOTIONS    = ["NORMAL","DROWSY","DISTRACTED","ANGRY","STRESS","FEAR","CONFUSED"]
NUM_CLASSES = len(EMOTIONS)
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3
K_FOLDS     = 5
DROPOUTS    = [0.1, 0.2, 0.3, 0.4, 0.5]


def run_kfold(X_train, y_train, dropout, device):
    from sklearn.utils.class_weight import compute_class_weight
    skf          = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_results = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        scaler   = StandardScaler()
        B, T, F  = X_tr.shape
        X_tr_sc  = scaler.fit_transform(X_tr.reshape(-1, F)).reshape(B, T, F)
        Bv       = X_val.shape[0]
        X_val_sc = scaler.transform(X_val.reshape(-1, F)).reshape(Bv, T, F)

        tr_dl  = DataLoader(EmotionDataset(X_tr_sc,  y_tr),
                            batch_size=BATCH_SIZE, shuffle=True)
        val_dl = DataLoader(EmotionDataset(X_val_sc, y_val),
                            batch_size=BATCH_SIZE)

        model = EmotionLSTM(use_attention=True, dropout=dropout).to(device)

        cls_weights   = compute_class_weight('balanced',
                            classes=np.unique(y_tr), y=y_tr)
        weight_tensor = torch.zeros(NUM_CLASSES, dtype=torch.float32).to(device)
        for i, cls in enumerate(np.unique(y_tr)):
            weight_tensor[cls] = cls_weights[i]
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimiser, patience=5, factor=0.5)

        best_fold_acc = 0.0
        for epoch in range(1, EPOCHS + 1):
            tr_loss, tr_acc   = train_epoch(model, tr_dl, criterion, optimiser, device)
            val_loss, val_acc = eval_epoch(model, val_dl, criterion, device)
            scheduler.step(val_loss)
            if val_acc > best_fold_acc:
                best_fold_acc = val_acc

        fold_results.append(best_fold_acc)

    mean = np.mean(fold_results)
    std  = np.std(fold_results)
    return mean, std, fold_results


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Data  : {args.data}")

    data     = np.load(args.data)
    X, y     = data["X"], data["y"]
    print(f"Loaded: X={X.shape}  y={y.shape}")

    # Same holdout split as emotion_model.py
    X_train, X_eval, y_train, y_eval = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    print(f"Train: {len(y_train)}  Holdout: {len(y_eval)}")

    results = {}

    print(f"\n{'='*60}")
    print(f"  DROPOUT ABLATION STUDY")
    print(f"  Testing: {DROPOUTS}")
    print(f"  Each dropout trains {K_FOLDS}-fold CV x {EPOCHS} epochs")
    print(f"{'='*60}\n")

    for dropout in DROPOUTS:
        print(f"-- Dropout = {dropout} {'<-- current default' if dropout == 0.3 else ''} --")
        mean, std, folds = run_kfold(X_train, y_train, dropout, device)
        results[dropout] = (mean, std, folds)
        print(f"   Fold accuracies : {[f'{v:.3f}' for v in folds]}")
        print(f"   Mean            : {mean:.3f}")
        print(f"   Std             : {std:.3f}\n")

    # Summary table
    print(f"\n{'='*60}")
    print(f"  DROPOUT ABLATION SUMMARY")
    print(f"{'='*60}")
    print(f"\n  {'Dropout':>10}  {'Mean Acc':>10}  {'Std':>8}  {'vs Default':>12}  Verdict")
    print(f"  {'-'*55}")

    default_mean = results[0.3][0]
    best_dropout = max(results, key=lambda d: results[d][0])

    for dropout, (mean, std, _) in sorted(results.items()):
        diff    = mean - default_mean
        marker  = " <-- DEFAULT" if dropout == 0.3 else ""
        marker  = " <-- BEST" if dropout == best_dropout and dropout != 0.3 else marker
        verdict = ("Underfitting (too low)"  if dropout <= 0.1 else
                   "Good"                    if dropout == 0.2 else
                   "Default"                 if dropout == 0.3 else
                   "Aggressive"              if dropout == 0.4 else
                   "Too aggressive")
        print(f"  {dropout:>10.1f}  {mean:>10.3f}  {std:>8.3f}  "
              f"{diff:>+11.3f}  {verdict}{marker}")

    print(f"\n  Recommendation: use dropout = {best_dropout:.1f}")
    print(f"  (highest mean CV accuracy across 5 folds)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/features_lstm_train.npz")
    args = parser.parse_args()
    main(args)