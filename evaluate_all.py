"""
evaluate_all.py
---------------
Evaluates all components of the emotion detection system separately
and in fusion on the personal LSTM dataset (features.npz).

Components evaluated:
  1. LSTM alone
  2. XGBoost alone
  3. Rule engine alone (threshold-based)
  4. LSTM + XGBoost fusion (no rule engine)
  5. Full fusion (LSTM + XGBoost + Rule engine)

Usage:
    python evaluate_all.py
    python evaluate_all.py --data data/features.npz
"""

import os
import sys
import argparse
import numpy as np
import torch
import joblib
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score)
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from emotion_model     import EmotionLSTM, EMOTIONS, NUM_CLASSES, SEQ_LEN
from train_xgboost     import XGBPredictor, add_interactions
from rule_engine       import RuleEngine
from feature_extractor import FEATURE_NAMES


# ── Helpers ────────────────────────────────────────────────────────────────
def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_results(y_true, y_pred, title):
    present = sorted(set(y_true.tolist()))
    names   = [EMOTIONS[i] for i in present]
    acc     = accuracy_score(y_true, y_pred)

    print(f"\n-- {title} ------------------------------------------")
    print(f"  Overall Accuracy : {acc:.3f} ({acc*100:.1f}%)")
    print()
    print(classification_report(y_true, y_pred,
                                 labels=present,
                                 target_names=names,
                                 zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=present)
    print("Confusion Matrix:")
    header = "".join(f"{n:>12}" for n in names)
    print(f"{'':12}{header}")
    for i, row in enumerate(cm):
        row_str = "".join(f"{v:>12}" for v in row)
        print(f"{names[i]:12}{row_str}")

    return acc


# ── 1. LSTM Evaluation ─────────────────────────────────────────────────────
def evaluate_lstm(X, y, model_path, scaler_path, device):
    print_header("1. LSTM MODEL EVALUATION")

    if not os.path.exists(model_path):
        print(f"  Model not found: {model_path}")
        return None

    scaler = joblib.load(scaler_path)
    model  = EmotionLSTM(use_attention=False).to(device)

    # Try loading — handle both attention and no-attention
    try:
        model.load_state_dict(
            torch.load(model_path, map_location=device))
    except Exception:
        model = EmotionLSTM(use_attention=True).to(device)
        model.load_state_dict(
            torch.load(model_path, map_location=device))

    model.eval()

    B, T, F  = X.shape
    X_scaled = scaler.transform(X.reshape(-1, F)).reshape(B, T, F)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(X_tensor)
        y_pred = logits.argmax(1).cpu().numpy()

    return print_results(y, y_pred, "LSTM")


# ── 2. XGBoost Evaluation ──────────────────────────────────────────────────
def evaluate_xgb(X, y, model_path, scaler_path, rmap_path):
    print_header("2. XGBOOST MODEL EVALUATION")

    if not os.path.exists(model_path):
        print(f"  Model not found: {model_path}")
        return None

    model       = joblib.load(model_path)
    scaler      = joblib.load(scaler_path)
    reverse_map = joblib.load(rmap_path) if os.path.exists(rmap_path) else {}

    # Use mean of all frames + interaction features (same as training pipeline)
    X_mid = X.mean(axis=1)         # (N, 15)
    X_ext = add_interactions(X_mid) # (N, 20)
    X_sc  = scaler.transform(X_ext)

    y_remapped = model.predict(X_sc)

    # Map back to original labels
    y_pred = np.array([reverse_map.get(int(p), int(p))
                       for p in y_remapped])

    # Only evaluate on classes XGBoost knows
    known_classes = set(reverse_map.values())
    mask          = np.array([yi in known_classes for yi in y])
    y_eval        = y[mask]
    y_pred_eval   = y_pred[mask]

    print(f"  Note: Evaluating on {mask.sum()} samples where XGBoost"
          f" has training data")
    print(f"  Classes covered: {[EMOTIONS[c] for c in sorted(known_classes)]}")
    print(f"  Classes excluded (STRESS/CONFUSED -- LSTM only): "
          f"{[EMOTIONS[i] for i in range(NUM_CLASSES) if i not in known_classes]}")

    return print_results(y_eval, y_pred_eval, "XGBoost")


# ── 3. Rule Engine Evaluation ──────────────────────────────────────────────
def evaluate_rule_engine(X, y, scaler_path):
    print_header("3. RULE ENGINE EVALUATION")

    scaler  = joblib.load(scaler_path)
    B, T, F = X.shape
    X_mid   = X[:, 15, :]   # middle frame raw (unscaled -- rule engine uses raw)

    y_pred      = []
    rule_engine = RuleEngine(fps=30)

    # Simulate calibration with first 150 samples
    print("  Simulating calibration on first 150 samples...")
    for i in range(min(150, len(X_mid))):
        feat_dict = {FEATURE_NAMES[j]: float(X_mid[i, j])
                     for j in range(F)}
        rule_engine._update_baseline(feat_dict)

    if not rule_engine.baseline_ready:
        # Force baseline from median of all samples
        median_feats = np.median(X_mid, axis=0)
        rule_engine.baseline = {FEATURE_NAMES[j]: float(median_feats[j])
                                 for j in range(F)}
        rule_engine.baseline_ready = True
        print("  Baseline forced from dataset median")

    # Evaluate
    for i in range(len(X_mid)):
        feat_dict = {FEATURE_NAMES[j]: float(X_mid[i, j])
                     for j in range(F)}
        emotion, conf = rule_engine.update(feat_dict)
        if emotion is not None and conf > 0.28:
            pred_idx = EMOTIONS.index(emotion)
        else:
            pred_idx = 0   # NORMAL when no rule fires
        y_pred.append(pred_idx)

    y_pred = np.array(y_pred)
    return print_results(y, y_pred, "Rule Engine")


# ── 4. LSTM + XGBoost Fusion (no rules) ───────────────────────────────────
def evaluate_lstm_xgb_fusion(X, y, lstm_path, scaler_lstm_path,
                               xgb_path, scaler_xgb_path,
                               rmap_path, device):
    print_header("4. LSTM + XGBOOST FUSION (no rule engine)")

    if not os.path.exists(lstm_path) or not os.path.exists(xgb_path):
        print("  One or both models not found.")
        return None

    # Load LSTM
    scaler_lstm = joblib.load(scaler_lstm_path)
    try:
        lstm = EmotionLSTM(use_attention=False).to(device)
        lstm.load_state_dict(torch.load(lstm_path, map_location=device))
    except Exception:
        lstm = EmotionLSTM(use_attention=True).to(device)
        lstm.load_state_dict(torch.load(lstm_path, map_location=device))
    lstm.eval()

    B, T, F   = X.shape
    X_sc_lstm = scaler_lstm.transform(X.reshape(-1, F)).reshape(B, T, F)
    X_tensor  = torch.tensor(X_sc_lstm, dtype=torch.float32).to(device)
    with torch.no_grad():
        lstm_probs = torch.softmax(lstm(X_tensor), dim=-1).cpu().numpy()

    # Load XGBoost
    xgb_model   = joblib.load(xgb_path)
    scaler_xgb  = joblib.load(scaler_xgb_path)
    reverse_map = joblib.load(rmap_path) if os.path.exists(rmap_path) else {}

    X_mid    = X.mean(axis=1)
    X_ext    = add_interactions(X_mid)
    X_sc_xgb = scaler_xgb.transform(X_ext)
    xgb_raw  = xgb_model.predict_proba(X_sc_xgb)

    # Map XGBoost probs to full 7-class vector
    xgb_probs = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    for j, cls in enumerate(xgb_model.classes_):
        orig = reverse_map.get(int(cls), int(cls))
        if 0 <= orig < NUM_CLASSES:
            xgb_probs[:, orig] = xgb_raw[:, j]

    # Fuse: 0.60 LSTM + 0.40 XGBoost
    # LSTM gets full authority on STRESS(4) and CONFUSED(6)
    fused = 0.60 * lstm_probs + 0.40 * xgb_probs
    for cls in [4, 6]:
        fused[:, cls] = lstm_probs[:, cls] * 0.85
    fused = fused / (fused.sum(axis=1, keepdims=True) + 1e-8)

    y_pred = fused.argmax(axis=1)
    return print_results(y, y_pred, "LSTM + XGBoost Fusion")


# ── 5. Full Fusion (LSTM + XGBoost + Rule Engine) ─────────────────────────
def evaluate_full_fusion(X, y, lstm_path, scaler_lstm_path,
                          xgb_path, scaler_xgb_path,
                          rmap_path, device):
    print_header("5. FULL FUSION (LSTM + XGBoost + Rule Engine)")

    if not os.path.exists(lstm_path) or not os.path.exists(xgb_path):
        print("  One or both models not found.")
        return None

    # Load LSTM
    scaler_lstm = joblib.load(scaler_lstm_path)
    try:
        lstm = EmotionLSTM(use_attention=False).to(device)
        lstm.load_state_dict(torch.load(lstm_path, map_location=device))
    except Exception:
        lstm = EmotionLSTM(use_attention=True).to(device)
        lstm.load_state_dict(torch.load(lstm_path, map_location=device))
    lstm.eval()

    B, T, F   = X.shape
    X_sc_lstm = scaler_lstm.transform(X.reshape(-1, F)).reshape(B, T, F)
    X_tensor  = torch.tensor(X_sc_lstm, dtype=torch.float32).to(device)
    with torch.no_grad():
        lstm_probs = torch.softmax(lstm(X_tensor), dim=-1).cpu().numpy()

    # Load XGBoost
    xgb_model   = joblib.load(xgb_path)
    scaler_xgb  = joblib.load(scaler_xgb_path)
    reverse_map = joblib.load(rmap_path) if os.path.exists(rmap_path) else {}

    X_mid    = X.mean(axis=1)
    X_ext    = add_interactions(X_mid)
    X_sc_xgb = scaler_xgb.transform(X_ext)
    xgb_raw  = xgb_model.predict_proba(X_sc_xgb)

    xgb_probs = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    for j, cls in enumerate(xgb_model.classes_):
        orig = reverse_map.get(int(cls), int(cls))
        if 0 <= orig < NUM_CLASSES:
            xgb_probs[:, orig] = xgb_raw[:, j]

    # Rule engine -- simulate on middle frame
    X_mid_raw    = X[:, 15, :]
    rule_engine  = RuleEngine(fps=30)
    median_feats = np.median(X_mid_raw, axis=0)
    rule_engine.baseline = {FEATURE_NAMES[j]: float(median_feats[j])
                             for j in range(F)}
    rule_engine.baseline_ready = True

    rule_vecs = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    for i in range(len(X_mid_raw)):
        feat_dict = {FEATURE_NAMES[j]: float(X_mid_raw[i, j])
                     for j in range(F)}
        em, conf  = rule_engine.update(feat_dict)
        vec       = np.zeros(NUM_CLASSES, dtype=np.float32)
        try:
            vec[1] = rule_engine.get_drowsy_score()
            vec[2] = rule_engine.get_distract_score()
        except Exception:
            pass
        total  = vec.sum()
        vec[0] += max(0, 1.0 - total)
        s = vec.sum()
        if s > 0:
            vec /= s
        rule_vecs[i] = vec

    # Full fusion weights
    fused = (0.60 * lstm_probs
           + 0.28 * xgb_probs
           + 0.12 * rule_vecs)

    # LSTM authority on STRESS and CONFUSED
    for cls in [4, 6]:
        fused[:, cls] = lstm_probs[:, cls] * 0.85

    fused  = fused / (fused.sum(axis=1, keepdims=True) + 1e-8)
    y_pred = fused.argmax(axis=1)
    return print_results(y, y_pred, "Full Fusion")


# ── Summary ────────────────────────────────────────────────────────────────
def print_summary(results):
    print_header("SUMMARY -- All Components")
    print(f"\n  {'Component':<35} {'Accuracy':>10}")
    print(f"  {'-'*45}")
    for name, acc in results.items():
        if acc is not None:
            bar = "█" * int(acc * 40)
            print(f"  {name:<35} {acc*100:>8.1f}%  {bar}")
    print()


# ── Main ───────────────────────────────────────────────────────────────────
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Paths
    lstm_path   = os.path.join("C:/Users/manip/OneDrive/Desktop/models", "emotion_lstm.pt")
    scaler_lstm = os.path.join("C:/Users/manip/OneDrive/Desktop/models", "scaler.pkl")
    xgb_path    = os.path.join(ROOT, "models/xgb_emotion.pkl")
    scaler_xgb  = os.path.join(ROOT, "models/xgb_scaler.pkl")
    rmap_path   = os.path.join(ROOT, "models/xgb_reverse_map.pkl")

    # Load data
    if not os.path.exists(args.data):
        print(f"ERROR: Data file not found: {args.data}")
        sys.exit(1)

    data = np.load(args.data)
    X, y = data["X"], data["y"]
    print(f"\nLoaded: X.shape={X.shape}  y.shape={y.shape}")

    dist = Counter(y.tolist())
    print("Class distribution:",
          {EMOTIONS[k]: v for k, v in sorted(dist.items())})

    # Run all evaluations
    results = {}

    results["1. LSTM alone"] = evaluate_lstm(
        X, y, lstm_path, scaler_lstm, device)

    results["2. XGBoost alone"] = evaluate_xgb(
        X, y, xgb_path, scaler_xgb, rmap_path)

    results["3. Rule Engine alone"] = evaluate_rule_engine(
        X, y, scaler_lstm)

    results["4. LSTM + XGBoost (no rules)"] = evaluate_lstm_xgb_fusion(
        X, y, lstm_path, scaler_lstm,
        xgb_path, scaler_xgb, rmap_path, device)

    results["5. Full Fusion (LSTM+XGB+Rules)"] = evaluate_full_fusion(
        X, y, lstm_path, scaler_lstm,
        xgb_path, scaler_xgb, rmap_path, device)

    print_summary(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/features.npz",
                        help="Path to evaluation dataset (default: personal LSTM data)")
    args = parser.parse_args()
    main(args)