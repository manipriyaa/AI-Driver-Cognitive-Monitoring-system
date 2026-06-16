"""
train_xgboost.py
----------------
Trains an XGBoost classifier on your image-derived feature vectors.
Input  : data/features_combined.npz  shape (N, 30, 15)
Output : models/xgb_emotion.pkl
         models/xgb_scaler.pkl
         models/xgb_reverse_map.pkl

Usage:
    python train_xgboost.py
    python train_xgboost.py --data data/features_combined.npz
    python train_xgboost.py --data data/features_combined.npz --normalize-per-session
    python train_xgboost.py --data data/features_combined.npz --personal data/features.npz --normalize-per-session
"""

import os
import sys
import argparse
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report
import xgboost as xgb

# -- Constants ---------------------------------------------------------------
EMOTIONS     = ["NORMAL", "DROWSY", "DISTRACTED", "ANGRY",
                "STRESS", "FEAR", "CONFUSED"]
NUM_CLASSES  = len(EMOTIONS)
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "models/xgb_emotion.pkl")
SCALER_PATH  = os.path.join(os.path.dirname(__file__), "models/xgb_scaler.pkl")
RMAP_PATH    = os.path.join(os.path.dirname(__file__), "models/xgb_reverse_map.pkl")

# EAR/BFD-related feature indices — most affected by cross-session drift
# These are normalized per-session to remove camera/lighting baseline shift
SESSION_SENSITIVE_INDICES = [0, 1, 2, 3, 4]  # ear_left, ear_right, ear_avg, mar, bfd


# -- Interaction features ----------------------------------------------------
def add_interactions(X):
    """
    Add engineered interaction features to a feature matrix.
    Used in both training and evaluation to ensure consistent feature dimensions.

    X : 2-D numpy array of shape (N, 15)
    Returns a 2-D numpy array of shape (N, 20)
    """
    ear_pitch = X[:, 2]  * X[:, 10]         # ear_avg x head_pitch  (drowsy)
    bfd_slope = X[:, 4]  * X[:, 12]         # bfd x brow_slope_left (angry)
    yaw_diff  = np.abs(X[:, 9]) * X[:, 11]  # |head_yaw| x eye_open_diff (distracted+confused)
    mar_ear   = X[:, 3]  * X[:, 2]          # mar x ear_avg         (fear/yawn)
    lip_jaw   = X[:, 14] * X[:, 7]          # lip_press x jaw       (stress/anger)

    return np.hstack([
        X,
        ear_pitch.reshape(-1, 1),
        bfd_slope.reshape(-1, 1),
        yaw_diff.reshape(-1,  1),
        mar_ear.reshape(-1,   1),
        lip_jaw.reshape(-1,   1),
    ])


def normalize_per_session(X_seq, label="dataset"):
    """
    Z-score normalize session-sensitive features (EAR, BFD, MAR) independently
    per dataset so XGBoost learns relative patterns, not absolute values.

    This removes camera distance / lighting baseline shift between sessions.

    X_seq : (N, 30, 15) raw sequences
    Returns (N, 30, 15) normalized sequences
    """
    X_out = X_seq.copy()
    for idx in SESSION_SENSITIVE_INDICES:
        vals  = X_seq[:, :, idx].flatten()
        mean  = vals.mean()
        std   = vals.std() + 1e-8
        X_out[:, :, idx] = (X_seq[:, :, idx] - mean) / std
        print(f"  [{label}] feature[{idx}] normalized: "
              f"mean {mean:.4f} -> 0.000  std {std:.4f} -> 1.000")
    return X_out


# -- XGBPredictor ------------------------------------------------------------
class XGBPredictor:
    """
    Loads the saved XGBoost model.
    Same interface as EmotionPredictor — call predict(feat_vec) each frame.
    This is the GENERAL model — works for anyone without collect mode.
    """
    def __init__(self, model_path=MODEL_PATH, scaler_path=SCALER_PATH,
                 rmap_path=RMAP_PATH):
        self.ready       = False
        self.reverse_map = {}

        if os.path.exists(model_path) and os.path.exists(scaler_path):
            self.model  = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            if os.path.exists(rmap_path):
                self.reverse_map = joblib.load(rmap_path)
            self.ready = True
            print(f"[XGBPredictor] Model loaded from {model_path}")
            print(f"[XGBPredictor] Reverse map: {self.reverse_map}")
        else:
            print(f"[XGBPredictor] No saved model found at {model_path}")
            print("  Run: python train_xgboost.py")

    def predict(self, feat_vec):
        """
        feat_vec : 1-D numpy array (15,)
        Returns  : (emotion_str, confidence_float, probs_array)
        """
        if not self.ready:
            return "LOADING", 0.0, np.full(NUM_CLASSES, 1.0/NUM_CLASSES,
                                           dtype=np.float32)

        # Add interaction features before scaling (same as training pipeline)
        feat_2d = add_interactions(feat_vec.reshape(1, -1))
        vec     = self.scaler.transform(feat_2d)
        probs   = self.model.predict_proba(vec)[0]

        # Map remapped indices back to original 7-class indices
        full_probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        for remapped_cls, prob in zip(self.model.classes_, probs):
            original_cls = self.reverse_map.get(int(remapped_cls), int(remapped_cls))
            if 0 <= original_cls < NUM_CLASSES:
                full_probs[original_cls] = prob

        idx  = int(full_probs.argmax())
        conf = float(full_probs[idx])
        return EMOTIONS[idx], conf, full_probs


# -- Training ----------------------------------------------------------------
def train(args):
    if not os.path.exists(args.data):
        print(f"ERROR: Data file not found: {args.data}")
        sys.exit(1)

    data     = np.load(args.data)
    X_seq, y = data["X"], data["y"]
    print(f"Loaded: X_seq.shape={X_seq.shape}  y.shape={y.shape}")

    # Optional: merge personal webcam data (features.npz) into training
    if args.personal and os.path.exists(args.personal):
        p_data    = np.load(args.personal)
        X_p, y_p  = p_data["X"], p_data["y"]
        print(f"Personal data: X={X_p.shape}  y={y_p.shape}")

        if args.normalize_per_session:
            print("\nNormalizing session-sensitive features per dataset...")
            X_seq = normalize_per_session(X_seq, label="features_combined")
            X_p   = normalize_per_session(X_p,   label="features_personal")

        X_seq = np.concatenate([X_seq, X_p], axis=0)
        y     = np.concatenate([y,     y_p], axis=0)
        print(f"After merge: X={X_seq.shape}  y={y.shape}")

    elif args.normalize_per_session:
        print("\nNormalizing session-sensitive features...")
        X_seq = normalize_per_session(X_seq, label="features_combined")

    # Mean across sequence frames
    X = X_seq.mean(axis=1)
    print(f"\nUsing mean of all 30 frames -> X.shape={X.shape}")

    # Add interaction features
    X = add_interactions(X)
    print(f"After interaction features -> X.shape={X.shape}")

    # Class distribution
    print("\nClass distribution:")
    for i in range(NUM_CLASSES):
        count = int((y == i).sum())
        if count > 0:
            bar = "█" * (count // 50)
            print(f"  {EMOTIONS[i]:12s} [{i}]: {count:>5}  {bar}")

    classes_present = sorted(set(y.tolist()))
    missing = [EMOTIONS[i] for i in range(NUM_CLASSES) if i not in classes_present]
    print(f"\nClasses present : {[EMOTIONS[i] for i in classes_present]}")
    if missing:
        print(f"Classes missing : {missing}  <- covered by personal LSTM")

    # Remap labels to contiguous 0..N (XGBoost requires no gaps)
    label_map   = {orig: new for new, orig in enumerate(classes_present)}
    reverse_map = {new: orig for orig, new in label_map.items()}
    y_remapped  = np.array([label_map[i] for i in y], dtype=np.int64)
    print(f"\nLabel remap applied: {label_map}")

    # Scale
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = xgb.XGBClassifier(
        n_estimators     = 500,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.7,
        colsample_bytree = 1.0,
        min_child_weight = 5,
        reg_alpha        = 0.1,
        reg_lambda       = 1.5,
        eval_metric      = "mlogloss",
        random_state     = 42,
        n_jobs           = -1,
    )

    # 5-Fold CV
    print("\n-- 5-Fold Cross Validation ----------------------------------------")
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_scaled, y_remapped,
                             cv=skf, scoring="accuracy", n_jobs=-1)
    print(f"  Fold accuracies : {[f'{s:.3f}' for s in scores]}")
    print(f"  Mean            : {scores.mean():.3f}")
    print(f"  Std             : {scores.std():.3f}")

    # Train final model on ALL data
    print("\n-- Training final model on full dataset ---------------------------")
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_remapped)
    model.fit(X_scaled, y_remapped, sample_weight=sample_weights)

    # Classification report
    y_pred        = model.predict(X_scaled)
    present_names = [EMOTIONS[classes_present[i]]
                     for i in sorted(set(y_remapped.tolist()))]
    print("\nClassification report (training set):")
    print(classification_report(y_remapped, y_pred, target_names=present_names))

    # Feature importance
    from feature_extractor import FEATURE_NAMES
    interaction_names = ["ear_pitch", "bfd_slope", "yaw_diff", "mar_ear", "lip_jaw"]
    all_feature_names = list(FEATURE_NAMES) + interaction_names
    print("Feature importances (top 10):")
    ranked = sorted(zip(all_feature_names, model.feature_importances_),
                    key=lambda x: x[1], reverse=True)
    for name, imp in ranked[:10]:
        bar = "█" * int(imp * 200)
        print(f"  {name:20s}: {imp:.4f}  {bar}")

    # Save
    os.makedirs("models", exist_ok=True)
    joblib.dump(model,       MODEL_PATH)
    joblib.dump(scaler,      SCALER_PATH)
    joblib.dump(reverse_map, RMAP_PATH)
    print(f"\nModel       saved -> {MODEL_PATH}")
    print(f"Scaler      saved -> {SCALER_PATH}")
    print(f"Reverse map saved -> {RMAP_PATH}")
    print(f"\nNext step: python main.py")


# -- CLI ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/features_combined.npz",
                        help="Primary XGBoost training data (image dataset features)")
    parser.add_argument("--personal", default=None,
                        help="Optional: path to personal webcam features.npz to merge in")
    parser.add_argument("--normalize-per-session", action="store_true",
                        help="Z-score normalize EAR/BFD per dataset before merging "
                             "(fixes cross-session distribution mismatch)")
    args = parser.parse_args()
    train(args)