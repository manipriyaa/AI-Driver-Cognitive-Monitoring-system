"""
emotion_model.py
----------------
LSTM-based emotion classifier trained on sequences of
geometric feature vectors (15 features x 30 frames).

Emotions:
  0 -> NORMAL/ALERT
  1 -> DROWSY
  2 -> DISTRACTED
  3 -> ANGRY
  4 -> STRESS/ANXIETY
  5 -> FEAR/PANIC
  6 -> CONFUSED

Usage:
  python emotion_model.py --mode train --data data/features.npz
  python emotion_model.py --mode train --data data/features.npz --no-attention
  python emotion_model.py --mode init
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib
import collections


# -- Constants ---------------------------------------------------------------
EMOTIONS    = ["NORMAL", "DROWSY", "DISTRACTED", "ANGRY",
               "STRESS", "FEAR", "CONFUSED"]
NUM_CLASSES = len(EMOTIONS)
FEATURE_DIM = 15
SEQ_LEN     = 30
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.3
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3
K_FOLDS     = 5
HOLDOUT     = 0.20      # 20% permanently held out before any training

MODEL_PATH  = os.path.join(os.path.dirname(__file__),
                           "../models/emotion_lstm.pt")
SCALER_PATH = os.path.join(os.path.dirname(__file__),
                           "../models/scaler.pkl")
EVAL_PATH   = os.path.join(os.path.dirname(__file__),
                           "data/features_eval.npz")


# -- Dataset -----------------------------------------------------------------
class EmotionDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -- Model -------------------------------------------------------------------
class EmotionLSTM(nn.Module):
    """
    Two-layer LSTM with optional temporal self-attention -> FC head.

    use_attention=True  (default):
        Learns which of the 30 frames matter most for each prediction.

    use_attention=False:
        Uses only the last hidden state. Kept for ablation comparison.
    """
    def __init__(self,
                 input_size    = FEATURE_DIM,
                 hidden_size   = HIDDEN_SIZE,
                 num_layers    = NUM_LAYERS,
                 num_classes   = NUM_CLASSES,
                 dropout       = DROPOUT,
                 use_attention = True):
        super().__init__()

        self.use_attention = use_attention

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.Tanh(),
                nn.Linear(hidden_size // 2, 1)
            )

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)             # (B, T, H)

        if self.use_attention:
            scores  = self.attention(out) # (B, T, 1)
            weights = torch.softmax(scores, dim=1)
            context = (weights * out).sum(dim=1)    # (B, H)
        else:
            context = out[:, -1, :]       # (B, H)

        return self.head(context)         # (B, num_classes)


# -- Training utilities ------------------------------------------------------
def train_epoch(model, loader, criterion, optimiser, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimiser.zero_grad()
        logits = model(X)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss   = criterion(logits, y)
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


def train_with_kfold(X, y, device, use_attention=True):
    """
    Proper training pipeline:
      1. Split 20% as permanent holdout BEFORE any training (saved to features_eval.npz)
      2. K-fold CV on remaining 80% to find best architecture/weights
      3. Refit scaler on ALL 80% training data
      4. Save model + scaler fitted on full training set

    This means evaluate_all.py tests on data the model has NEVER seen.
    """

    # -- Step 1: permanent holdout split ------------------------------------
    print(f"\n  Splitting {HOLDOUT*100:.0f}% as permanent holdout test set...")
    X_train, X_eval, y_train, y_eval = train_test_split(
        X, y,
        test_size   = HOLDOUT,
        stratify    = y,
        random_state= 42
    )

    # Save eval set — evaluate_all.py will use this, never seen during training
    os.makedirs(os.path.dirname(EVAL_PATH) or ".", exist_ok=True)
    np.savez_compressed(EVAL_PATH, X=X_eval, y=y_eval)
    print(f"  Holdout test set saved -> {EVAL_PATH}")
    print(f"  Train: {len(y_train)} samples  |  Holdout: {len(y_eval)} samples")

    dist = collections.Counter(y_eval.tolist())
    print(f"  Holdout class breakdown: "
          + "  ".join(f"{EMOTIONS[k]}:{v}" for k, v in sorted(dist.items())))

    print(f"\n  Attention mechanism : {'ON' if use_attention else 'OFF'}")
    print(f"  Dropout             : {DROPOUT}")
    print(f"  Class weighting     : ON (balanced)\n")

    # -- Step 2: K-fold CV on training set only -----------------------------
    skf          = StratifiedKFold(n_splits=K_FOLDS, shuffle=True,
                                   random_state=42)
    best_val_acc = 0.0
    fold_results = []
    best_state   = None

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"\n-- Fold {fold+1}/{K_FOLDS} ------------------")

        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        # Scale per fold -- fit on train only
        scaler  = StandardScaler()
        B, T, F = X_tr.shape
        X_tr_sc = scaler.fit_transform(X_tr.reshape(-1, F)).reshape(B, T, F)
        Bv      = X_val.shape[0]
        X_val_sc= scaler.transform(X_val.reshape(-1, F)).reshape(Bv, T, F)

        tr_ds  = EmotionDataset(X_tr_sc, y_tr)
        val_ds = EmotionDataset(X_val_sc, y_val)
        tr_dl  = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)

        model = EmotionLSTM(use_attention=use_attention).to(device)

        cls_weights   = compute_class_weight(
                            class_weight='balanced',
                            classes=np.unique(y_tr),
                            y=y_tr)
        weight_tensor = torch.zeros(NUM_CLASSES, dtype=torch.float32).to(device)
        for i, cls in enumerate(np.unique(y_tr)):
            weight_tensor[cls] = cls_weights[i]
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        optimiser = torch.optim.Adam(model.parameters(), lr=LR,
                                     weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimiser, patience=5, factor=0.5)

        best_fold_acc = 0.0
        for epoch in range(1, EPOCHS + 1):
            tr_loss, tr_acc   = train_epoch(model, tr_dl,
                                            criterion, optimiser, device)
            val_loss, val_acc = eval_epoch(model, val_dl,
                                           criterion, device)
            scheduler.step(val_loss)

            if epoch % 10 == 0:
                print(f"  Ep {epoch:3d} | "
                      f"tr_loss {tr_loss:.4f} tr_acc {tr_acc:.3f} | "
                      f"val_loss {val_loss:.4f} val_acc {val_acc:.3f}")

            if val_acc > best_fold_acc:
                best_fold_acc = val_acc

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state   = {k: v.cpu().clone()
                                for k, v in model.state_dict().items()}
                print(f"  New best model (val_acc={val_acc:.3f})")

        fold_results.append(best_fold_acc)
        print(f"  Fold {fold+1} best val_acc: {best_fold_acc:.3f}")

    # -- Step 3: Refit scaler on ALL 80% training data ----------------------
    # This is important — the saved scaler must match the saved model weights
    # The K-fold scalers were per-fold; this one covers the full training set
    print(f"\n-- Fitting final scaler on full training set ({len(y_train)} samples)...")
    final_scaler = StandardScaler()
    B, T, F      = X_train.shape
    final_scaler.fit(X_train.reshape(-1, F))

    # -- Step 4: Save best model + final scaler -----------------------------
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    best_model = EmotionLSTM(use_attention=use_attention).to(device)
    best_model.load_state_dict(best_state)
    torch.save(best_model.state_dict(), MODEL_PATH)
    joblib.dump(final_scaler, SCALER_PATH)

    print(f"\n-- K-Fold Results (on 80% training data, NOT holdout) ----------")
    print(f"  Attention           : {'ON' if use_attention else 'OFF'}")
    print(f"  Fold accuracies     : {[f'{v:.3f}' for v in fold_results]}")
    print(f"  Mean                : {np.mean(fold_results):.3f}")
    print(f"  Std                 : {np.std(fold_results):.3f}")
    print(f"  Best overall        : {best_val_acc:.3f}")
    print(f"  Model saved to      : {MODEL_PATH}")
    print(f"  Scaler saved to     : {SCALER_PATH}")
    print(f"\n  NOTE: K-fold accuracy above is on training folds.")
    print(f"  For HONEST accuracy run:")
    print(f"  py -3.11 evaluate_all.py --data {EVAL_PATH}")

    return np.mean(fold_results), np.std(fold_results)


# -- Data collection helper --------------------------------------------------
class FeatureCollector:
    def __init__(self, seq_len=SEQ_LEN):
        self.seq_len      = seq_len
        self.buffer       = []
        self.samples      = []
        self.stride       = 5
        self._frame_count = 0

    def add_frame(self, feat_vec, label):
        self.buffer.append(feat_vec.copy())
        self._frame_count += 1
        if len(self.buffer) > self.seq_len:
            self.buffer.pop(0)
        if (len(self.buffer) == self.seq_len and
                self._frame_count % self.stride == 0):
            seq = np.stack(self.buffer, axis=0)
            self.samples.append((seq, label))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not self.samples:
            print("No samples collected yet.")
            return
        X = np.stack([s[0] for s in self.samples])
        y = np.array([s[1] for s in self.samples])
        np.savez_compressed(path, X=X, y=y)
        print(f"Saved {len(y)} sequences to {path}")
        dist = {EMOTIONS[i]: int((y == i).sum())
                for i in range(NUM_CLASSES) if (y == i).sum() > 0}
        print(f"Class distribution: {dist}")


# -- Inference wrapper -------------------------------------------------------
class EmotionPredictor:
    """
    Loads the saved model and scaler.
    Call predict(feat_vec) each frame -- maintains the sliding window.
    """
    def __init__(self, model_path=MODEL_PATH, scaler_path=SCALER_PATH,
                 device=None, prob_smoothing=0.80, use_attention=True):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = SEQ_LEN
        self.buffer  = []
        self.ready   = False

        self._prob_alpha   = float(prob_smoothing)
        self._smooth_probs = np.full(NUM_CLASSES, 1.0/NUM_CLASSES,
                                     dtype=np.float32)

        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                self.model = EmotionLSTM(use_attention=use_attention).to(self.device)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            except RuntimeError:
                self.model = EmotionLSTM(use_attention=False).to(self.device)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device))
            self.model.eval()
            self.scaler = joblib.load(scaler_path)
            self.ready  = True
            attn_str    = "with attention" if use_attention else "no attention"
            print(f"[EmotionPredictor] Model loaded ({attn_str})")
        else:
            print("[EmotionPredictor] No saved model found. "
                  "Run training first.")
            self.model  = EmotionLSTM(
                use_attention=use_attention).to(self.device)
            self.model.eval()
            self.scaler = None

    @torch.no_grad()
    def predict(self, feat_vec):
        """
        feat_vec : 1-D numpy array (FEATURE_DIM,)
        Returns  : (emotion_str, confidence_float, probs_array)
        """
        self.buffer.append(feat_vec.copy())
        if len(self.buffer) > self.seq_len:
            self.buffer.pop(0)

        if len(self.buffer) < self.seq_len:
            self._smooth_probs = np.full(NUM_CLASSES, 1.0/NUM_CLASSES,
                                         dtype=np.float32)
            return "LOADING", 0.0, np.zeros(NUM_CLASSES)

        seq = np.stack(self.buffer, axis=0)

        if self.scaler:
            seq = self.scaler.transform(seq)

        tensor    = torch.tensor(seq, dtype=torch.float32) \
                        .unsqueeze(0).to(self.device)
        logits    = self.model(tensor)
        raw_probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

        self._smooth_probs = (self._prob_alpha * self._smooth_probs
                              + (1.0 - self._prob_alpha) * raw_probs)

        probs = self._smooth_probs.copy()
        idx   = int(probs.argmax())
        conf  = float(probs[idx])
        return EMOTIONS[idx], conf, probs


# -- CLI entry point ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "init", "ablation"],
                        default="init")
    parser.add_argument("--data",         default="data/features.npz")
    parser.add_argument("--no-attention", action="store_true",
                        help="Train without attention (for ablation)")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if args.mode == "init":
        model = EmotionLSTM(use_attention=True)
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Initialised fresh model -> {MODEL_PATH}")

    elif args.mode == "train":
        if not os.path.exists(args.data):
            print(f"Data file not found: {args.data}")
            exit(1)
        data = np.load(args.data)
        X, y = data["X"], data["y"]
        print(f"Device: {device}")
        print(f"Loaded dataset: X.shape={X.shape}  y.shape={y.shape}")
        dist = collections.Counter(y.tolist())
        print("Class distribution:",
              {EMOTIONS[k]: v for k, v in sorted(dist.items())})
        use_attn = not args.no_attention
        train_with_kfold(X, y, device, use_attention=use_attn)

    elif args.mode == "ablation":
        if not os.path.exists(args.data):
            print(f"Data file not found: {args.data}")
            exit(1)
        data = np.load(args.data)
        X, y = data["X"], data["y"]
        print(f"Loaded dataset: X.shape={X.shape}  y.shape={y.shape}")

        print("\n" + "="*50)
        print("ABLATION: Training WITH attention")
        print("="*50)
        mean_with, std_with = train_with_kfold(
            X, y, device, use_attention=True)

        import shutil
        shutil.copy(MODEL_PATH, MODEL_PATH.replace(".pt", "_attention.pt"))

        print("\n" + "="*50)
        print("ABLATION: Training WITHOUT attention")
        print("="*50)
        mean_without, std_without = train_with_kfold(
            X, y, device, use_attention=False)

        print("\n" + "="*50)
        print("ABLATION RESULTS SUMMARY")
        print("="*50)
        print(f"  With attention    : {mean_with:.3f} +/- {std_with:.3f}")
        print(f"  Without attention : {mean_without:.3f} +/- {std_without:.3f}")
        improvement = (mean_with - mean_without) * 100
        print(f"  Improvement       : {improvement:+.1f}%")
        print("="*50)