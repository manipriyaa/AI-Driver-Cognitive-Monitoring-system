"""
prepare_dataset.py
------------------
Converts your image dataset folders into features.npz
ready to feed directly into emotion_model.py --mode train

Expected folder structure:
    dataset/
    ├── emotions/
    │   ├── train/  → angry/, surprised/, distracted/, neutral/
    │   └── test/   → angry/, surprised/, distracted/, neutral/
    └── drowsy/
        ├── train/  → drowsy/, active/
        └── test/   → drowsy/, active/

Output:
    data/features_train.npz   shape: (N, 30, 15)
    data/features_test.npz    shape: (M, 30, 15)
    data/features_combined.npz  (train + test merged, for K-fold CV)

Usage:
    python prepare_dataset.py
    python prepare_dataset.py --dataset_root /path/to/your/dataset
    python prepare_dataset.py --noise 0.003 --workers 4
"""

import os
import sys
import argparse
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings("ignore")

# ── Import your own feature extractor ─────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import extract_features, FEATURE_NAMES

# ── Label mapping ──────────────────────────────────────────────────────────
EMOTIONS = ["NORMAL", "DROWSY", "DISTRACTED", "ANGRY",
            "STRESS", "FEAR", "CONFUSED"]

# folder_name → label index
FOLDER_LABEL_MAP = {
    # your actual folder names (case-insensitive handled below)
    "neutral":    0,   # NORMAL
    "active":     0,   # NORMAL
    "drowsy":     1,   # DROWSY
    "fatigue":    1,   # DROWSY — your folder name
    "distracted": 2,   # DISTRACTED
    "angry":      3,   # ANGRY
    "anger":      3,   # ANGRY — your folder name
    "surprised":  5,   # FEAR
    "surprise":   5,   # FEAR — your folder name
    "fear":       5,   # FEAR — your folder name
    "safe_driving":     0,   # NORMAL
    "talking_phone":    2,   # DISTRACTED
    "texting_phone":    2,   # DISTRACTED
    "turning":          2,   # DISTRACTED
    "other_activities": 2,   # DISTRACTED
    "c0": 0,   # NORMAL - safe driving
    "c1": 2,   # DISTRACTED - texting right
    "c2": 2,   # DISTRACTED - talking phone right
    "c3": 2,   # DISTRACTED - texting left
    "c4": 2,   # DISTRACTED - talking phone left
    "c5": 2,   # DISTRACTED - radio/eating
    "c6": 2,   # DISTRACTED - drinking
    "c7": 2,   # DISTRACTED - reaching behind
    "c8": 2,   # DISTRACTED - hair/makeup
    "c9": 2,   # DISTRACTED - talking to passenger
}

FEATURE_DIM = len(FEATURE_NAMES)   # 15
SEQ_LEN     = 30

# ── MediaPipe setup ────────────────────────────────────────────────────────
# One FaceMesh instance per thread to avoid conflicts
def make_face_mesh():
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode    = True,   # IMPORTANT: True for images, not video
        max_num_faces        = 1,
        refine_landmarks     = True,
        min_detection_confidence = 0.4,
        min_tracking_confidence  = 0.4,
    )


# ── Core: image → feature vector ──────────────────────────────────────────
def image_to_feat_vec(img_path, face_mesh):
    """
    Returns a (15,) float32 feature vector, or None if no face detected.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None

    # Resize to standard size for speed (keeps aspect ratio)
    h, w = img.shape[:2]
    if max(h, w) > 640:
        scale = 640 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None

    try:
        _, feat_vec = extract_features(results.multi_face_landmarks[0])
        # Sanity check — reject NaN / Inf
        if not np.all(np.isfinite(feat_vec)):
            return None
        return feat_vec.astype(np.float32)
    except Exception:
        return None


# ── Core: feat_vec → sequence of 30 frames ────────────────────────────────
def vec_to_sequence(feat_vec, seq_len=SEQ_LEN, noise_std=0.003):
    """
    Converts a single feature vector to a (seq_len, 15) sequence.

    Strategy: Option B — gaussian noise augmentation
    Each of the 30 frames gets slightly different noise added.
    This simulates natural micro-movement and teaches the LSTM
    that a stable pattern across time = that emotion.

    noise_std=0.003 is ~1% of typical feature range (0–0.3).
    Increase to 0.006 for more augmentation diversity.
    """
    seq = np.stack([
        feat_vec + np.random.normal(0, noise_std, FEATURE_DIM).astype(np.float32)
        for _ in range(seq_len)
    ], axis=0)   # (30, 15)
    return seq


# ── Process one folder ────────────────────────────────────────────────────
def process_folder(folder_path, label, noise_std, max_images=None):
    """
    Processes all images in a folder.
    Returns list of (sequence, label) tuples.
    """
    # Supported extensions
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    image_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if os.path.splitext(f.lower())[1] in exts
    ]

    if not image_files:
        print(f"  ⚠ No images found in {folder_path}")
        return []

    if max_images and len(image_files) > max_images:
        # Random subsample to cap class size (balance dataset)
        rng = np.random.default_rng(42)
        image_files = list(rng.choice(image_files, max_images, replace=False))

    print(f"  Processing {len(image_files):>5} images  "
          f"[label={label} {EMOTIONS[label]}]  ← {os.path.basename(folder_path)}")

    face_mesh = make_face_mesh()
    samples   = []
    skipped   = 0

    for img_path in tqdm(image_files, leave=False,
                         desc=f"  {EMOTIONS[label]:12s}"):
        feat_vec = image_to_feat_vec(img_path, face_mesh)
        if feat_vec is None:
            skipped += 1
            continue
        seq = vec_to_sequence(feat_vec, noise_std=noise_std)
        samples.append((seq, label))

    face_mesh.close()

    if skipped:
        print(f"    ↳ Skipped {skipped} images (no face / bad quality)")

    return samples


# ── Dataset scanner ────────────────────────────────────────────────────────
def scan_dataset(dataset_root):
    """
    Walks the dataset root and returns a list of (folder_path, label, split).
    split is 'train' or 'test'.
    """
    found = []

    for subdir in os.listdir(dataset_root):
        subdir_path = os.path.join(dataset_root, subdir)
        if not os.path.isdir(subdir_path):
            continue

        for split in ['train', 'test']:
            split_path = os.path.join(subdir_path, split)
            if not os.path.isdir(split_path):
                continue

            for class_folder in os.listdir(split_path):
                class_path = os.path.join(split_path, class_folder)
                if not os.path.isdir(class_path):
                    continue

                folder_key = class_folder.lower().strip()
                if folder_key not in FOLDER_LABEL_MAP:
                    print(f"  ⚠ Unknown folder '{class_folder}' — "
                          f"add it to FOLDER_LABEL_MAP to include it")
                    continue

                label = FOLDER_LABEL_MAP[folder_key]
                found.append((class_path, label, split))

    return found


# ── Main ───────────────────────────────────────────────────────────────────
def main(args):
    os.makedirs("data", exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Dataset root : {args.dataset_root}")
    print(f"  Noise std    : {args.noise}")
    print(f"  Max per class: {args.max_per_class or 'unlimited'}")
    print(f"{'='*60}\n")

    # Scan all folders
    entries = scan_dataset(args.dataset_root)
    if not entries:
        print("ERROR: No matching folders found. "
              "Check your dataset_root path and FOLDER_LABEL_MAP.")
        sys.exit(1)

    # Separate train / test
    train_entries = [(p, l) for p, l, s in entries if s == 'train']
    test_entries  = [(p, l) for p, l, s in entries if s == 'test']

    print(f"Found {len(train_entries)} train folders, "
          f"{len(test_entries)} test folders\n")

    # ── Process train ──────────────────────────────────────────────────────
    print("── TRAIN ─────────────────────────────────────────")
    train_samples = []
    for folder_path, label in train_entries:
        samples = process_folder(folder_path, label,
                                 args.noise, args.max_per_class)
        train_samples.extend(samples)

    # ── Process test ───────────────────────────────────────────────────────
    print("\n── TEST ──────────────────────────────────────────")
    test_samples = []
    for folder_path, label in test_entries:
        samples = process_folder(folder_path, label,
                                 args.noise, args.max_per_class)
        test_samples.extend(samples)

    # ── Save ───────────────────────────────────────────────────────────────
    def save_npz(samples, path):
        if not samples:
            print(f"  ⚠ No samples to save for {path}")
            return 0
        X = np.stack([s[0] for s in samples]).astype(np.float32)  # (N,30,15)
        y = np.array([s[1] for s in samples], dtype=np.int64)      # (N,)
        np.savez_compressed(path, X=X, y=y)

        # Print class distribution
        dist = {EMOTIONS[i]: int((y == i).sum())
                for i in range(len(EMOTIONS)) if (y == i).sum() > 0}
        print(f"  Saved {len(y):>6} sequences → {path}")
        print(f"  Class distribution: {dist}")
        return len(y)

    print("\n── SAVING ────────────────────────────────────────")
    n_train = save_npz(train_samples, "data/features_train.npz")
    n_test  = save_npz(test_samples,  "data/features_test.npz")

    # Combined (train + test merged) for K-fold CV
    all_samples = train_samples + test_samples
    n_all = save_npz(all_samples, "data/features_combined.npz")

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  ✓ Train   : {n_train} sequences → data/features_train.npz")
    print(f"  ✓ Test    : {n_test}  sequences → data/features_test.npz")
    print(f"  ✓ Combined: {n_all}   sequences → data/features_combined.npz")
    print(f"\n  Next step:")
    print(f"  python emotion_model.py --mode train "
          f"--data data/features_combined.npz")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="dataset",
                        help="Root folder containing your dataset "
                             "(default: ./dataset)")
    parser.add_argument("--noise", type=float, default=0.003,
                        help="Gaussian noise std for sequence augmentation "
                             "(default: 0.003)")
    parser.add_argument("--max_per_class", type=int, default=None,
                        help="Cap images per class folder for balance "
                             "(e.g. --max_per_class 1500). "
                             "Default: use all images.")
    args = parser.parse_args()

    if not os.path.exists(args.dataset_root):
        print(f"ERROR: dataset_root '{args.dataset_root}' not found.")
        print("Usage: python prepare_dataset.py --dataset_root /path/to/dataset")
        sys.exit(1)

    main(args)