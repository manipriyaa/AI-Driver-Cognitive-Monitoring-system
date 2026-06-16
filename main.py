"""
main.py
-------
Real-time driver emotion detection — LSTM + XGBoost + Rule Engine fusion.

Modes:
  --mode detect    → live detection (default)
  --mode collect   → record labelled data
  --mode calibrate → show raw feature values (debug)

Usage:
  python main.py
  python main.py --mode collect
  python main.py --mode calibrate
  python main.py --no-model
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import sys
import os
import time

import rule_engine

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from feature_extractor import extract_features, FEATURE_NAMES
from rule_engine        import RuleEngine
from emotion_model      import (EmotionPredictor, FeatureCollector,
                                EMOTIONS, NUM_CLASSES)
from train_xgboost      import XGBPredictor

# ── Colours ────────────────────────────────────────────────────────────────
EMOTION_COLORS = {
    "NORMAL":     ( 80, 200, 100),
    "DROWSY":     ( 50, 120, 255),
    "DISTRACTED": (200, 180,   0),
    "ANGRY":      (  0,   0, 220),
    "STRESS":     (  0, 165, 255),
    "FEAR":       (200,   0, 200),
    "CONFUSED":   (255, 180,   0),
    "LOADING":    (150, 150, 150),
}
BAR_ACTIVE_COLOR   = (80, 210, 80)
BAR_INACTIVE_COLOR = (60, 60, 60)
PANEL_BG           = (30, 30, 30)
CORNER_COLOR       = (255, 255, 255)

# ── Fusion weights ─────────────────────────────────────────────────────────
# Personalised  (LSTM + XGBoost + Rules)
W_LSTM = 0.60
W_XGB  = 0.28
W_RULE = 0.12

# General  (XGBoost + Rules only)
W_XGB_ONLY  = 0.72
W_RULE_ONLY = 0.28

# Rule engine hard-override threshold
# Only overrides when rule engine is VERY confident (≥ 0.75)
# Prevents drowsy misfiring at lower confidence values
RULE_OVERRIDE_THRESH = 0.75


# ── Fusion ─────────────────────────────────────────────────────────────────
def fuse_probabilities(lstm_probs, xgb_probs, rule_vec,lstm_ready, xgb_ready):
    xgb_probs = xgb_probs.copy()
    if xgb_probs[1] < 0.60:
        xgb_probs[1] = 0.0
        s = xgb_probs.sum()
        if s > 0:
            xgb_probs /= s

    if lstm_ready and xgb_ready:
        base = (W_LSTM * lstm_probs
                + W_XGB  * xgb_probs
                + W_RULE * rule_vec)
        # LSTM-only classes
        for cls in [4, 6]:
            base[cls] = lstm_probs[cls] * 0.85
        s = base.sum()
        if s > 0:
            base /= s
        return base

    elif xgb_ready:
        base = W_XGB_ONLY * xgb_probs + W_RULE_ONLY * rule_vec
        s = base.sum()
        if s > 0:
            base /= s
        return base

    elif lstm_ready:
        base = 0.78 * lstm_probs + 0.22 * rule_vec
        s = base.sum()
        if s > 0:
            base /= s
        return base

    else:
        s = rule_vec.sum()
        return rule_vec / s if s > 0 else rule_vec.copy()


def rule_engine_to_prob_vec(rule_engine):
    """Convert rule engine scores to a (NUM_CLASSES,) probability vector."""
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    try:
        vec[1] = rule_engine.get_drowsy_score()
        vec[2] = rule_engine.get_distract_score()
    except Exception:
        pass
    total = vec.sum()
    if total < 1.0:
        vec[0] += (1.0 - total)
    s = vec.sum()
    if s > 0:
        vec /= s
    return vec


# ── UI helpers ─────────────────────────────────────────────────────────────
def draw_face_box(img, x1, y1, x2, y2,
                  color=CORNER_COLOR, thickness=2, arm=20):
    corners = [
        [(x1, y1+arm), (x1, y1), (x1+arm, y1)],
        [(x2-arm, y1), (x2, y1), (x2, y1+arm)],
        [(x1, y2-arm), (x1, y2), (x1+arm, y2)],
        [(x2-arm, y2), (x2, y2), (x2, y2-arm)],
    ]
    for pts in corners:
        for i in range(len(pts)-1):
            cv2.line(img, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)


def draw_emotion_panel(img, panel_x, panel_y, panel_w,
                       emotion, confidence, display_probs,
                       mode_label):
    h_img, w_img = img.shape[:2]
    ROW_H       = 22
    BAR_LABEL_W = 72
    BAR_H       = 8
    BAR_W       = 80
    PX          = 10
    PTOP        = 20
    PBOT        = 8

    panel_h = PTOP + len(EMOTIONS)*ROW_H + PBOT
    panel_x = max(0, min(panel_x, w_img - panel_w - 2))
    panel_y = max(0, min(panel_y, h_img - panel_h - 2))

    overlay = img.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x+panel_w, panel_y+panel_h), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

    accent = EMOTION_COLORS.get(emotion, (150, 150, 150))
    cv2.rectangle(img, (panel_x, panel_y),
                  (panel_x+panel_w, panel_y+3), accent, -1)

    cv2.putText(img, mode_label,
                (panel_x+PX, panel_y+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                (120, 120, 120), 1, cv2.LINE_AA)

    for i, em in enumerate(EMOTIONS):
        row_top   = panel_y + PTOP + i*ROW_H
        label_x   = panel_x + PX
        bar_x     = label_x + BAR_LABEL_W
        pct_x     = bar_x + BAR_W + 4
        bar_y     = row_top + (ROW_H-BAR_H)//2
        is_active = (em == emotion)

        cv2.putText(img, em.capitalize(),
                    (label_x, row_top+ROW_H-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (255,255,255) if is_active else (160,160,160),
                    1, cv2.LINE_AA)

        prob = float(display_probs[i]) \
               if display_probs is not None and display_probs.sum() > 0 \
               else (confidence if is_active else 0.0)

        fill = int(BAR_W * max(0.0, min(1.0, prob)))
        cv2.rectangle(img, (bar_x, bar_y),
                      (bar_x+BAR_W, bar_y+BAR_H), BAR_INACTIVE_COLOR, -1)
        if fill > 0:
            cv2.rectangle(img, (bar_x, bar_y),
                          (bar_x+fill, bar_y+BAR_H),
                          BAR_ACTIVE_COLOR if is_active else (40,130,40), -1)

        cv2.putText(img, f"{prob*100:.0f}%",
                    (pct_x, row_top+ROW_H-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                    (255,255,255) if is_active else (120,120,120),
                    1, cv2.LINE_AA)


def draw_info_chip(img, fps, ear):
    h, w = img.shape[:2]
    x1, y1 = w-118, 8
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x1+110, y1+36), (20,20,20), -1)
    cv2.addWeighted(overlay, 0.70, img, 0.30, 0, img)
    cv2.putText(img, f"FPS {fps:.0f}", (x1+6, y1+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170,170,170), 1, cv2.LINE_AA)
    ear_col = (80,210,80) if ear > 0.25 else (50,80,255)
    cv2.putText(img, f"EAR {ear:.3f}", (x1+6, y1+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, ear_col, 1, cv2.LINE_AA)


def draw_safety_bars(img, rule_engine):
    BAR_W, BAR_H = 130, 9
    x, y_start = 10, 50
    try:
        scores = [rule_engine.get_drowsy_score(),
                  rule_engine.get_distract_score()]
    except Exception:
        scores = [0.0, 0.0]
    for i, (lbl, score, col) in enumerate(zip(
            ["DROWSY", "DISTRACT"], scores,
            [(50,100,255), (50,200,200)])):
        y = y_start + i*22
        cv2.rectangle(img, (x,y), (x+BAR_W, y+BAR_H), (45,45,45), -1)
        fill = int(BAR_W * max(0.0, min(1.0, score)))
        if fill > 0:
            cv2.rectangle(img, (x,y), (x+fill, y+BAR_H), col, -1)
        cv2.putText(img, f"{lbl} {score*100:.0f}%", (x, y-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (170,170,170), 1, cv2.LINE_AA)


def draw_hud(img, emotion, confidence, feat_dict,
             rule_engine, display_probs, calibrating,
             fps, face_bbox=None, mode_label="FUSION"):
    h, w    = img.shape[:2]
    PANEL_W = 210

    if face_bbox is not None:
        bx1, by1, bx2, by2 = face_bbox
        draw_face_box(img, bx1, by1, bx2, by2,
                      color=EMOTION_COLORS.get(emotion, CORNER_COLOR),
                      thickness=2, arm=22)
        panel_x = bx1
        panel_y = by2 + 6
        est_h   = 28 + len(EMOTIONS)*22 + 10
        if panel_y + est_h > h:
            panel_y = max(0, by1 - est_h - 6)
    else:
        panel_x = 8
        panel_y = h - (28 + len(EMOTIONS)*22 + 10) - 8

    draw_emotion_panel(img, panel_x, panel_y, PANEL_W,
                       emotion, confidence, display_probs, mode_label)

    if calibrating:
        overlay = img.copy()
        cv2.rectangle(overlay, (0,0), (w,38), (20,20,20), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.putText(img,
                    "CALIBRATING — sit naturally, look at the camera",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255,215,0), 1, cv2.LINE_AA)

    if not calibrating:
        draw_safety_bars(img, rule_engine)

    draw_info_chip(img, fps, feat_dict.get("ear_avg", 0.0))


def draw_calibration_overlay(img):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0,0), (w,h), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    cv2.putText(img, "CALIBRATING",
                (w//2-130, h//2-20),
                cv2.FONT_HERSHEY_DUPLEX, 1.3, (255,215,0), 2, cv2.LINE_AA)
    cv2.putText(img, "Sit naturally, look at the camera",
                (w//2-185, h//2+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210,210,210), 1, cv2.LINE_AA)


def draw_feature_debug(img, feat_dict):
    h = img.shape[0]
    panel_h = min(h, len(feat_dict)*18 + 10)
    overlay = img.copy()
    cv2.rectangle(overlay, (0,0), (270,panel_h), (15,15,15), -1)
    cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)
    for i, (k, v) in enumerate(feat_dict.items()):
        cv2.putText(img, f"{k[:18]:18s}: {v:+.4f}",
                    (6, 16+i*18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (180,220,160), 1, cv2.LINE_AA)


COLLECT_KEYS = {ord(str(i)): i for i in range(7)}


def draw_collect_ui(img, active_label, counts, record_start_time, fps):
    h, w    = img.shape[:2]
    TOP_H   = 48
    BOT_H   = 28
    LEFT_W  = 210
    PAD     = 10

    overlay = img.copy()
    cv2.rectangle(overlay, (0,0), (w,TOP_H), (15,15,15), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    if active_label is not None:
        em    = EMOTIONS[active_label]
        color = EMOTION_COLORS.get(em, (200,200,200))
        seqs  = counts.get(active_label, 0)
        dot   = (0,0,220) if int(time.time()*2)%2==0 else (0,0,100)
        cv2.circle(img, (PAD+6, TOP_H//2), 6, dot, -1)
        cv2.putText(img, "REC", (PAD+18,20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,0,220), 1, cv2.LINE_AA)
        cv2.putText(img, em, (PAD+18,38),
                    cv2.FONT_HERSHEY_DUPLEX, 0.72, color, 2, cv2.LINE_AA)
        cv2.putText(img, f"{seqs} seqs", (PAD+130,38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160,160,160), 1, cv2.LINE_AA)
        elapsed    = time.time()-record_start_time if record_start_time else 0
        mins, secs = divmod(int(elapsed), 60)
        timer_str  = f"{mins:02d}:{secs:02d}"
        (tw,_),_   = cv2.getTextSize(timer_str, cv2.FONT_HERSHEY_DUPLEX, 0.80, 2)
        cv2.putText(img, timer_str, (w//2-tw//2, 34),
                    cv2.FONT_HERSHEY_DUPLEX, 0.80, (255,215,0), 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "PAUSED — press a key to start recording",
                    (PAD,22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (180,180,180), 1, cv2.LINE_AA)
        cv2.putText(img, "S = save    Q = quit",
                    (PAD,40), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (120,120,120), 1, cv2.LINE_AA)

    cv2.putText(img, f"FPS {fps:.0f}", (w-70,22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100,100,100), 1, cv2.LINE_AA)

    panel_top = TOP_H+6
    panel_h   = len(EMOTIONS)*30+16
    ov2 = img.copy()
    cv2.rectangle(ov2, (0,panel_top), (LEFT_W,panel_top+panel_h),
                  (15,15,15), -1)
    cv2.addWeighted(ov2, 0.78, img, 0.22, 0, img)

    max_count = max(max(counts.values(), default=1), 1)
    for idx, (key_ord, class_id) in enumerate(COLLECT_KEYS.items()):
        em        = EMOTIONS[class_id]
        col       = EMOTION_COLORS.get(em, (180,180,180))
        cnt       = counts.get(class_id, 0)
        row_y     = panel_top+8+idx*30
        is_active = (active_label == class_id)
        if is_active:
            cv2.rectangle(img, (2,row_y-2), (LEFT_W-4,row_y+22),
                          tuple(int(c*0.25) for c in col), -1)
        cv2.rectangle(img, (PAD,row_y), (PAD+18,row_y+16),
                      col if is_active else (60,60,60), -1)
        cv2.putText(img, str(class_id), (PAD+4,row_y+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255,255,255) if is_active else (140,140,140),
                    1, cv2.LINE_AA)
        cv2.putText(img, em, (PAD+24,row_y+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255,255,255) if is_active else (160,160,160),
                    1, cv2.LINE_AA)
        bx = PAD+110; by = row_y+4; bw = 70
        fill = int(bw * min(1.0, cnt/max(max_count,1)))
        cv2.rectangle(img, (bx,by), (bx+bw,by+8), (40,40,40), -1)
        if fill > 0:
            cv2.rectangle(img, (bx,by), (bx+fill,by+8),
                          col if is_active else tuple(int(c*0.55) for c in col),
                          -1)
        cv2.putText(img, str(cnt), (bx+bw+4,row_y+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (200,200,200) if is_active else (100,100,100),
                    1, cv2.LINE_AA)

    ov3 = img.copy()
    cv2.rectangle(ov3, (0,h-BOT_H), (w,h), (15,15,15), -1)
    cv2.addWeighted(ov3, 0.80, img, 0.20, 0, img)
    cv2.putText(img,
                "[ 0-6 ] select class    [ SPACE ] pause    [ S ] save    [ Q ] quit",
                (PAD, h-BOT_H+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120,120,120), 1, cv2.LINE_AA)


def get_face_bbox(face_landmarks, img_w, img_h, pad=20):
    xs = [lm.x*img_w for lm in face_landmarks.landmark]
    ys = [lm.y*img_h for lm in face_landmarks.landmark]
    return (max(0, int(min(xs))-pad), max(0, int(min(ys))-pad),
            min(img_w, int(max(xs))+pad), min(img_h, int(max(ys))+pad))


# ── Main loop ──────────────────────────────────────────────────────────────
def run(mode="detect", no_model=False, save_path="data/features.npz"):
    mp_fm   = mp.solutions.face_mesh
    mp_draw = mp.solutions.drawing_utils
    mp_sty  = mp.solutions.drawing_styles

    face_mesh = mp_fm.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    rule_engine = RuleEngine(fps=30)

    # ── Load models ────────────────────────────────────────────────────────
    lstm_predictor = None
    xgb_predictor  = None

    if not no_model:
        lstm_predictor = EmotionPredictor()
        xgb_predictor  = XGBPredictor()

    lstm_ready = lstm_predictor is not None and lstm_predictor.ready
    xgb_ready  = xgb_predictor  is not None and xgb_predictor.ready

    if   lstm_ready and xgb_ready: mode_label = "FUSION"
    elif xgb_ready:                mode_label = "GENERAL"
    elif lstm_ready:               mode_label = "PERSONAL"
    else:                          mode_label = "RULES"

    print(f"\n[Mode] {mode_label}  "
          f"(LSTM={'✓' if lstm_ready else '✗'}  "
          f"XGB={'✓' if xgb_ready else '✗'}  "
          f"Rules=✓)")

    collector = FeatureCollector() if mode == "collect" else None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    print(f" Emotion Detection  |  press Q to quit | R to recalibrate\n")

    active_label      = None
    collect_counts    = {}
    record_start_time = None
    current_emotion   = "LOADING"
    current_conf      = 0.0

    # Smoothers
    FEAT_ALPHA         = 0.60
    _feat_smooth       = None
    PROB_DISPLAY_ALPHA = 0.75
    _display_probs     = np.full(NUM_CLASSES, 1.0/NUM_CLASSES, dtype=np.float32)

    # Stabiliser
    LOCK_FRAMES     = 30
    HOLD_FRAMES     = 45
    _lock_candidate = None
    _lock_count     = 0
    _hold_count     = 0
    _smooth_conf    = 0.0

    fps_counter = 0
    fps_time    = time.time()
    fps_display = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h_fr, w_fr = frame.shape[:2]

        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps_display = fps_counter / (time.time() - fps_time)
            fps_counter = 0
            fps_time    = time.time()

        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            face_lm   = results.multi_face_landmarks[0]
            face_bbox = get_face_bbox(face_lm, w_fr, h_fr, pad=24)

            mp_draw.draw_landmarks(
                frame, face_lm, mp_fm.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_sty
                    .get_default_face_mesh_tesselation_style())

            try:
                feat_dict, feat_vec = extract_features(face_lm)
            except Exception as e:
                cv2.putText(frame, f"Feature error: {e}",
                            (10,60), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,0,255), 1)
                cv2.imshow("Emotion Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # Feature EMA
            if _feat_smooth is None:
                _feat_smooth = feat_vec.copy()
            else:
                _feat_smooth = (FEAT_ALPHA * _feat_smooth
                                + (1.0 - FEAT_ALPHA) * feat_vec)
            feat_smooth = _feat_smooth.copy()

            # Rule engine
            rule_emotion, rule_conf = rule_engine.update(feat_dict)
            rule_vec = rule_engine_to_prob_vec(rule_engine)

            # LSTM
            lstm_probs = np.full(NUM_CLASSES, 1.0/NUM_CLASSES, dtype=np.float32)
            if lstm_ready:
                _, _, lstm_probs = lstm_predictor.predict(feat_smooth)

            # XGBoost
            xgb_probs = np.full(NUM_CLASSES, 1.0/NUM_CLASSES, dtype=np.float32)
            if xgb_ready:
                _, _, xgb_probs = xgb_predictor.predict(feat_smooth)

            # Fuse
            fused = fuse_probabilities(lstm_probs, xgb_probs, rule_vec,
                                       lstm_ready, xgb_ready)
            
            # DROWSY gate: zero out fused DROWSY if rule engine isn't also seeing it
            if rule_engine.get_drowsy_score() < 0.15:
                fused[1] = fused[1] * 0.30   # dampen, don't zero
                s = fused.sum()
                if s > 0:
                    fused /= s

            # Rule engine hard override — ONLY when very confident
            # Prevents drowsy misfiring at moderate confidence
            

            # Display EMA
            _display_probs = (PROB_DISPLAY_ALPHA * _display_probs
                              + (1.0 - PROB_DISPLAY_ALPHA) * fused)

            # Candidate
            fused_idx      = int(fused.argmax())
            fused_conf     = float(fused[fused_idx])
            # NEW:
            CANDIDATE_THRESHOLDS = {
            "DROWSY":     0.40,   # hard to reach without rule engine agreement
            "FEAR":       0.50,
            "DISTRACTED": 0.40,
            "ANGRY":      0.40,
            "STRESS":     0.42,
            "NORMAL":     0.30,
            "CONFUSED":   0.38,
            }
            candidate_emotion = EMOTIONS[fused_idx]
            thresh = CANDIDATE_THRESHOLDS.get(candidate_emotion, 0.35)
            candidate = candidate_emotion if fused_conf > thresh else None
            candidate_conf = fused_conf

            # Stabiliser
            if candidate is not None and candidate != current_emotion:
                if candidate == _lock_candidate:
                    _lock_count += 1
                else:
                    _lock_candidate = candidate
                    _lock_count     = 1
                if _lock_count >= LOCK_FRAMES:
                    current_emotion = candidate
                    _lock_count     = 0
                    _lock_candidate = None
                    _hold_count     = HOLD_FRAMES
            elif candidate == current_emotion:
                _lock_candidate = None
                _lock_count     = 0
                _hold_count     = HOLD_FRAMES
            else:
                _hold_count -= 1
                if _hold_count <= 0:
                    current_emotion = "NORMAL"
                    _hold_count     = 0

            target_conf  = candidate_conf if candidate == current_emotion else 0.0
            _smooth_conf = _smooth_conf * 0.75 + target_conf * 0.25
            current_conf = round(_smooth_conf, 3)

            # Collect
            if mode == "collect" and active_label is not None:
                collector.add_frame(feat_smooth, active_label)
                collect_counts[active_label] = \
                    collect_counts.get(active_label, 0) + 1

            # Draw
            if mode == "calibrate":
                draw_feature_debug(frame, feat_dict)
            elif mode == "collect":
                draw_collect_ui(frame, active_label, collect_counts,
                                record_start_time, fps_display)
                draw_face_box(frame, *face_bbox,
                              color=EMOTION_COLORS.get(
                                  EMOTIONS[active_label], CORNER_COLOR)
                              if active_label is not None else CORNER_COLOR,
                              thickness=2, arm=22)
            else:
                if rule_engine.calibrating:
                    draw_calibration_overlay(frame)
                draw_hud(frame, current_emotion, current_conf,
                         feat_dict, rule_engine, _display_probs,
                         rule_engine.calibrating, fps_display,
                         face_bbox=face_bbox, mode_label=mode_label)

        else:
            _feat_smooth = None
            cv2.putText(frame, "No face detected",
                        (frame.shape[1]//2-100, frame.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80,80,255), 2,
                        cv2.LINE_AA)

        cv2.imshow("Emotion Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('r'):
            rule_engine.baseline_ready  = False
            rule_engine.baseline_frames = []
            print("Recalibrating...")
        elif mode == "collect":
            if key in COLLECT_KEYS:
                active_label      = COLLECT_KEYS[key]
                record_start_time = time.time()
                print(f"Recording: {EMOTIONS[active_label]}")
            elif key == ord(' '):
                active_label = None
                print("Paused.")
            elif key == ord('s'):
                collector.save(save_path)

    if mode == "collect":
        if input("\nSave collected data? (y/n): ").strip().lower() == 'y':
            collector.save(save_path)

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("Session ended.")


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",
                        choices=["detect", "collect", "calibrate"],
                        default="detect")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--data", default="data/features.npz")
    args = parser.parse_args()
    run(mode=args.mode, no_model=args.no_model, save_path=args.data)