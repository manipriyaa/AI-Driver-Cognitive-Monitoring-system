"""
rule_engine.py
--------------
Threshold-based detection tuned for a DASHBOARD-MOUNTED camera.
"""

from collections import deque
import numpy as np

# ═══════════════════════════════════════════════════════════════════════════
# DASHBOARD CAMERA GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════
DASHBOARD_PITCH_OFFSET = -0.04
DASHBOARD_YAW_OFFSET   =  0.01

# ═══════════════════════════════════════════════════════════════════════════
# ABSOLUTE THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════
EAR_CLOSED          = 0.18
EAR_DROWSY          = 0.20
EAR_NORMAL_LOW      = 0.26
EAR_NORMAL_HIGH     = 0.34
EAR_WIDE            = 0.36
EAR_VERY_WIDE       = 0.40

MAR_CLOSED          = 0.08
MAR_SLIGHT          = 0.15
MAR_OPEN            = 0.30
MAR_YAWN            = 0.55

PITCH_NORMAL_RANGE  = 0.06
PITCH_DROWSY        = 0.08
PITCH_DEEP_DROWSY   = 0.14
PITCH_PHONE         = 0.10

YAW_MIRROR_CHECK    = 0.10
YAW_DISTRACTED      = 0.14
YAW_VERY_DISTRACTED = 0.22

BFD_FURROWED        = 0.26
BFD_NEUTRAL         = 0.30
BFD_RAISED          = 0.35

BRH_LOWERED         = 0.09
BRH_NEUTRAL         = 0.13
BRH_RAISED          = 0.19

JAW_CLENCHED        = 0.78
LIP_PRESSED         = 0.018
LIP_NEUTRAL         = 0.030

FAI_NORMAL          = 0.025
FAI_STRESSED        = 0.045
FAI_HIGH            = 0.065

# ═══════════════════════════════════════════════════════════════════════════
# TIMING
# ═══════════════════════════════════════════════════════════════════════════
TIMING = {
    "DROWSY":     (45,  90,  1),
    "DISTRACTED": (54,  90,  1),
    "ANGRY":      (18,  45,  1),
    "FEAR":       (25,  55,  1),
    "STRESS":     (30,  75,  1),
}

BUFFER_SIZE = 90

# ═══════════════════════════════════════════════════════════════════════════
# CONFIDENCE CURVE
# ═══════════════════════════════════════════════════════════════════════════
def _count_to_conf(count, trigger, peak):
    if count < trigger:
        return 0.0
    if count >= peak:
        return 1.0
    t = (count - trigger) / max(1, peak - trigger)
    return float(np.sqrt(t))

def _signals_to_conf(n_signals, n_total, base_conf):
    ratio = n_signals / max(1, n_total)
    return base_conf * (0.55 + 0.45 * ratio)

# ═══════════════════════════════════════════════════════════════════════════
# RULE ENGINE
# ═══════════════════════════════════════════════════════════════════════════
class RuleEngine:
    def __init__(self, fps=30):
        self.fps    = fps
        self.buffer = deque(maxlen=BUFFER_SIZE)

        self.baseline         = None
        self.baseline_frames  = []
        self.baseline_ready   = False
        self.baseline_target  = fps * 5

        self._counts    = {em: 0   for em in TIMING}
        self._last_conf = {em: 0.0 for em in TIMING}

    # ── Baseline ──────────────────────────────────────────────────────────
    def _update_baseline(self, f):
        if self.baseline_ready:
            return
        self.baseline_frames.append(f)
        if len(self.baseline_frames) >= self.baseline_target:
            self.baseline = {
                k: float(np.median([fr[k] for fr in self.baseline_frames]))
                for k in f
            }
            self.baseline_ready = True
            print("[RuleEngine] Baseline calibrated ✓")
            print(f"  Dashboard pitch offset : {DASHBOARD_PITCH_OFFSET:+.3f}")
            print(f"  Personal EAR baseline  : {self.baseline['ear_avg']:.3f}")
            print(f"  Personal BFD baseline  : {self.baseline['bfd']:.3f}")

    def _rel(self, feat, key, factor):
        return (self.baseline is not None and
                feat[key] < self.baseline[key] * factor)

    def _rel_above(self, feat, key, factor):
        return (self.baseline is not None and
                feat[key] > self.baseline[key] * factor)

    def _corrected_pitch(self, f):
        return f["head_pitch"] - DASHBOARD_PITCH_OFFSET

    def _corrected_yaw(self, f):
        return f["head_yaw"] - DASHBOARD_YAW_OFFSET

    # ── Signal checkers ───────────────────────────────────────────────────
    def _signals_drowsy(self, f):
        pitch = self._corrected_pitch(f)
        sigs  = 0
        if f["ear_avg"] < EAR_DROWSY:                              sigs += 1
        if self._rel(f, "ear_avg", 0.80):                          sigs += 1
        if pitch > PITCH_DROWSY:                                   sigs += 1
        if pitch > PITCH_DEEP_DROWSY:                              sigs += 1
        if f["ear_avg"] < EAR_CLOSED:                              sigs += 2
        if f["mar"] > MAR_YAWN and f["ear_avg"] < EAR_NORMAL_HIGH: sigs += 1
        # REQUIRE at least 3 signals — was 2, too loose
        return sigs >= 3, sigs, 7

    def _signals_distracted(self, f):
        yaw   = abs(self._corrected_yaw(f))
        pitch = self._corrected_pitch(f)
        sigs  = 0
        if yaw > YAW_DISTRACTED:                                   sigs += 1
        if yaw > YAW_VERY_DISTRACTED:                              sigs += 2
        if pitch > PITCH_PHONE and f["ear_avg"] > EAR_DROWSY:     sigs += 1
        if self.baseline:
            personal_yaw = abs(f["head_yaw"] - self.baseline["head_yaw"])
            if personal_yaw > YAW_DISTRACTED:                      sigs += 1
        return sigs >= 1, sigs, 5

    def _signals_angry(self, f):
        sigs = 0
        if f["bfd"] < BFD_FURROWED:                                sigs += 1
        if self._rel(f, "bfd", 0.88):                              sigs += 1
        if f["brh_left"] < BRH_LOWERED and f["brh_right"] < BRH_LOWERED: sigs += 1
        if f["jaw"] < JAW_CLENCHED:                                sigs += 1
        if self._rel(f, "jaw", 0.93):                              sigs += 1
        if f["lip_press"] < LIP_PRESSED:                           sigs += 1
        if f["brow_slope_left"] > 0.04 and f["brow_slope_right"] < -0.04: sigs += 1
        return sigs >= 3, sigs, 7

    def _signals_fear(self, f):
        sigs = 0
        if f["ear_avg"] > EAR_VERY_WIDE + 0.07:                   sigs += 1
        if self._rel_above(f, "ear_avg", 1.25):                    sigs += 1
        if f["brh_left"] > BRH_RAISED and f["brh_right"] > BRH_RAISED: sigs += 1
        if self._rel_above(f, "brh_left", 1.45):                   sigs += 1
        if f["mar"] > MAR_OPEN + 0.07:                             sigs += 1
        if f["bfd"] > BFD_RAISED + 0.04:                           sigs += 1
        pitch = self._corrected_pitch(f)
        if pitch > PITCH_DROWSY:                                   sigs -= 2
        return sigs >= 4, sigs, 7

    def _signals_stress(self, f):
        sigs = 0
        if BFD_FURROWED < f["bfd"] < BFD_NEUTRAL:                 sigs += 1
        if self._rel(f, "bfd", 0.93):                              sigs += 1
        if LIP_PRESSED < f["lip_press"] < LIP_NEUTRAL:             sigs += 1
        if f["fai"] > FAI_STRESSED:                                sigs += 1
        if f["fai"] > FAI_HIGH:                                    sigs += 1
        if f["eye_open_diff"] > 0.03:                              sigs += 1
        if self._rel(f, "jaw", 0.96):                              sigs += 1
        return sigs >= 3, sigs, 7

    # ── Main update ───────────────────────────────────────────────────────
    def update(self, feat_dict):
        self.buffer.append(feat_dict)
        self._update_baseline(feat_dict)

        f       = feat_dict
        results = {}

        for emotion, (trigger, peak, decay) in TIMING.items():
            if   emotion == "DROWSY":     fired, n, total = self._signals_drowsy(f)
            elif emotion == "DISTRACTED": fired, n, total = self._signals_distracted(f)
            elif emotion == "ANGRY":      fired, n, total = self._signals_angry(f)
            elif emotion == "FEAR":       fired, n, total = self._signals_fear(f)
            elif emotion == "STRESS":     fired, n, total = self._signals_stress(f)
            else: continue

            if fired:
                self._counts[emotion] += 1
            else:
                self._counts[emotion] = max(0, self._counts[emotion] - decay)

            base_conf = _count_to_conf(self._counts[emotion], trigger, peak)
            conf      = _signals_to_conf(n, total, base_conf)
            self._last_conf[emotion] = conf
            results[emotion] = conf

        THRESHOLDS = {
            "FEAR":       0.56,
            "DROWSY":     0.30,
            "DISTRACTED": 0.30,
            "ANGRY":      0.35,
            "STRESS":     0.40,
        }

        priority  = ["FEAR", "DROWSY", "DISTRACTED", "ANGRY", "STRESS"]
        best_em   = None
        best_conf = 0.0

        for em in priority:
            c = results.get(em, 0.0)
            if c >= THRESHOLDS[em] and c > best_conf:
                best_em   = em
                best_conf = c

        if best_em is not None:
            return best_em, round(best_conf, 3)
        print(f"EAR={f['ear_avg']:.3f}  pitch={self._corrected_pitch(f):.3f}")
        return None, 0.0

    # ── Public helpers ────────────────────────────────────────────────────
    @property
    def calibrating(self):
        return not self.baseline_ready

    def get_drowsy_score(self):
        trigger, peak, _ = TIMING["DROWSY"]
        return _count_to_conf(self._counts["DROWSY"], trigger, peak)

    def get_distract_score(self):
        trigger, peak, _ = TIMING["DISTRACTED"]
        return _count_to_conf(self._counts["DISTRACTED"], trigger, peak)

    def get_all_scores(self):
        return dict(self._last_conf)

    def get_recent_features(self, n=30):
        buf = list(self.buffer)
        return buf[-n:] if len(buf) >= n else buf

    def reset_counters(self):
        for em in self._counts:    self._counts[em]    = 0
        for em in self._last_conf: self._last_conf[em] = 0.0