"""
Live ASL fingerspelling coach shared by the webcam app and the new measurements.

The coaching rule is the one the midterm pointed at for the demo: Gaussian
smoothing over recent frames, a z threshold near 2.5, and an optional short
persistence rule. A separate gate stays silent when MediaPipe loses the hand
or the hand is too small, clipped, or low-confidence.

Landmarks and curl features match asl_coach_experiment.py, so a reference
built from data_midterm can be compared with a webcam frame.
"""
import glob
import json
import os
import threading

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import warnings

warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

from asl_coach_experiment import (
    CHAIN,
    FINGERS,
    HINTS,
    build_reference,
    hand_features,
    smooth_last,
    suggest,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(ROOT, "cache", "landmarks_midterm.npz")
REF_PATH = os.path.join(ROOT, "references.json")
CONFIG_PATH = os.path.join(ROOT, "coach_config.json")
EXAMPLE_DIR = os.path.join(ROOT, "cache", "examples")

# Long side used when caching photos. Curl angles do not depend on scale.
CACHE_MAX_SIDE = 1280

DEFAULT_POLICY = {
    "z_thresh": 2.5,
    "persist_k": 2,
    "sigma": 2.0,
    "buffer": 15,
    "min_frames": 5,
    "conf_min": 0.6,
    "min_hand_frac": 0.07,
    "border_margin": 0.02,
    "method": "smooth_z25_p2",
    "reason": "Default until asl_coach_iterations.py writes coach_config.json.",
    "finger_ok": None,
    "false_alarm": None,
}

GATE_MESSAGE = {
    "no_hand": "Show your hand to the camera.",
    "low_conf": "Hold your hand steady — I'm not sure I see it clearly.",
    "small": "Move your hand closer to the camera.",
    "clipped": "Move your hand fully into the frame.",
}

KIND_COLOR = {
    "ok": (24, 110, 72),
    "hint": (176, 98, 20),
    "wait": (48, 70, 96),
    "gate": (48, 58, 72),
}


def resize_max(img, max_side):
    h, w = img.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return img
    scale = max_side / side
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def prepare_frame(frame, max_side=960):
    """Gradio / OpenCV image -> contiguous RGB uint8, long side capped."""
    if frame is None:
        return None
    img = np.asarray(frame)
    if img.size == 0:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(img)
    img = resize_max(img, max_side)
    return np.ascontiguousarray(img)


def _hands_module():
    import mediapipe as mp
    return mp.solutions.hands


def landmarks_from_result(result, width, height):
    """Same pixel scaling as asl_coach_experiment.load_landmarks."""
    if result is None or not result.multi_hand_landmarks:
        return None, 0.0
    lm = result.multi_hand_landmarks[0].landmark
    pts = np.array([[p.x * width, p.y * height, p.z * width] for p in lm], dtype=np.float64)
    score = 0.0
    if result.multi_handedness:
        score = float(result.multi_handedness[0].classification[0].score)
    return pts, score


def gate_reason(xy, score, width, height, policy):
    """None if the frame may be coached. Otherwise a short reason code.

    `score` is MediaPipe's handedness confidence. The solutions API does not
    expose the palm-detector score; a missing detection (confidence under the
    0.5 detector threshold, or a lost track) arrives here as xy is None.
    """
    if xy is None:
        return "no_hand"
    if float(score) < float(policy["conf_min"]):
        return "low_conf"
    hand = float(np.linalg.norm(xy[9] - xy[0]))
    if hand / max(float(width), float(height), 1.0) < float(policy["min_hand_frac"]):
        return "small"
    margin = float(policy["border_margin"])
    xs, ys = xy[:, 0], xy[:, 1]
    near = (
        (xs < margin * width)
        | (xs > (1.0 - margin) * width)
        | (ys < margin * height)
        | (ys > (1.0 - margin) * height)
    )
    if int(np.count_nonzero(near)) >= 3:
        return "clipped"
    return None


def judge(feats, ref, z_thresh, persist_k, sigma=2.0, min_frames=5):
    """Decide from a buffer of accepted curl features, shape (T, 5).

    Returns ("hint", (finger, direction)), ("ok", None), or ("wait", None).
    Persistence looks at the smoothed decision on each of the last k prefixes,
    so it only uses frames up to that moment. A lost frame must not be appended
    by the caller; this function never invents one.
    """
    feats = np.asarray(feats, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] == 0 or feats.shape[1] != 5:
        return "wait", None
    if feats.shape[0] < int(min_frames):
        return "wait", None
    k = max(1, int(persist_k))

    def decision(window):
        sm = window[-1] if len(window) == 1 else smooth_last(window, sigma=sigma)
        flagged = suggest(sm, ref, z_thresh=z_thresh)[1]
        if not flagged:
            return None
        return (flagged[0][0], flagged[0][1])

    if k == 1:
        choice = decision(feats)
        return ("hint", choice) if choice is not None else ("ok", None)
    if feats.shape[0] < k:
        return "wait", None
    decisions = [decision(feats[:end]) for end in range(feats.shape[0] - k + 1, feats.shape[0] + 1)]
    if any(d != decisions[0] for d in decisions):
        return "wait", None
    if decisions[0] is None:
        return "ok", None
    return "hint", decisions[0]


def build_cache(data_dir, cache_path=CACHE_PATH, max_side=CACHE_MAX_SIDE):
    """Run MediaPipe once and store landmarks, handedness scores, and image size."""
    hands = _hands_module().Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
    )
    os.makedirs(EXAMPLE_DIR, exist_ok=True)
    data, scores, hw = {}, {}, {}
    missed = 0
    seen = 0
    try:
        for letter in sorted(os.listdir(data_dir)):
            letter_dir = os.path.join(data_dir, letter)
            if not os.path.isdir(letter_dir) or len(letter) != 1:
                continue
            files = sorted(
                glob.glob(os.path.join(letter_dir, "*.jpg"))
                + glob.glob(os.path.join(letter_dir, "*.jpeg"))
                + glob.glob(os.path.join(letter_dir, "*.png"))
            )
            pts_all, sc_all, hw_all = [], [], []
            for fp in files:
                seen += 1
                bgr = cv2.imread(fp)
                if bgr is None:
                    missed += 1
                    continue
                bgr = resize_max(bgr, max_side)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                pts, score = landmarks_from_result(result, rgb.shape[1], rgb.shape[0])
                if pts is None:
                    missed += 1
                    continue
                pts_all.append(pts)
                sc_all.append(score)
                hw_all.append([rgb.shape[0], rgb.shape[1]])
                example = os.path.join(EXAMPLE_DIR, f"{letter}.jpg")
                if not os.path.exists(example):
                    thumb = resize_max(bgr, 640)
                    cv2.imwrite(example, thumb)
                if seen % 25 == 0:
                    print(f"  cached {seen} images, {missed} misses", flush=True)
            if pts_all:
                data[letter] = np.stack(pts_all)
                scores[letter] = np.array(sc_all, dtype=np.float64)
                hw[letter] = np.array(hw_all, dtype=np.int32)
                print(f"  {letter}: {len(pts_all)} hands", flush=True)
    finally:
        hands.close()
    save_cache(cache_path, data, scores, hw)
    print(f"Hand detected in all but {missed} images. Saved {cache_path}", flush=True)
    return data, scores, hw


def save_cache(path, data, scores, hw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"letters": np.array(sorted(data))}
    for letter in data:
        payload[f"lm_{letter}"] = data[letter]
        payload[f"sc_{letter}"] = scores[letter]
        payload[f"hw_{letter}"] = hw[letter]
    np.savez_compressed(path, **payload)


def load_cache(path=CACHE_PATH):
    z = np.load(path)
    letters = [str(x) for x in z["letters"].tolist()]
    data = {L: z[f"lm_{L}"] for L in letters}
    scores = {L: z[f"sc_{L}"] for L in letters}
    hw = {L: z[f"hw_{L}"] for L in letters}
    return data, scores, hw


def save_references(data, path=REF_PATH):
    """One reference per letter, fit on every cached photo of that letter."""
    payload = {}
    for letter in sorted(data):
        feats = np.stack([hand_features(lm) for lm in data[letter]])
        mean, std = build_reference(feats)
        payload[letter] = {"mean": mean.tolist(), "std": std.tolist(), "n": int(len(feats))}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_references(path=REF_PATH):
    with open(path) as f:
        raw = json.load(f)
    refs = {}
    counts = {}
    for letter, row in raw.items():
        refs[letter] = (np.array(row["mean"], dtype=np.float64), np.array(row["std"], dtype=np.float64))
        counts[letter] = int(row["n"])
    return refs, counts


def load_config(path=CONFIG_PATH):
    policy = dict(DEFAULT_POLICY)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        policy.update(saved)
    return policy


def save_config(policy, path=CONFIG_PATH):
    with open(path, "w") as f:
        json.dump(policy, f, indent=2)


def ensure_references(data_dir=None, cache_path=CACHE_PATH, ref_path=REF_PATH):
    data_dir = data_dir or os.path.join(ROOT, "data_midterm")
    if os.path.exists(cache_path) and os.path.exists(ref_path):
        return load_references(ref_path)
    if not os.path.exists(cache_path):
        print("Building the landmark cache from data_midterm. This runs MediaPipe once.", flush=True)
        data, _, _ = build_cache(data_dir, cache_path)
    else:
        data, _, _ = load_cache(cache_path)
    if not os.path.exists(ref_path):
        save_references(data, ref_path)
    return load_references(ref_path)


def _wrap_text(text, max_width, font, scale, thickness):
    words = text.split()
    lines, cur = [], ""
    for word in words:
        trial = word if not cur else f"{cur} {word}"
        width = cv2.getTextSize(trial, font, scale, thickness)[0][0]
        if width <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def annotate(frame, landmarks, finger, letter, text, kind):
    """Draw the hand and a banner. landmarks are pixels on this RGB frame, or None."""
    img = np.array(frame, copy=True)
    h, w = img.shape[:2]
    if landmarks is not None:
        from mediapipe.python.solutions.hands_connections import HAND_CONNECTIONS

        flagged = set(CHAIN[finger]) if finger in CHAIN else set()
        pts = landmarks[:, :2]
        for a, b in HAND_CONNECTIONS:
            pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
            pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
            hot = a in flagged and b in flagged
            color = (255, 176, 64) if hot else (120, 220, 160)
            cv2.line(img, pa, pb, color, 3 if hot else 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            hot = i in flagged
            cv2.circle(img, (int(round(x)), int(round(y))), 4 if hot else 3, (255, 255, 255), -1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(0.9, w / 900.0))
    thickness = 2 if w >= 700 else 1
    lines = _wrap_text(text, int(w * 0.92), font, scale, thickness)
    line_h = max(22, int(34 * scale))
    bar_h = line_h * len(lines) + 18
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), KIND_COLOR.get(kind, KIND_COLOR["gate"]), -1)
    img = cv2.addWeighted(overlay, 0.88, img, 0.12, 0)
    y = h - bar_h + line_h - 4
    for line in lines:
        cv2.putText(img, line, (14, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_h

    tag = f"Target {letter}" if letter else "ASL coach"
    (tw, th), _ = cv2.getTextSize(tag, font, 0.7, 2)
    cv2.rectangle(img, (8, 8), (22 + tw, 18 + th), (16, 24, 20), -1)
    cv2.putText(img, tag, (14, 16 + th), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


class CoachSession:
    """One local user. The webcam buffer is not shared with the still-photo check."""

    def __init__(self, references, policy):
        self.references = references
        self.policy = policy
        self.buf = []
        self.letter = None
        self.lost_run = 0
        self._video = None
        self._static = None
        self._lock = threading.Lock()

    def policy_line(self):
        k = int(self.policy["persist_k"])
        z = float(self.policy["z_thresh"])
        if k <= 1:
            return f"smoothing, z ≥ {z:g}"
        return f"smoothing, z ≥ {z:g}, {k} agreeing frames"

    def _detector(self, static):
        if static:
            if self._static is None:
                self._static = _hands_module().Hands(
                    static_image_mode=True,
                    max_num_hands=1,
                    model_complexity=1,
                    min_detection_confidence=0.5,
                )
            return self._static
        if self._video is None:
            self._video = _hands_module().Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        return self._video

    def _detect(self, rgb, static):
        result = self._detector(static).process(rgb)
        return landmarks_from_result(result, rgb.shape[1], rgb.shape[0])

    def stream(self, frame, letter):
        try:
            with self._lock:
                return self._run(frame, letter, still=False)
        except Exception as exc:
            print("stream error:", exc, flush=True)
            return _fallback(frame), "The coach missed that frame. Keep your hand in view.", "Frame error"

    def still(self, frame, letter):
        try:
            with self._lock:
                return self._run(frame, letter, still=True)
        except Exception as exc:
            print("still error:", exc, flush=True)
            return _fallback(frame), "Could not read that photo.", "Photo error"

    def _run(self, frame, letter, still):
        letter = (letter or "").strip().upper()[:1]
        if frame is None:
            return None, "Press the record button on the camera to start.", "Waiting for the camera"
        img = prepare_frame(frame)
        if img is None:
            return None, "Press the record button on the camera to start.", "Waiting for the camera"
        if letter not in self.references:
            drawn = annotate(img, None, None, letter or "?", "Pick one of the practiced letters.", "gate")
            return drawn, "Pick one of the practiced letters.", "No reference for that letter"

        if not still and letter != self.letter:
            self.buf.clear()
            self.lost_run = 0
            self.letter = letter

        pts, score = self._detect(img, static=still)
        xy = None if pts is None else pts[:, :2]
        reason = gate_reason(xy, score, img.shape[1], img.shape[0], self.policy)
        if reason is not None:
            if not still:
                self.lost_run += 1
                if self.lost_run >= 4:
                    self.buf.clear()
            msg = GATE_MESSAGE[reason]
            drawn = annotate(img, None, None, letter, msg, "gate")
            return drawn, msg, f"Target {letter} · not coaching ({reason.replace('_', ' ')})"

        feat = hand_features(pts)
        if still:
            n = max(int(self.policy["buffer"]), int(self.policy["min_frames"]), int(self.policy["persist_k"]))
            buf = np.repeat(feat.reshape(1, -1), n, axis=0)
            min_frames = 1
        else:
            self.lost_run = 0
            self.buf.append(feat)
            keep = int(self.policy["buffer"])
            if len(self.buf) > keep:
                self.buf = self.buf[-keep:]
            buf = np.stack(self.buf, axis=0)
            min_frames = int(self.policy["min_frames"])

        state, hint = judge(
            buf,
            self.references[letter],
            z_thresh=float(self.policy["z_thresh"]),
            persist_k=int(self.policy["persist_k"]),
            sigma=float(self.policy["sigma"]),
            min_frames=min_frames,
        )
        if state == "hint":
            text = HINTS[hint]
            finger = hint[0]
            kind = "hint"
        elif state == "ok":
            text = "Looks good."
            finger = None
            kind = "ok"
        else:
            text = "Hold the sign steady…"
            finger = None
            kind = "wait"
        drawn = annotate(img, pts, finger, letter, text, kind)
        status = f"Target {letter} · confidence {score:.2f} · {self.policy_line()}"
        return drawn, text, status


def _fallback(frame):
    if isinstance(frame, np.ndarray) and frame.ndim >= 2:
        return prepare_frame(frame)
    return None


def _blank_hand(width, height, size=220):
    """A centered hand-sized point set, only for the gate self-check."""
    xy = np.zeros((21, 2), dtype=np.float64)
    cx, cy = width / 2.0, height / 2.0
    xy[0] = [cx, cy + size * 0.45]
    xy[9] = [cx, cy + size * 0.45 - size]
    xy += 0
    # Keep every point near the middle so the border check does not fire.
    xy[:] = [cx, cy]
    xy[0] = [cx, cy]
    xy[9] = [cx, cy - size]
    return xy


def self_check():
    mean = np.zeros(5)
    std = np.full(5, 8.0)
    ref = (mean, std)
    index = np.zeros(5)
    index[1] = 40.0
    buf = np.repeat(index.reshape(1, 5), 15, axis=0)
    state, hint = judge(buf, ref, 2.5, 2, min_frames=5)
    assert state == "hint" and hint == ("index", "high"), (state, hint)
    state, hint = judge(np.zeros((15, 5)), ref, 2.5, 2, min_frames=5)
    assert state == "ok" and hint is None, (state, hint)
    state, _ = judge(buf[:3], ref, 2.5, 2, min_frames=5)
    assert state == "wait"

    policy = dict(DEFAULT_POLICY)
    assert gate_reason(None, 0.0, 640, 480, policy) == "no_hand"
    big = _blank_hand(640, 480, size=220)
    assert gate_reason(big, 0.2, 640, 480, policy) == "low_conf"
    tiny = _blank_hand(640, 480, size=20)
    assert gate_reason(tiny, 0.99, 640, 480, policy) == "small"
    clipped = big.copy()
    clipped[:4, 0] = 1
    assert gate_reason(clipped, 0.99, 640, 480, policy) == "clipped"
    assert gate_reason(big, 0.99, 640, 480, policy) is None
    print("live self-check ok", flush=True)


if __name__ == "__main__":
    self_check()
