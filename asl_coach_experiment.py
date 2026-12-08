"""
ASL fingerspelling coach: baseline + iteration 1 (temporal smoothing) experiment.

Usage
-----
1. Put photos of your own hand in  data/<LETTER>/*.jpg  (e.g. data/A/1.jpg ... 10+ per letter).
   Suggested letters with clearly different handshapes: A, B, L, Y, W.
2. python asl_coach_experiment.py --data data
3. Copy the printed table into the report. Results are also saved to results.json.

For a quick code check without photos:  python asl_coach_experiment.py --synthetic

What it measures
----------------
Each held-out hand sample gets ONE finger deliberately bent by a known angle
(landmark perturbation). The coach should flag exactly that finger, in the right
direction. Landmark jitter is simulated over T frames to mimic webcam noise.
  Baseline    : features from the last frame only.
  Iteration 1 : features smoothed over T frames with a Gaussian kernel (own convolution).
"""
import argparse, glob, json, os
import numpy as np

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
# (joint a, joint b, joint c, joint d) per finger: base, first, second joint, tip
CHAIN = {
    "thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20),
}
MIN_STD = 8.0  # degrees; floor so tiny reference spread does not blow up z-scores

HINTS = {
    ("thumb", "high"): "Extend your thumb out to the side.",
    ("thumb", "low"): "Tuck your thumb in across your palm.",
    ("index", "high"): "Straighten your index finger.",
    ("index", "low"): "Curl your index finger down.",
    ("middle", "high"): "Straighten your middle finger.",
    ("middle", "low"): "Curl your middle finger down toward your palm.",
    ("ring", "high"): "Straighten your ring finger.",
    ("ring", "low"): "Curl your ring finger down toward your palm.",
    ("pinky", "high"): "Straighten your pinky.",
    ("pinky", "low"): "Curl your pinky down toward your palm.",
}


#  features
def _angle(p, q, r):
    """Angle in degrees at q between segments q->p and q->r."""
    u, v = p - q, r - q
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def curl_features(lm):
    """lm: (21,3) landmarks -> (5,) curl per finger in degrees (0 = straight, larger = more curled).
    Joint angles are invariant to translation, scale and rotation of the hand."""
    out = []
    for f in FINGERS:
        a, b, c, d = CHAIN[f]
        out.append(((180 - _angle(lm[a], lm[b], lm[c])) + (180 - _angle(lm[b], lm[c], lm[d]))) / 2)
    return np.array(out)


#  reference + hints
def build_reference(samples):
    """samples: (N,5) curl features of one letter -> (mean, std)."""
    return samples.mean(0), np.maximum(samples.std(0), MIN_STD)


def suggest(feat, ref, z_thresh=2.0, top_k=1):
    mean, std = ref
    z = (feat - mean) / std
    order = np.argsort(-np.abs(z))
    flagged = [(FINGERS[i], "high" if z[i] > 0 else "low", float(z[i]))
               for i in order[:top_k] if abs(z[i]) > z_thresh]
    return z, flagged


def persist_flag(frame_feats, ref, z_thresh=2.0, persist_k=5):
    """Only keep a hint if the same finger+direction is flagged on the last persist_k frames."""
    k = min(persist_k, len(frame_feats))
    flags = []
    for feat in frame_feats[-k:]:
        _, flagged = suggest(feat, ref, z_thresh=z_thresh)
        flags.append(flagged[0][:2] if flagged else None)
    if flags and all(f is not None and f == flags[0] for f in flags):
        return [(*flags[0], 0.0)]
    return []


def thumb_spread_feature(lm):
    """Thumb tip distance to index knuckle, as % of hand size (larger = thumb farther out)."""
    hand = np.linalg.norm(lm[9] - lm[0]) + 1e-9
    return 100.0 * np.linalg.norm(lm[4] - lm[5]) / hand


def hand_features(lm, thumb_mode="curl"):
    """(21,3) -> (5,) features. thumb_mode: 'curl' (default) or 'spread' (thumb-specific)."""
    feat = curl_features(lm)
    if thumb_mode == "spread":
        feat = feat.copy()
        feat[0] = thumb_spread_feature(lm)
    return feat


#  perturbation + noise
def _rodrigues(v, axis, ang):
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    return (v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * np.dot(axis, v) * (1 - np.cos(ang)))


def bend_finger(lm, finger, deg, thumb_mode="curl"):
    """Bend the finger at its first joint by `deg` (positive = more curl) by rotating
    the two joints beyond it about the flexion axis. Returns a new landmark array.
    For thumb_mode='spread', move the thumb tip farther from the index knuckle instead."""
    lm = lm.copy()
    if finger == "thumb" and thumb_mode == "spread":
        hand = np.linalg.norm(lm[9] - lm[0]) + 1e-9
        away = lm[4] - lm[5]
        if np.linalg.norm(away) < 1e-9:
            away = lm[4] - lm[1]
        away = away / (np.linalg.norm(away) + 1e-9)
        delta = (deg / 45.0) * 0.15 * hand * away
        out = lm.copy()
        out[3] = lm[3] + 0.5 * delta
        out[4] = lm[4] + delta
        return out
    a, b, c, d = CHAIN[finger]
    palm_n = np.cross(lm[9] - lm[0], lm[17] - lm[5])
    direction = lm[c] - lm[b]
    axis = np.cross(direction, palm_n)
    if np.linalg.norm(axis) < 1e-9:
        return lm
    # sign so positive deg increases curl; verify numerically
    for sgn in (1, -1):
        t = lm.copy()
        for j in (c, d):
            t[j] = lm[b] + _rodrigues(lm[j] - lm[b], axis, sgn * np.radians(deg))
        if curl_features(t)[FINGERS.index(finger)] > curl_features(lm)[FINGERS.index(finger)]:
            return t if deg > 0 else lm
    return lm


def gaussian_kernel_1d(size, sigma):
    x = np.arange(size) - size // 2
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def smooth_last(seq, sigma=2.0):
    """seq: (T,5) features over time. Gaussian-smooth each column with our own
    convolution (edge-replicated) and return the value at the last frame."""
    T = seq.shape[0]
    size = min(2 * int(3 * sigma) + 1, 2 * (T // 2) - 1) if T > 3 else 3
    k = gaussian_kernel_1d(size, sigma)
    pad = size // 2
    padded = np.concatenate([np.repeat(seq[:1], pad, 0), seq, np.repeat(seq[-1:], pad, 0)], 0)
    sm = np.stack([np.convolve(padded[:, i], k[::-1], mode="valid") for i in range(seq.shape[1])], 1)
    return sm[-1]


#  data
def load_landmarks(data_dir):
    import cv2
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    data, missed = {}, 0
    for letter in sorted(os.listdir(data_dir)):
        letter_dir = os.path.join(data_dir, letter)
        if not os.path.isdir(letter_dir) or len(letter) != 1:
            continue
        files = sorted(glob.glob(os.path.join(letter_dir, "*.jpg")) +
                       glob.glob(os.path.join(letter_dir, "*.jpeg")) +
                       glob.glob(os.path.join(letter_dir, "*.png")))
        for fp in files:
            img = cv2.imread(fp)
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.multi_hand_landmarks:
                missed += 1
                continue
            h, w = img.shape[:2]
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.multi_hand_landmarks[0].landmark])
            data.setdefault(letter, []).append(pts)
    print(f"Hand detected in all but {missed} images.")
    return {k: np.array(v) for k, v in data.items()}


def synthetic_landmarks(n_per_letter=12, seed=0):
    """Crude fake hands, only to check the code runs."""
    rng = np.random.default_rng(seed)
    base_curl = {"A": [10, 100, 100, 100, 100], "B": [60, 5, 5, 5, 5],
                 "L": [5, 5, 100, 100, 100], "Y": [5, 100, 100, 100, 5]}
    data = {}
    for letter, curls in base_curl.items():
        arr = []
        for _ in range(n_per_letter):
            lm = np.zeros((21, 3))
            lm[0] = [0, 0, 0]
            for fi, f in enumerate(FINGERS):
                a, b, c, d = CHAIN[f]
                x0 = (fi - 2) * 25.0
                lm[a] = [x0, -60 + (10 if f == "thumb" else 0), 0]
                th = np.radians(curls[fi] + rng.normal(0, 4))
                seg = 30.0
                p, ang = lm[a].copy(), 0.0
                for j in (b, c, d):
                    p = p + seg * np.array([0, -np.cos(ang), np.sin(ang)])
                    lm[j] = p
                    ang += th / 2
            lm += rng.normal(0, 0.5, lm.shape)
            arr.append(lm)
        data[letter] = np.array(arr)
    return data


#  evaluation
def evaluate(data, bend_deg=45, jitter=0.03, T=15, trials=5, seed=0,
             z_thresh=2.0, persist_k=5, thumb_mode="curl"):
    """Compare methods on the same perturbed trials.
    Methods: baseline (last frame), smoothed (Gaussian), persist (same hint for persist_k frames).
    thumb_mode: 'curl' uses joint angles for all fingers; 'spread' replaces thumb with tip distance.
    """
    rng = np.random.default_rng(seed)
    letters = list(data)
    methods = ("baseline", "smoothed", "persist")
    stats = {m: {"finger_ok": 0, "dir_ok": 0, "n": 0, "false_alarm": 0, "n_clean": 0,
                 "per_finger": {f: [0, 0] for f in FINGERS}}
             for m in methods}
    feat_fn = lambda lm: hand_features(lm, thumb_mode=thumb_mode)

    for letter in letters:
        X = data[letter]
        for i in range(len(X)):
            train = np.stack([feat_fn(X[j]) for j in range(len(X)) if j != i])  # leave-one-out
            ref = build_reference(train)
            for tr in range(trials):
                clean = X[i]
                # jitter is a FRACTION of hand size (wrist to middle-finger base), so the test
                # means the same thing for a 300 px hand and a 1500 px hand
                noise_px = jitter * np.linalg.norm(clean[9] - clean[0])
                for target in FINGERS:
                    bent = bend_finger(clean, target, bend_deg, thumb_mode=thumb_mode)
                    for name, lm0 in (("bent", bent), ("clean", clean)):
                        frames = np.stack([feat_fn(lm0 + rng.normal(0, noise_px, lm0.shape)) for _ in range(T)])
                        method_flags = {
                            "baseline": suggest(frames[-1], ref, z_thresh=z_thresh)[1],
                            "smoothed": suggest(smooth_last(frames), ref, z_thresh=z_thresh)[1],
                            "persist": persist_flag(frames, ref, z_thresh=z_thresh, persist_k=persist_k),
                        }
                        for method, flagged in method_flags.items():
                            if name == "bent":
                                s = stats[method]
                                s["n"] += 1
                                s["per_finger"][target][1] += 1
                                if flagged and flagged[0][0] == target:
                                    s["per_finger"][target][0] += 1
                                    s["finger_ok"] += 1
                                    # curl bends should be "high"; thumb-spread errors are "high" (farther out)
                                    if flagged[0][1] == "high":
                                        s["dir_ok"] += 1
                            elif target == FINGERS[0]:  # count clean sample once per trial
                                s = stats[method]
                                s["n_clean"] += 1
                                if flagged:
                                    s["false_alarm"] += 1
    out = {}
    for m, s in stats.items():
        out[m] = {"correct_finger_pct": 100 * s["finger_ok"] / max(s["n"], 1),
                  "correct_finger_and_direction_pct": 100 * s["dir_ok"] / max(s["n"], 1),
                  "false_alarm_pct_on_correct_hands": 100 * s["false_alarm"] / max(s["n_clean"], 1),
                  "n_bent": s["n"], "n_clean": s["n_clean"],
                  "per_finger_correct_pct": {f: 100 * v[0] / max(v[1], 1) for f, v in s["per_finger"].items()}}
    return out


def _print_results(res, bend, jitter, extra=""):
    print(f"\nbend={bend} deg, jitter={jitter*100:.1f}% of hand size{extra}")
    print(f"{'method':10s} {'finger ok %':>12s} {'finger+dir %':>13s} {'false alarm %':>14s}")
    for m, r in res.items():
        print(f"{m:10s} {r['correct_finger_pct']:12.1f} {r['correct_finger_and_direction_pct']:13.1f} "
              f"{r['false_alarm_pct_on_correct_hands']:14.1f}")
    print("\ncorrect-finger % by which finger was bent:")
    print(f"{'method':10s} " + " ".join(f"{f:>7s}" for f in FINGERS))
    for m, r in res.items():
        print(f"{m:10s} " + " ".join(f"{r['per_finger_correct_pct'][f]:7.1f}" for f in FINGERS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--bend", type=float, default=45)
    ap.add_argument("--jitter", type=float, default=0.03,
                    help="landmark noise std as a fraction of hand size (0.03 = 3%%)")
    ap.add_argument("--z-thresh", type=float, default=2.0,
                    help="|z| threshold before a finger is flagged")
    ap.add_argument("--persist", type=int, default=5,
                    help="frames a hint must persist (iteration 2)")
    ap.add_argument("--thumb-mode", choices=("curl", "spread"), default="curl",
                    help="curl=joint angles; spread=thumb tip distance (iteration 3)")
    args = ap.parse_args()

    data = synthetic_landmarks() if args.synthetic else load_landmarks(args.data)
    print({k: len(v) for k, v in data.items()}, "samples per letter")
    res = evaluate(data, bend_deg=args.bend, jitter=args.jitter,
                   z_thresh=args.z_thresh, persist_k=args.persist, thumb_mode=args.thumb_mode)
    extra = f" z={args.z_thresh} persist={args.persist} thumb={args.thumb_mode}"
    if args.synthetic:
        extra += " (SYNTHETIC - not real)"
    _print_results(res, args.bend, args.jitter, extra=extra)
    if not args.synthetic:
        json.dump(res, open("results.json", "w"), indent=2)
        print("saved results.json")


if __name__ == "__main__":
    main()