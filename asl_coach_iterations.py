"""False-alarm policy, confidence gate, and Procrustes comparison.

A partial run (--letters or --trials) prints only and does not write coach_config.json.
"""
import argparse
import json
import os
import time

import numpy as np

from asl_coach_experiment import (
    FINGERS,
    bend_finger,
    build_reference,
    curl_features,
    hand_features,
    smooth_last,
    suggest,
    synthetic_landmarks,
)
from asl_coach_live import (
    CACHE_PATH,
    CONFIG_PATH,
    DEFAULT_POLICY,
    build_cache,
    gate_reason,
    judge,
    load_cache,
    save_config,
    save_references,
    self_check as live_self_check,
)

ROOT = os.path.dirname(os.path.abspath(__file__))

CURL_SPECS = (
    ("baseline_z20", ("baseline", 2.0)),
    ("smooth_z20", ("smooth", 2.0, 1)),
    ("smooth_z25", ("smooth", 2.5, 1)),
    ("smooth_z25_p2", ("smooth", 2.5, 2)),
    ("smooth_z25_p3", ("smooth", 2.5, 3)),
)
CANDIDATES = ("smooth_z25", "smooth_z25_p2", "smooth_z25_p3")

DISTAL = {
    "thumb": (3, 4),
    "index": (7, 8),
    "middle": (11, 12),
    "ring": (15, 16),
    "pinky": (19, 20),
}


def empty_stats(methods):
    return {
        m: {
            "finger_ok": 0,
            "dir_ok": 0,
            "n": 0,
            "false_alarm": 0,
            "n_clean": 0,
            "per_finger": {f: [0, 0] for f in FINGERS},
        }
        for m in methods
    }


def note_bent(stats, method, flagged, target):
    s = stats[method]
    s["n"] += 1
    s["per_finger"][target][1] += 1
    if flagged and flagged[0][0] == target:
        s["per_finger"][target][0] += 1
        s["finger_ok"] += 1
        if flagged[0][1] == "high":
            s["dir_ok"] += 1


def note_clean(stats, method, flagged):
    s = stats[method]
    s["n_clean"] += 1
    if flagged:
        s["false_alarm"] += 1


def pack(stats):
    out = {}
    for method, s in stats.items():
        out[method] = {
            "correct_finger_pct": 100.0 * s["finger_ok"] / max(s["n"], 1),
            "correct_finger_and_direction_pct": 100.0 * s["dir_ok"] / max(s["n"], 1),
            "false_alarm_pct_on_correct_hands": 100.0 * s["false_alarm"] / max(s["n_clean"], 1),
            "n_bent": int(s["n"]),
            "n_clean": int(s["n_clean"]),
            "per_finger_correct_pct": {
                f: 100.0 * v[0] / max(v[1], 1) for f, v in s["per_finger"].items()
            },
        }
    return out


def format_table(res):
    lines = [
        f"{'method':22s} {'finger ok %':>12s} {'finger+dir %':>13s} {'false alarm %':>14s} {'n_bent':>8s} {'n_clean':>8s}"
    ]
    for method, row in res.items():
        lines.append(
            f"{method:22s} {row['correct_finger_pct']:12.1f} "
            f"{row['correct_finger_and_direction_pct']:13.1f} "
            f"{row['false_alarm_pct_on_correct_hands']:14.1f} "
            f"{row['n_bent']:8d} {row['n_clean']:8d}"
        )
    lines.append("")
    lines.append("correct-finger % by which finger was bent:")
    lines.append(f"{'method':22s} " + " ".join(f"{f:>7s}" for f in FINGERS))
    for method, row in res.items():
        lines.append(
            f"{method:22s} " + " ".join(f"{row['per_finger_correct_pct'][f]:7.1f}" for f in FINGERS)
        )
    return "\n".join(lines)


def write_pair(stem, header, res, extra=None):
    text = header.rstrip() + "\n\n" + format_table(res) + "\n"
    if extra:
        text += "\n" + extra.rstrip() + "\n"
    txt_path = os.path.join(ROOT, stem + ".txt")
    json_path = os.path.join(ROOT, stem + ".json")
    with open(txt_path, "w") as f:
        f.write(text)
    payload = {"header": header, "results": res}
    if extra:
        payload["notes"] = extra
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(text, flush=True)
    print(f"saved {txt_path}", flush=True)


def jitter_landmarks(lm, rng, fraction, T):
    noise = fraction * (np.linalg.norm(lm[9] - lm[0]) + 1e-9)
    return np.stack([lm + rng.normal(0.0, noise, lm.shape) for _ in range(T)])


def curl_flags(frames, ref, spec):
    if spec[0] == "baseline":
        return suggest(frames[-1], ref, z_thresh=spec[1])[1]
    _, z_thresh, persist_k = spec
    state, hint = judge(frames, ref, z_thresh, persist_k, sigma=2.0, min_frames=1)
    if state != "hint":
        return []
    return [(hint[0], hint[1], 0.0)]


def feature_seq(landmarks):
    return np.stack([hand_features(lm) for lm in landmarks])


def evaluate_curl(data, bend_deg=45, jitter=0.03, T=15, trials=5, seed=0):
    rng = np.random.default_rng(seed)
    methods = [name for name, _ in CURL_SPECS]
    stats = empty_stats(methods)
    for letter in sorted(data):
        X = data[letter]
        t0 = time.perf_counter()
        for i in range(len(X)):
            train = np.stack([hand_features(X[j]) for j in range(len(X)) if j != i])
            ref = build_reference(train)
            for _ in range(trials):
                clean_feats = feature_seq(jitter_landmarks(X[i], rng, jitter, T))
                for name, spec in CURL_SPECS:
                    note_clean(stats, name, curl_flags(clean_feats, ref, spec))
                for target in FINGERS:
                    bent = bend_finger(X[i], target, bend_deg)
                    bent_feats = feature_seq(jitter_landmarks(bent, rng, jitter, T))
                    for name, spec in CURL_SPECS:
                        note_bent(stats, name, curl_flags(bent_feats, ref, spec), target)
        print(f"  curl {letter}: {len(X)} hands in {time.perf_counter() - t0:.1f}s", flush=True)
    return pack(stats)


def choose_policy(res):
    """Lowest false-alarm rate among z=2.5 settings that still name the finger at least half the time."""
    viable = [name for name in CANDIDATES if res[name]["correct_finger_pct"] >= 50.0]
    pool = viable or ["smooth_z25"]
    best = min(
        pool,
        key=lambda name: (
            res[name]["false_alarm_pct_on_correct_hands"],
            -res[name]["correct_finger_pct"],
        ),
    )
    z_thresh, persist_k = {"smooth_z25": (2.5, 1), "smooth_z25_p2": (2.5, 2), "smooth_z25_p3": (2.5, 3)}[best]
    if viable:
        why = (
            f"Among smoothing at z=2.5 with persistence 1, 2, or 3 frames, "
            f"methods below 50% correct-finger were set aside, then the lowest false-alarm rate was kept. "
            f"Selected {best}."
        )
    else:
        why = (
            "Every z=2.5 persistence setting fell under 50% correct-finger, "
            "so the demo uses smoothing at z=2.5 with no extra persistence."
        )
    return best, z_thresh, persist_k, why


def evaluate_gate(data, spec, policy, bend_deg=45, jitter=0.03, T=15, trials=5, seed=0, drop=0.30, junk=0.25):
    """Two paired checks of the same coaching rule with and without the gate.

    Visible history: the newest frame is a real detection, and each earlier
    frame is dropped with probability `drop`. The gated coach ignores dropped
    frames. The ungated coach treats them as a bad detection (landmark noise of
    `junk` times hand size) and still smooths them in.

    Lost current frame: the newest frame has no detection. The gated coach
    emits no correction. The ungated coach repeats the decision it would have
    made from the frames it still has.
    """
    rng = np.random.default_rng(seed)
    stats = empty_stats(("gated", "ungated"))
    lost = {
        "n_bent": 0,
        "n_clean": 0,
        "gated_bent": 0,
        "ungated_bent": 0,
        "gated_clean": 0,
        "ungated_clean": 0,
    }
    for letter in sorted(data):
        X = data[letter]
        t0 = time.perf_counter()
        for i in range(len(X)):
            train = np.stack([hand_features(X[j]) for j in range(len(X)) if j != i])
            ref = build_reference(train)
            for _ in range(trials):
                _visible_case(X[i], None, ref, spec, rng, jitter, junk, T, drop, stats, lost, bent_target=None)
                for target in FINGERS:
                    bent = bend_finger(X[i], target, bend_deg)
                    _visible_case(bent, target, ref, spec, rng, jitter, junk, T, drop, stats, lost, bent_target=target)
                    _lost_case(bent, ref, spec, rng, jitter, T, drop, policy, lost, bent=True)
                _lost_case(X[i], ref, spec, rng, jitter, T, drop, policy, lost, bent=False)
        print(f"  gate {letter}: {len(X)} hands in {time.perf_counter() - t0:.1f}s", flush=True)
    visible = pack(stats)
    n_b = max(lost["n_bent"], 1)
    n_c = max(lost["n_clean"], 1)
    lost_out = {
        "n_bent": int(lost["n_bent"]),
        "n_clean": int(lost["n_clean"]),
        "gated_correction_hint_pct_on_bent_then_lost": 100.0 * lost["gated_bent"] / n_b,
        "ungated_stale_correction_hint_pct_on_bent_then_lost": 100.0 * lost["ungated_bent"] / n_b,
        "gated_correction_hint_pct_on_clean_then_lost": 100.0 * lost["gated_clean"] / n_c,
        "ungated_stale_correction_hint_pct_on_clean_then_lost": 100.0 * lost["ungated_clean"] / n_c,
    }
    return visible, lost_out


def _mask(rng, T, drop, last_visible):
    visible = rng.random(T) >= drop
    visible[-1] = last_visible
    return visible


def _visible_case(lm, target, ref, spec, rng, jitter, junk, T, drop, stats, lost, bent_target):
    del lost, bent_target
    visible = _mask(rng, T, drop, True)
    good = feature_seq(jitter_landmarks(lm, rng, jitter, T))
    bad = feature_seq(jitter_landmarks(lm, rng, junk, T))
    gated = good[visible]
    mixed = np.where(visible[:, None], good, bad)
    flagged_g = curl_flags(gated, ref, spec) if len(gated) else []
    flagged_u = curl_flags(mixed, ref, spec)
    if target is None:
        note_clean(stats, "gated", flagged_g)
        note_clean(stats, "ungated", flagged_u)
    else:
        note_bent(stats, "gated", flagged_g, target)
        note_bent(stats, "ungated", flagged_u, target)


def _lost_case(lm, ref, spec, rng, jitter, T, drop, policy, lost, bent):
    visible = _mask(rng, T, drop, False)
    good = feature_seq(jitter_landmarks(lm, rng, jitter, T))
    prefix = good[visible]
    reason = gate_reason(None, 0.0, 640, 480, policy)
    if reason is None and len(prefix):
        flagged_g = curl_flags(prefix, ref, spec)
    else:
        flagged_g = []
    flagged_u = curl_flags(prefix, ref, spec) if len(prefix) else []
    if bent:
        lost["n_bent"] += 1
        lost["gated_bent"] += int(bool(flagged_g))
        lost["ungated_bent"] += int(bool(flagged_u))
    else:
        lost["n_clean"] += 1
        lost["gated_clean"] += int(bool(flagged_g))
        lost["ungated_clean"] += int(bool(flagged_u))


def photo_gate_summary(data, scores, hw, policy):
    counts = {"pass": 0, "no_hand": 0, "low_conf": 0, "small": 0, "clipped": 0}
    all_scores = []
    for letter in sorted(data):
        for i in range(len(data[letter])):
            xy = data[letter][i][:, :2]
            h, w = (int(hw[letter][i][0]), int(hw[letter][i][1]))
            score = float(scores[letter][i])
            all_scores.append(score)
            reason = gate_reason(xy, score, w, h, policy)
            counts[reason or "pass"] += 1
    arr = np.array(all_scores, dtype=np.float64) if all_scores else np.array([0.0])
    return {
        "n": int(arr.size),
        "score_min": float(arr.min()),
        "score_p10": float(np.percentile(arr, 10)),
        "score_median": float(np.median(arr)),
        "fraction_below_0.6": float(np.mean(arr < 0.6)),
        "fraction_below_0.8": float(np.mean(arr < 0.8)),
        "gate_counts": counts,
    }


def bend_visibility(data, bend_deg=45):
    """How far a synthetic 45° bend moves the fingertip, as a fraction of hand size."""
    xy_rows = {f: [] for f in FINGERS}
    xyz_rows = {f: [] for f in FINGERS}
    for X in data.values():
        for lm in X:
            hand_xy = np.linalg.norm(lm[9, :2] - lm[0, :2]) + 1e-9
            hand_3 = np.linalg.norm(lm[9] - lm[0]) + 1e-9
            for finger in FINGERS:
                bent = bend_finger(lm, finger, bend_deg)
                tip = DISTAL[finger][1]
                xy_rows[finger].append(np.linalg.norm(bent[tip, :2] - lm[tip, :2]) / hand_xy)
                xyz_rows[finger].append(np.linalg.norm(bent[tip] - lm[tip]) / hand_3)
    xy = {f: float(np.median(v)) for f, v in xy_rows.items()}
    xyz = {f: float(np.median(v)) for f, v in xyz_rows.items()}
    non_thumb = float(np.median([xy[f] for f in FINGERS if f != "thumb"]))
    dims = 2 if non_thumb >= 0.10 else 3
    return dims, xy, xyz, non_thumb


def umeyama(src, dst):
    """Similarity that maps src onto dst. Points are rows. Reflection is not allowed."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    U, S, Vt = np.linalg.svd(X.T @ Y)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt = Vt.copy()
        Vt[-1] *= -1
        R = Vt.T @ U.T
        S = S.copy()
        S[-1] *= -1
    scale = float(np.sum(S) / (np.sum(X * X) + 1e-12))
    # Row vectors: the map is p -> scale * (p @ R.T) + t. R itself is the
    # column-vector rotation from the SVD.
    t = mu_d - scale * (mu_s @ R.T)
    aligned = scale * (src @ R.T) + t
    return aligned, scale, R, t


def apply_sim(pts, scale, R, t):
    return scale * (np.asarray(pts, dtype=np.float64) @ R.T) + t


def points_of(lm, dims):
    return np.asarray(lm, dtype=np.float64)[:, :dims]


def normalize_shape(pts):
    pts = np.asarray(pts, dtype=np.float64)
    pts = pts - pts.mean(axis=0)
    scale = np.linalg.norm(pts[9] - pts[0]) + 1e-9
    return pts / scale


def ransac_residuals(src, dst, tau, iters, rng, min_pts):
    n = src.shape[0]
    best_inl = None
    best_count = -1
    for _ in range(iters):
        idx = rng.choice(n, size=min_pts, replace=False)
        try:
            _, scale, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(scale) or scale <= 1e-8:
            continue
        resid = np.linalg.norm(apply_sim(src, scale, R, t) - dst, axis=1)
        inl = resid < tau
        count = int(inl.sum())
        if count > best_count:
            best_count = count
            best_inl = inl
    if best_inl is None or int(best_inl.sum()) < min_pts:
        _, scale, R, t = umeyama(src, dst)
    else:
        _, scale, R, t = umeyama(src[best_inl], dst[best_inl])
    return np.linalg.norm(apply_sim(src, scale, R, t) - dst, axis=1)


def finger_scores(resid):
    return np.array([resid[list(DISTAL[f])].mean() for f in FINGERS], dtype=np.float64)


def gpa_mean(shapes, rounds=3):
    mean = normalize_shape(shapes[0])
    for _ in range(rounds):
        acc = np.zeros_like(mean)
        for shape in shapes:
            try:
                aligned, scale, _, _ = umeyama(shape, mean)
                if (not np.isfinite(scale)) or (not np.isfinite(aligned).all()):
                    raise np.linalg.LinAlgError
            except np.linalg.LinAlgError:
                aligned = normalize_shape(shape)
            acc += aligned
        mean = normalize_shape(acc / len(shapes))
    return mean


def fit_proto(train_lms, dims, tau, iters, rng):
    shapes = [points_of(lm, dims) for lm in train_lms]
    mean = gpa_mean(shapes)
    min_pts = 2 if dims == 2 else 3
    rows = [finger_scores(ransac_residuals(shape, mean, tau, iters, rng, min_pts)) for shape in shapes]
    arr = np.stack(rows)
    mu = arr.mean(axis=0)
    std = np.maximum(arr.std(axis=0), 0.02)
    return mean, mu, std


def residual_features(lms, mean, dims, tau, iters, rng):
    min_pts = 2 if dims == 2 else 3
    rows = []
    curls = []
    for lm in lms:
        resid = ransac_residuals(points_of(lm, dims), mean, tau, iters, rng, min_pts)
        rows.append(finger_scores(resid))
        curls.append(curl_features(lm if lm.shape[1] == 3 else _lift(lm)))
    return np.stack(rows), np.stack(curls)


def _lift(lm):
    """Curl features need xyz. A flat self-check hand gets z = 0."""
    if lm.shape[1] == 3:
        return lm
    out = np.zeros((lm.shape[0], 3), dtype=np.float64)
    out[:, : lm.shape[1]] = lm
    return out


def flag_residual(score, curl, curl_mean, mu, std, z_thresh):
    z = (score - mu) / std
    i = int(np.argmax(z))
    if z[i] <= z_thresh:
        return []
    direction = "high" if curl[i] >= curl_mean[i] else "low"
    return [(FINGERS[i], direction, float(z[i]))]


def evaluate_procrustes(data, dims, tau=0.12, ransac_iters=20, bend_deg=45, jitter=0.03, T=15, trials=5, seed=0):
    rng_noise = np.random.default_rng(seed)
    rng_fit = np.random.default_rng(seed + 1)
    methods = ("procrustes_last_z2", "procrustes_last_z25", "procrustes_smooth_z2", "procrustes_smooth_z25")
    stats = empty_stats(methods)
    z_of = {
        "procrustes_last_z2": 2.0,
        "procrustes_last_z25": 2.5,
        "procrustes_smooth_z2": 2.0,
        "procrustes_smooth_z25": 2.5,
    }
    for letter in sorted(data):
        X = data[letter]
        t0 = time.perf_counter()
        for i in range(len(X)):
            train_lms = [X[j] for j in range(len(X)) if j != i]
            mean, mu, std = fit_proto(train_lms, dims, tau, ransac_iters, rng_fit)
            curl_mean, _ = build_reference(np.stack([curl_features(lm) for lm in train_lms]))
            for _ in range(trials):
                clean_lms = jitter_landmarks(X[i], rng_noise, jitter, T)
                _score_proto(clean_lms, mean, mu, std, curl_mean, dims, tau, ransac_iters, rng_fit, z_of, stats, None)
                for target in FINGERS:
                    bent = bend_finger(X[i], target, bend_deg)
                    bent_lms = jitter_landmarks(bent, rng_noise, jitter, T)
                    _score_proto(
                        bent_lms, mean, mu, std, curl_mean, dims, tau, ransac_iters, rng_fit, z_of, stats, target
                    )
        print(f"  procrustes {letter}: {len(X)} hands in {time.perf_counter() - t0:.1f}s", flush=True)
    return pack(stats)


def _score_proto(lms, mean, mu, std, curl_mean, dims, tau, iters, rng, z_of, stats, target):
    scores, curls = residual_features(lms, mean, dims, tau, iters, rng)
    last_score, last_curl = scores[-1], curls[-1]
    sm_score = smooth_last(scores) if len(scores) > 1 else last_score
    sm_curl = smooth_last(curls) if len(curls) > 1 else last_curl
    flagged = {
        "procrustes_last_z2": flag_residual(last_score, last_curl, curl_mean, mu, std, z_of["procrustes_last_z2"]),
        "procrustes_last_z25": flag_residual(last_score, last_curl, curl_mean, mu, std, z_of["procrustes_last_z25"]),
        "procrustes_smooth_z2": flag_residual(sm_score, sm_curl, curl_mean, mu, std, z_of["procrustes_smooth_z2"]),
        "procrustes_smooth_z25": flag_residual(sm_score, sm_curl, curl_mean, mu, std, z_of["procrustes_smooth_z25"]),
    }
    for method, flags in flagged.items():
        if target is None:
            note_clean(stats, method, flags)
        else:
            note_bent(stats, method, flags, target)


def _flat_hand():
    pts = np.zeros((21, 2), dtype=np.float64)
    pts[0] = [0.0, 0.0]
    pts[1] = [-1.6, 1.2]
    pts[5] = [-2.0, 4.2]
    pts[9] = [-0.6, 4.6]
    pts[13] = [0.8, 4.4]
    pts[17] = [2.1, 3.9]
    chains = {1: [2, 3, 4], 5: [6, 7, 8], 9: [10, 11, 12], 13: [14, 15, 16], 17: [18, 19, 20]}
    for base, joints in chains.items():
        direction = np.array([-1.0, 0.35] if base == 1 else [0.0, 1.0], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        p = pts[base].copy()
        for joint in joints:
            p = p + 1.35 * direction
            pts[joint] = p
    return pts


def _rotate_index(pts, deg):
    ang = np.deg2rad(deg)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]])
    out = pts.copy()
    origin = pts[6]
    for joint in (7, 8):
        out[joint] = origin + (pts[joint] - origin) @ R
    return out


def check_umeyama():
    rng = np.random.default_rng(0)
    for dims in (2, 3):
        src = rng.normal(size=(21, dims))
        A = rng.normal(size=(dims, dims))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        shift = rng.normal(size=dims)
        dst = 1.7 * (src @ Q) + shift
        aligned, scale, _, _ = umeyama(src, dst)
        err = float(np.max(np.abs(aligned - dst)))
        assert err < 1e-6, (dims, err, scale)
    print("umeyama self-check ok", flush=True)


def check_procrustes_toy():
    rng = np.random.default_rng(1)
    base = _flat_hand()
    hands = [base + rng.normal(0, 0.04, base.shape) for _ in range(16)]
    mean, mu, std = fit_proto(hands[1:], dims=2, tau=0.12, iters=30, rng=rng)
    ok = finger_scores(ransac_residuals(points_of(hands[0], 2), mean, 0.12, 30, rng, 2))
    bad_pts = _rotate_index(hands[0], 55)
    bad = finger_scores(ransac_residuals(points_of(bad_pts, 2), mean, 0.12, 30, rng, 2))
    z_ok = (ok - mu) / std
    z_bad = (bad - mu) / std
    assert int(np.argmax(z_bad)) == FINGERS.index("index"), z_bad
    assert z_bad[FINGERS.index("index")] > 2.0, z_bad
    assert np.max(z_ok) < z_bad[FINGERS.index("index")], (z_ok, z_bad)
    print("procrustes toy self-check ok", z_bad.round(2), flush=True)


def check_synthetic_curl():
    data = synthetic_landmarks(n_per_letter=8, seed=0)
    res = evaluate_curl(data, trials=1, T=8, seed=0)
    print(format_table(res), flush=True)
    assert res["smooth_z20"]["correct_finger_pct"] > 40.0, res["smooth_z20"]
    print("synthetic curl self-check ok", flush=True)


def _shift_lines(xy, xyz, dims, non_thumb):
    lines = ["Median fingertip move from a 45° bend, as a fraction of hand size:"]
    lines.append(f"{'finger':8s} {'image plane':>12s} {'3D':>8s}")
    for finger in FINGERS:
        lines.append(f"{finger:8s} {xy[finger]:12.3f} {xyz[finger]:8.3f}")
    plane = "the image plane (x, y)" if dims == 2 else "3D, because the image-plane move is small"
    lines.append(
        f"Non-thumb image-plane median is {non_thumb:.3f}. "
        f"Procrustes uses {plane}. Inlier threshold is 0.12 of hand size."
    )
    return "\n".join(lines)


def _lost_lines(lost):
    return "\n".join(
        [
            "When the newest frame has no detection:",
            f"  gated correction hints, after a bent hand:  {lost['gated_correction_hint_pct_on_bent_then_lost']:.1f}%",
            f"  ungated stale hints, after a bent hand:    {lost['ungated_stale_correction_hint_pct_on_bent_then_lost']:.1f}%",
            f"  gated correction hints, after a correct hand: {lost['gated_correction_hint_pct_on_clean_then_lost']:.1f}%",
            f"  ungated stale hints, after a correct hand:   {lost['ungated_stale_correction_hint_pct_on_clean_then_lost']:.1f}%",
            f"  n bent {lost['n_bent']}, n clean {lost['n_clean']}",
        ]
    )


def _photo_lines(summary, policy):
    counts = summary["gate_counts"]
    return "\n".join(
        [
            "Handedness score on the cached reference photos "
            f"(min {summary['score_min']:.3f}, 10th pct {summary['score_p10']:.3f}, median {summary['score_median']:.3f}). "
            f"Share below 0.6: {100 * summary['fraction_below_0.6']:.1f}%. "
            f"Share below 0.8: {100 * summary['fraction_below_0.8']:.1f}%.",
            "Reference photos through the live gate "
            f"(conf ≥ {policy['conf_min']}, hand ≥ {policy['min_hand_frac']} of the long side, "
            f"fewer than 3 landmarks in the outer {policy['border_margin']:.0%}): "
            + ", ".join(f"{k} {v}" for k, v in counts.items()),
            "The score is MediaPipe's left/right confidence, not the palm-detector score. "
            "A missed detection never returns landmarks, so it is counted as no hand.",
        ]
    )


def is_official(args):
    return (
        not args.letters
        and args.trials == 5
        and args.T == 15
        and abs(args.jitter - 0.03) < 1e-9
        and abs(args.bend - 45) < 1e-9
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data_midterm"))
    ap.add_argument("--which", default="all", help="all, or a comma list: combined,gate,procrustes")
    ap.add_argument("--letters", default="", help="optional subset, for a short run")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--T", type=int, default=15)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--bend", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument(
        "--out-prefix",
        default="",
        help="write results_<prefix>_*.json and leave results_final_* and coach_config.json unchanged",
    )
    args = ap.parse_args()
    which = set(args.which.split(",")) if args.which != "all" else {"combined", "gate", "procrustes"}
    official = is_official(args)
    prefix = args.out_prefix.strip()

    live_self_check()
    check_umeyama()
    check_procrustes_toy()
    check_synthetic_curl()

    if args.rebuild_cache or not os.path.exists(CACHE_PATH):
        print("Building landmark cache…", flush=True)
        data, scores, hw = build_cache(args.data, CACHE_PATH)
    else:
        print(f"Loading {CACHE_PATH}", flush=True)
        data, scores, hw = load_cache(CACHE_PATH)
    if (official or not args.letters) and not prefix:
        save_references(data)
        print(f"Saved references for {', '.join(sorted(data))} ({sum(len(v) for v in data.values())} hands)", flush=True)

    if args.letters:
        keep = {p.strip().upper() for p in args.letters.split(",") if p.strip()}
        data = {k: v for k, v in data.items() if k in keep}
        scores = {k: v for k, v in scores.items() if k in keep}
        hw = {k: v for k, v in hw.items() if k in keep}
        print("Partial run. Result files and coach_config.json are left unchanged.", flush=True)

    counts = ", ".join(f"{k} {len(v)}" for k, v in sorted(data.items()))
    print("Evaluating " + counts, flush=True)
    kw = dict(bend_deg=args.bend, jitter=args.jitter, T=args.T, trials=args.trials, seed=args.seed)

    chosen = None
    if "combined" in which:
        print("Iteration: combined smoothing, z threshold, and persistence", flush=True)
        res = evaluate_curl(data, **kw)
        best, z_thresh, persist_k, why = choose_policy(res)
        chosen = (best, z_thresh, persist_k, why, res[best])
        header = (
            "Combined false-alarm policy, recomputed on the cached landmarks.\n"
            f"Leave-one-out, bend {args.bend:g}°, jitter {args.jitter:.0%} of hand size, "
            f"T={args.T}, trials={args.trials}, seed={args.seed}.\n"
            "baseline_z20 and smooth_z20 repeat the midterm rules (single frame, and Gaussian smoothing at z=2.0).\n"
            "The z=2.5 rows add that threshold, then require the smoothed hint to agree for 2 or 3 frames.\n"
            f"Letters: {counts}.\n"
            f"Selection: {why}"
        )
        if prefix:
            header += (
                "\nComputed after the demo. The demo video's live coach uses the 14-letter results "
                "in results_final_* and coach_config.json. Those files are not changed. "
                "This run includes the letters added after that measurement."
            )
            write_pair(f"results_{prefix}_combined_0.03", header, res)
        elif official:
            write_pair("results_final_combined_0.03", header, res)
            policy = dict(DEFAULT_POLICY)
            policy.update(
                {
                    "z_thresh": z_thresh,
                    "persist_k": persist_k,
                    "method": best,
                    "reason": why,
                    "finger_ok": res[best]["correct_finger_pct"],
                    "false_alarm": res[best]["false_alarm_pct_on_correct_hands"],
                }
            )
            save_config(policy, CONFIG_PATH)
            print(f"Wrote {CONFIG_PATH}: {best}, z={z_thresh}, persist={persist_k}", flush=True)
        else:
            print(header, flush=True)
            print(format_table(res), flush=True)

    if chosen is None and os.path.exists(CONFIG_PATH):
        saved = json.load(open(CONFIG_PATH))
        spec_name = saved.get("method", "smooth_z25")
        spec = dict(CURL_SPECS).get(spec_name, ("smooth", float(saved.get("z_thresh", 2.5)), int(saved.get("persist_k", 1))))
        chosen = (spec_name, spec[1] if spec[0] != "baseline" else 2.5, spec[2] if spec[0] == "smooth" else 1, saved.get("reason", ""), None)
    if chosen is None:
        chosen = ("smooth_z25", 2.5, 1, "fallback smoothing at z=2.5", None)
    name, z_thresh, persist_k, why, _row = chosen
    spec = ("baseline", z_thresh) if persist_k <= 1 and name.startswith("baseline") else ("smooth", z_thresh, max(persist_k, 1))
    policy = dict(DEFAULT_POLICY)
    policy.update({"z_thresh": z_thresh, "persist_k": max(persist_k, 1), "method": name, "reason": why})

    if "gate" in which:
        print(f"Iteration: confidence gate on top of {name}", flush=True)
        visible, lost = evaluate_gate(data, spec, policy, drop=0.30, junk=0.25, **kw)
        summary = photo_gate_summary(data, scores, hw, policy)
        header = (
            "Confidence gate, measured on top of the shipped coaching rule "
            f"({name}, z={z_thresh:g}, persistence={max(persist_k, 1)}).\n"
            f"Same bend / jitter / T / trials as the combined run (seed {args.seed}).\n"
            "Visible-history table: the newest frame is kept, and 30% of earlier frames are dropped. "
            "Gated throws those frames away. Ungated fills them with landmark noise at 25% of hand size "
            "and still runs the smoother.\n"
            "Lost-current numbers are below the table: the newest frame has no detection. "
            "Gated gives no correction. Ungated repeats whatever the remaining frames would have said."
        )
        extra = _lost_lines(lost) + "\n\n" + _photo_lines(summary, policy)
        if prefix:
            header += (
                "\nComputed after the demo. The demo video's live coach uses the 14-letter results "
                "in results_final_* and coach_config.json. Those files are not changed. "
                "This run includes the letters added after that measurement."
            )
            gate_stem = f"results_{prefix}_confidence_gate_0.03"
            write_pair(gate_stem, header, visible, extra=extra)
            with open(os.path.join(ROOT, gate_stem + ".json")) as f:
                payload = json.load(f)
            payload["lost_current_frame"] = lost
            payload["reference_photos"] = summary
            with open(os.path.join(ROOT, gate_stem + ".json"), "w") as f:
                json.dump(payload, f, indent=2)
        elif official:
            write_pair("results_final_confidence_gate_0.03", header, visible, extra=extra)
            with open(os.path.join(ROOT, "results_final_confidence_gate_0.03.json")) as f:
                payload = json.load(f)
            payload["lost_current_frame"] = lost
            payload["reference_photos"] = summary
            with open(os.path.join(ROOT, "results_final_confidence_gate_0.03.json"), "w") as f:
                json.dump(payload, f, indent=2)
        else:
            print(header, flush=True)
            print(format_table(visible), flush=True)
            print(extra, flush=True)

    if "procrustes" in which:
        print("Iteration: Procrustes + RANSAC", flush=True)
        dims, xy, xyz, non_thumb = bend_visibility(data, bend_deg=args.bend)
        shift = _shift_lines(xy, xyz, dims, non_thumb)
        print(shift, flush=True)
        res = evaluate_procrustes(data, dims=dims, tau=0.12, ransac_iters=20, **kw)
        plane = "2D image plane" if dims == 2 else "3D landmarks"
        header = (
            "Whole-hand Procrustes with RANSAC, same photos and the same 45° bend test.\n"
            f"Each hand is a similarity (scale, rotation, translation, no reflection) in the {plane}.\n"
            "RANSAC draws 20 minimal subsets and ignores landmarks farther than 0.12 hand-sizes from the letter's mean shape, "
            "then refits on the inliers. The score for a finger is the mean leftover distance of its two outer joints.\n"
            "That distance is a z-score against the leave-one-out reference. Direction (curl vs straighten) still comes from the curl angle, "
            "because a distance has no sign.\n"
            f"{shift}\n"
            "procrustes_last_* uses the newest frame. procrustes_smooth_* smooths the distance, and the curl used for direction, over the 15-frame window."
        )
        if prefix:
            header += (
                "\nComputed after the demo. The demo video's live coach uses the 14-letter results "
                "in results_final_* and coach_config.json. Those files are not changed. "
                "This run includes the letters added after that measurement."
            )
            write_pair(f"results_{prefix}_procrustes_0.03", header, res)
        elif official:
            write_pair("results_final_procrustes_0.03", header, res)
        else:
            print(header, flush=True)
            print(format_table(res), flush=True)


if __name__ == "__main__":
    main()
