export const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];

export const CHAIN = {
  thumb: [1, 2, 3, 4],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};

export const TIPS = { thumb: 4, index: 8, middle: 12, ring: 16, pinky: 20 };

export const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const MIN_STD = 8;

function sub(p, q) {
  return [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
}

function dot(u, v) {
  return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

function norm(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function angleAt(p, q, r) {
  const u = sub(p, q);
  const v = sub(r, q);
  const c = dot(u, v) / (norm(u) * norm(v) + 1e-9);
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

export function curlFeatures(lm) {
  return FINGERS.map((finger) => {
    const [a, b, c, d] = CHAIN[finger];
    return ((180 - angleAt(lm[a], lm[b], lm[c])) + (180 - angleAt(lm[b], lm[c], lm[d]))) / 2;
  });
}

export function smoothLast(seq, sigma = 2) {
  const length = seq.length;
  if (!length) return null;
  const dims = seq[0].length;
  const size = length > 3
    ? Math.min(2 * Math.trunc(3 * sigma) + 1, 2 * Math.trunc(length / 2) - 1)
    : 3;
  const center = Math.trunc(size / 2);
  const kernel = [];
  let weight = 0;
  for (let i = 0; i < size; i += 1) {
    const x = i - center;
    const value = Math.exp(-(x * x) / (2 * sigma * sigma));
    kernel.push(value);
    weight += value;
  }
  for (let i = 0; i < size; i += 1) kernel[i] /= weight;
  const flipped = kernel.slice().reverse();
  const pad = center;
  const smoothed = [];
  for (let dim = 0; dim < dims; dim += 1) {
    const padded = [];
    for (let i = 0; i < pad; i += 1) padded.push(seq[0][dim]);
    for (let t = 0; t < length; t += 1) padded.push(seq[t][dim]);
    for (let i = 0; i < pad; i += 1) padded.push(seq[length - 1][dim]);
    const start = padded.length - flipped.length;
    let last = 0;
    for (let j = 0; j < flipped.length; j += 1) last += padded[start + j] * flipped[j];
    smoothed.push(last);
  }
  return smoothed;
}

export function suggest(feat, ref, zThresh) {
  const z = feat.map((value, i) => (value - ref.mean[i]) / Math.max(ref.std[i], MIN_STD));
  let best = 0;
  for (let i = 1; i < z.length; i += 1) {
    if (Math.abs(z[i]) > Math.abs(z[best])) best = i;
  }
  if (Math.abs(z[best]) <= zThresh) return null;
  return {
    finger: FINGERS[best],
    direction: z[best] > 0 ? "high" : "low",
    z: z[best],
  };
}

function sameHint(a, b) {
  if (!a || !b) return !a && !b;
  return a.finger === b.finger && a.direction === b.direction;
}

function decision(window, ref, policy) {
  const smoothed = window.length === 1 ? window[0] : smoothLast(window, policy.sigma);
  return suggest(smoothed, ref, policy.z_thresh);
}

export function judge(feats, ref, policy) {
  if (!feats.length || feats[0].length !== 5) return { state: "wait", hint: null };
  if (feats.length < policy.min_frames) return { state: "wait", hint: null };
  const persist = Math.max(1, policy.persist_k | 0);
  if (persist === 1) {
    const choice = decision(feats, ref, policy);
    return choice ? { state: "hint", hint: choice } : { state: "ok", hint: null };
  }
  if (feats.length < persist) return { state: "wait", hint: null };
  const decisions = [];
  for (let end = feats.length - persist + 1; end <= feats.length; end += 1) {
    decisions.push(decision(feats.slice(0, end), ref, policy));
  }
  if (decisions.some((item) => !sameHint(item, decisions[0]))) return { state: "wait", hint: null };
  if (!decisions[0]) return { state: "ok", hint: null };
  return { state: "hint", hint: decisions[0] };
}

export function gateReason(xy, score, width, height, policy) {
  if (!xy) return "no_hand";
  if (Number(score) < Number(policy.conf_min)) return "low_conf";
  const hand = Math.hypot(xy[9][0] - xy[0][0], xy[9][1] - xy[0][1]);
  if (hand / Math.max(Number(width), Number(height), 1) < Number(policy.min_hand_frac)) return "small";
  const margin = Number(policy.border_margin);
  let near = 0;
  for (const point of xy) {
    if (
      point[0] < margin * width
      || point[0] > (1 - margin) * width
      || point[1] < margin * height
      || point[1] > (1 - margin) * height
    ) near += 1;
  }
  if (near >= 3) return "clipped";
  return null;
}

export function hintSentence(hint, hints) {
  if (!hint) return "";
  return hints[`${hint.finger}|${hint.direction}`] || "";
}

export const GATE_MESSAGE = "I can't see your hand clearly yet.";
export const WAIT_MESSAGE = "Hold the sign steady…";
export const OK_MESSAGE = "Looks good.";
