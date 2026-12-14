import { readFileSync, writeFileSync } from "fs";
import { curlFeatures, judge } from "../js/coach.js";

const reference = JSON.parse(readFileSync(new URL("../data/reference.json", import.meta.url), "utf8"));
const rows = JSON.parse(readFileSync("/tmp/asl_parity_landmarks.json", "utf8"));
const policy = { ...reference.policy, min_frames: 1 };

function decide(landmarks, letter) {
  if (!landmarks) return { finger: null, direction: null, curl: null };
  const curl = curlFeatures(landmarks);
  const repeated = Array.from({ length: 15 }, () => curl);
  const verdict = judge(repeated, reference.letters[letter], policy);
  const hint = verdict.hint;
  return {
    finger: hint ? hint.finger : null,
    direction: hint ? hint.direction : null,
    curl,
  };
}

function maxAbs(a, b) {
  if (!a || !b) return null;
  let worst = 0;
  for (let i = 0; i < a.length; i += 1) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

const report = rows.map((row) => {
  const fromPython = decide(row.python_landmarks, row.letter);
  const fromTask = decide(row.task_landmarks, row.letter);
  const pythonFinger = fromPython.finger;
  const sameMath = maxAbs(fromPython.curl, row.python_curl) < 1e-6 && true;
  return {
    letter: row.letter,
    file: row.file,
    python_finger: row.python_finger,
    python_direction: row.python_direction,
    js_on_python_landmarks_finger: fromPython.finger,
    js_on_python_landmarks_direction: fromPython.direction,
    math_curl_max_abs_diff: maxAbs(fromPython.curl, row.python_curl),
    task_finger: fromTask.finger,
    task_direction: fromTask.direction,
    task_saw_hand: Boolean(row.task_landmarks),
    curl_max_abs_diff_vs_task_model: maxAbs(row.python_curl, fromTask.curl),
    js_matches_python: fromPython.finger === row.python_finger && fromPython.direction === row.python_direction,
    fingers_agree: row.python_finger === fromTask.finger,
    math_ok: sameMath,
  };
});

const dest = new URL("../parity_results.json", import.meta.url);
writeFileSync(dest, `${JSON.stringify(report, null, 2)}\n`);
const disagree = report.filter((row) => !row.fingers_agree);
const mathBad = report.filter((row) => row.math_curl_max_abs_diff > 1e-6);
console.log(`photos ${report.length}`);
console.log(`math mismatches ${mathBad.length}`);
console.log(`finger disagreements ${disagree.length}`);
for (const row of report) {
  const curl = row.curl_max_abs_diff_vs_task_model == null ? "no hand" : row.curl_max_abs_diff_vs_task_model.toFixed(1);
  console.log(
    `${row.letter} ${row.file} python=${row.python_finger || "ok"} task=${row.task_saw_hand ? (row.task_finger || "ok") : "miss"} curlΔ=${curl} agree=${row.fingers_agree}`,
  );
}
