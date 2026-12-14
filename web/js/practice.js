import {
  BONES,
  CHAIN,
  GATE_MESSAGE,
  OK_MESSAGE,
  TIPS,
  WAIT_MESSAGE,
  curlFeatures,
  gateReason,
  hintSentence,
  judge,
} from "./coach.js";

const STORE_KEY = "asl-coach-won";
const SAMPLE_MS = 120;

const say = document.querySelector("#coach-say");
const holdBar = document.querySelector("#hold-bar");
const cameraBtn = document.querySelector("#camera-btn");
const stage = document.querySelector("#stage");
const video = document.querySelector("#video");
const canvas = document.querySelector("#overlay");
const ctx = canvas.getContext("2d");
const chipLetter = document.querySelector("#chip-letter");
const bigLetter = document.querySelector("#big-letter");
const photo = document.querySelector("#photo");
const tiles = document.querySelector("#tiles");
const wonCount = document.querySelector("#won-count");
const camStatus = document.querySelector("#cam-status");
const camLabel = document.querySelector("#cam-label");
const winLayer = document.querySelector("#overlay-win");
const winLetter = document.querySelector("#win-letter");
const winDetail = document.querySelector("#win-detail");
const winCount = document.querySelector("#win-count");
const winNext = document.querySelector("#win-next");
const winAgain = document.querySelector("#win-again");
const winClose = document.querySelector("#win-close");

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const practiced = new Set();
let reference = null;
let landmarker = null;
let stream = null;
let letter = "A";
let buffer = [];
let lostRun = 0;
let lastSample = 0;
let lastVideoTime = -1;
let loopOn = false;
let holdStart = 0;
let holdLatch = false;
let lastSaid = "";
let winOpen = false;
let returnFocus = null;

function loadWon() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    const list = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(list) ? list.filter((item) => typeof item === "string") : []);
  } catch {
    return new Set();
  }
}

function saveWon(won) {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify([...won]));
  } catch {
    /* storage can be blocked */
  }
}

const won = loadWon();

function countEvent(path, title) {
  try {
    if (window.goatcounter && typeof window.goatcounter.count === "function") {
      window.goatcounter.count({ path, title, event: true });
    }
  } catch {
    /* analytics can be blocked */
  }
}

function setMessage(text) {
  if (text === lastSaid) return;
  lastSaid = text;
  say.textContent = text;
}

function nextLetter(current) {
  const order = reference.order;
  const index = order.indexOf(current);
  return order[(index + 1) % order.length];
}

function renderCount() {
  const text = `${won.size} of 24 letters`;
  wonCount.textContent = text;
  winCount.textContent = text;
}

function renderTiles() {
  tiles.replaceChildren();
  for (const name of reference.order) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tile";
    button.textContent = name;
    button.setAttribute("aria-label", `Practice letter ${name}`);
    if (name === letter) button.classList.add("selected");
    if (won.has(name)) {
      button.classList.add("done");
      const mark = document.createElement("span");
      mark.className = "check";
      mark.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#1E1B3A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"></path></svg>';
      button.append(mark);
    }
    button.addEventListener("click", () => selectLetter(name));
    tiles.append(button);
  }
}

let letterPhotos = null;

function letterPhotosPresent() {
  if (!letterPhotos) {
    const url = new URL("../assets/letters/A.jpg", import.meta.url);
    letterPhotos = fetch(url, { method: "HEAD" }).then(
      (response) => response.ok,
      () => false
    );
  }
  return letterPhotos;
}

function showPhoto(name) {
  photo.classList.remove("has-photo");
  photo.textContent = "Reference photo of the sign";
  letterPhotosPresent().then((present) => {
    if (!present || name !== letter) return;
    const img = new Image();
    img.alt = `Reference photo of the sign ${name}`;
    img.onload = () => {
      if (name !== letter) return;
      photo.classList.add("has-photo");
      photo.replaceChildren(img);
    };
    img.src = new URL(`../assets/letters/${name}.jpg`, import.meta.url).href;
  });
}

function selectLetter(name) {
  if (!reference.letters[name]) return;
  if (name === letter && tiles.childElementCount) return;
  letter = name;
  buffer = [];
  lostRun = 0;
  holdStart = 0;
  holdLatch = false;
  holdBar.style.width = "0%";
  chipLetter.textContent = name;
  bigLetter.textContent = name;
  renderTiles();
  showPhoto(name);
  if (!practiced.has(name)) {
    practiced.add(name);
    countEvent(`letter-practiced-${name}`, `Practiced ${name}`);
  }
}

function cameraMessage(error) {
  const name = error && error.name;
  if (name === "NotAllowedError" || name === "SecurityError") return "Allow the camera to start.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No camera was found.";
  if (name === "NotReadableError" || name === "AbortError") return "The camera is busy in another app.";
  return "The camera could not start.";
}

function resizeCanvas() {
  const rect = stage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
}

function drawHand(points, finger) {
  resizeCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!points || !video.videoWidth) return;
  const scale = Math.max(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
  const ox = (canvas.width - video.videoWidth * scale) / 2;
  const oy = (canvas.height - video.videoHeight * scale) / 2;
  const mapped = points.map((point) => [ox + point[0] * scale, oy + point[1] * scale]);
  const flagged = finger ? new Set(CHAIN[finger]) : new Set();
  const width = Math.max(3, (canvas.width / 640) * 5);
  for (const [a, b] of BONES) {
    const coral = flagged.has(a) && flagged.has(b);
    ctx.beginPath();
    ctx.moveTo(mapped[a][0], mapped[a][1]);
    ctx.lineTo(mapped[b][0], mapped[b][1]);
    ctx.strokeStyle = coral ? "#FF6B57" : "#FFFFFF";
    ctx.lineWidth = coral ? width * 1.4 : width;
    ctx.lineCap = "round";
    ctx.stroke();
  }
  mapped.forEach((point, index) => {
    const coral = flagged.has(index);
    ctx.beginPath();
    ctx.arc(point[0], point[1], coral ? width * 1.5 : width * 1.15, 0, Math.PI * 2);
    ctx.fillStyle = coral ? "#FF6B57" : "#FFFFFF";
    ctx.fill();
    ctx.lineWidth = Math.max(2, width * 0.6);
    ctx.strokeStyle = "#1E1B3A";
    ctx.stroke();
  });
  if (finger && !reduceMotion) {
    const tip = mapped[TIPS[finger]];
    const pulse = 14 + 16 * (0.5 + 0.5 * Math.sin(performance.now() / 250));
    ctx.beginPath();
    ctx.arc(tip[0], tip[1], (canvas.width / 640) * pulse, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255,107,87,0.85)";
    ctx.lineWidth = Math.max(2, width * 0.8);
    ctx.stroke();
  }
}

function landmarksOf(result, width, height) {
  const hands = result && result.landmarks;
  if (!hands || !hands.length) return null;
  const raw = hands[0];
  const points = raw.map((point) => [point.x * width, point.y * height, point.z * width]);
  let score = 0;
  const handed = result.handednesses && result.handednesses[0] && result.handednesses[0][0];
  if (handed && typeof handed.score === "number") score = handed.score;
  return { points, score };
}

function finishHold(seconds) {
  const already = won.has(letter);
  won.add(letter);
  saveWon(won);
  renderCount();
  renderTiles();
  if (!already) countEvent(`letter-won-${letter}`, `Won ${letter}`);
  const held = (seconds / 1000).toFixed(1);
  winLetter.textContent = letter;
  winDetail.textContent = `You held ${letter} steady for ${held} seconds. That is letter number ${won.size}.`;
  const upcoming = nextLetter(letter);
  winNext.textContent = `Next letter: ${upcoming}`;
  winAgain.textContent = `Try ${letter} again`;
  openWin();
}

function openWin() {
  if (winOpen) return;
  winOpen = true;
  returnFocus = document.activeElement;
  document.querySelector("main").inert = true;
  winLayer.classList.add("open");
  winClose.focus();
}

function closeWin(restore = true) {
  if (!winOpen) return;
  winOpen = false;
  winLayer.classList.remove("open");
  document.querySelector("main").inert = false;
  holdStart = 0;
  holdLatch = true;
  holdBar.style.width = "0%";
  if (restore && returnFocus && typeof returnFocus.focus === "function") returnFocus.focus();
}

function focusables() {
  return [...winLayer.querySelectorAll("button")];
}

function onStep(now) {
  if (!loopOn || !landmarker || !video.videoWidth) return;
  if (video.currentTime === lastVideoTime) return;
  if (now - lastSample < SAMPLE_MS) return;
  lastSample = now;
  lastVideoTime = video.currentTime;
  let result;
  try {
    result = landmarker.detectForVideo(video, now);
  } catch (error) {
    console.error(error);
    return;
  }
  const width = video.videoWidth;
  const height = video.videoHeight;
  const found = landmarksOf(result, width, height);
  const xy = found ? found.points.map((point) => [point[0], point[1]]) : null;
  const reason = gateReason(xy, found ? found.score : 0, width, height, reference.policy);
  camStatus.classList.add("on");
  if (reason) {
    lostRun += 1;
    if (lostRun >= 4) buffer = [];
    holdStart = 0;
    holdLatch = false;
    holdBar.style.width = "0%";
    camStatus.classList.remove("seen");
    camLabel.textContent = "Looking for your hand";
    setMessage(GATE_MESSAGE);
    drawHand(null, null);
    return;
  }
  lostRun = 0;
  camStatus.classList.add("seen");
  camLabel.textContent = "Camera on. I can see your hand";
  buffer.push(curlFeatures(found.points));
  const keep = reference.policy.buffer | 0;
  if (buffer.length > keep) buffer = buffer.slice(-keep);
  const verdict = judge(buffer, reference.letters[letter], reference.policy);
  const finger = verdict.state === "hint" ? verdict.hint.finger : null;
  drawHand(found.points, finger);
  if (verdict.state === "hint") {
    holdStart = 0;
    holdLatch = false;
    holdBar.style.width = "0%";
    setMessage(hintSentence(verdict.hint, reference.hints));
    return;
  }
  if (verdict.state === "wait") {
    holdStart = 0;
    holdLatch = false;
    holdBar.style.width = "0%";
    setMessage(WAIT_MESSAGE);
    return;
  }
  if (!holdStart) holdStart = now;
  const elapsed = now - holdStart;
  holdBar.style.width = `${Math.min(100, (elapsed / reference.hold_ms) * 100)}%`;
  setMessage(OK_MESSAGE);
  if (elapsed >= reference.hold_ms && !holdLatch && !winOpen) {
    holdLatch = true;
    finishHold(elapsed);
  }
}

function frame(now) {
  if (loopOn) {
    onStep(now);
    if (stream) requestAnimationFrame(frame);
  }
}

async function startCamera() {
  setMessage("Loading the coach...");
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
  });
  video.srcObject = stream;
  await video.play();
  stage.classList.add("live");
  loopOn = true;
  lastSample = 0;
  buffer = [];
  lostRun = 0;
  holdStart = 0;
  cameraBtn.classList.add("coral");
  cameraBtn.innerHTML = '<span style="width:14px;height:14px;border-radius:3px;background:#1E1B3A;display:inline-block"></span> Stop camera';
  countEvent("camera-started", "Camera started");
  requestAnimationFrame(frame);
}

function stopCamera() {
  loopOn = false;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  stage.classList.remove("live");
  camStatus.classList.remove("on", "seen");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  buffer = [];
  holdStart = 0;
  holdBar.style.width = "0%";
  cameraBtn.classList.remove("coral");
  cameraBtn.textContent = "Start camera";
  setMessage("Start the camera, then hold the sign.");
}

cameraBtn.addEventListener("click", async () => {
  if (stream) {
    stopCamera();
    return;
  }
  cameraBtn.disabled = true;
  try {
    await startCamera();
  } catch (error) {
    setMessage(cameraMessage(error));
  } finally {
    cameraBtn.disabled = false;
  }
});

winClose.addEventListener("click", closeWin);
winAgain.addEventListener("click", () => {
  closeWin();
  buffer = [];
  holdStart = 0;
  holdLatch = false;
  holdBar.style.width = "0%";
});
winNext.addEventListener("click", () => {
  const upcoming = nextLetter(letter);
  closeWin(false);
  selectLetter(upcoming);
  cameraBtn.focus();
});

winLayer.addEventListener("keydown", (event) => {
  if (!winOpen) return;
  if (event.key === "Escape") {
    event.preventDefault();
    closeWin();
    return;
  }
  if (event.key !== "Tab") return;
  const items = focusables();
  if (!items.length) return;
  const first = items[0];
  const last = items[items.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
});

window.addEventListener("resize", resizeCanvas);

const dataUrl = new URL("../data/reference.json", import.meta.url);
const pack = await fetch(dataUrl).then((response) => {
  if (!response.ok) throw new Error("missing reference");
  return response.json();
});
reference = pack;
selectLetter(reference.order[0]);
renderCount();

try {
  const vision = await import("../vendor/mediapipe/vision_bundle.mjs");
  const wasm = new URL("../vendor/mediapipe/wasm", import.meta.url).href;
  const files = await vision.FilesetResolver.forVisionTasks(wasm);
  const model = new URL("../vendor/mediapipe/hand_landmarker.task", import.meta.url).href;
  const options = {
    baseOptions: { modelAssetPath: model, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    landmarker = await vision.HandLandmarker.createFromOptions(files, options);
  } catch {
    options.baseOptions.delegate = "CPU";
    landmarker = await vision.HandLandmarker.createFromOptions(files, options);
  }
  cameraBtn.disabled = false;
  setMessage("Start the camera, then hold the sign.");
} catch (error) {
  console.error(error);
  setMessage("The coach could not load. Refresh the page.");
}
