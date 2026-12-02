// =========================================================
// BalanceStep live posture check (markerless motion capture)
//
// How it works:
// 1. The camera video plays on the page.
// 2. Google's MediaPipe Pose model finds 33 body points in every frame.
//    It runs inside the browser, so the video is never uploaded.
// 3. We draw red dots and blue lines on the body (like Zo's mock-ups).
// 4. We turn the dots into posture measurements (angles and offsets).
// 5. "Freeze snapshot" averages about 1 second of measurements and
//    lets you save ONLY the numbers, after the consent box is ticked.
// =========================================================

import {
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

const SAVE_KEY = "balancestep-posture";
const PROFILE_KEY = "balancestep-profile";

// Colours that match Zo's drawings
const DOT_COLOUR = "#e53935";   // red dots
const LINE_COLOUR = "#4fc3f7";  // light blue lines
const GOOD_SEEN = 0.5;          // how sure the model must be that a point is visible

// MediaPipe's numbers for each body point
const P = {
  nose: 0, leftEar: 7, rightEar: 8,
  leftShoulder: 11, rightShoulder: 12, leftElbow: 13, rightElbow: 14,
  leftWrist: 15, rightWrist: 16, leftHip: 23, rightHip: 24,
  leftKnee: 25, rightKnee: 26, leftAnkle: 27, rightAnkle: 28,
};

// ---------- Page parts ----------
const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const stage = $("stage");

let landmarker = null;
let stream = null;
let facing = "user";        // "user" = front camera, "environment" = back camera
let running = false;
let frozen = false;
let lastVideoTime = -1;
let lastPanelUpdate = 0;
let collecting = null;      // list of measurements while taking a snapshot
let snapshot = null;        // the frozen, averaged result

// ---------- Small maths helpers ----------

// Turn a model point (0..1) into a pixel point
function px(lm) {
  return { x: lm.x * canvas.width, y: lm.y * canvas.height, seen: lm.visibility ?? 1 };
}

function mid(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, seen: Math.min(a.seen, b.seen) };
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Angle of the line a->b away from flat (horizontal), in degrees, 0..90
function tiltFromFlat(a, b) {
  const deg = Math.abs(Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI);
  return Math.min(deg, 180 - deg);
}

// Angle of the line from `low` up to `high`, away from straight up, in degrees
function tiltFromVertical(low, high) {
  return Math.abs(Math.atan2(high.x - low.x, low.y - high.y) * 180 / Math.PI);
}

const round1 = (n) => Math.round(n * 10) / 10;

// ---------- Which body points to use ----------

function frontPoints(lms) {
  const p = {};
  for (const name of Object.keys(P)) p[name] = px(lms[P[name]]);
  p.shoulderMid = mid(p.leftShoulder, p.rightShoulder);
  p.pelvis = mid(p.leftHip, p.rightHip);
  // "Neck" sits a little above the middle of the shoulders
  p.neck = { x: p.shoulderMid.x, y: p.shoulderMid.y - 0.12 * distance(p.shoulderMid, p.pelvis), seen: p.shoulderMid.seen };
  p.chest = mid(p.neck, p.pelvis);
  return p;
}

// For the side view, use whichever side of the body faces the camera
function sidePoints(lms) {
  const left = ["leftEar", "leftShoulder", "leftHip", "leftKnee", "leftAnkle"];
  const right = ["rightEar", "rightShoulder", "rightHip", "rightKnee", "rightAnkle"];
  const score = (names) => names.reduce((sum, n) => sum + (lms[P[n]].visibility ?? 1), 0);
  const names = score(left) >= score(right) ? left : right;
  const [ear, shoulder, hip, knee, ankle] = names.map((n) => px(lms[P[n]]));
  const nose = px(lms[P.nose]);
  // Which way is the person facing? (+1 = towards the right of the picture)
  const forward = nose.x >= ear.x ? 1 : -1;
  return { ear, shoulder, hip, knee, ankle, nose, forward };
}

// ---------- Turning points into measurements ----------

function measureFront(p) {
  const needed = [p.leftShoulder, p.rightShoulder, p.leftHip, p.rightHip, p.nose];
  if (needed.some((pt) => pt.seen < GOOD_SEEN)) return null;
  const shoulderWidth = distance(p.leftShoulder, p.rightShoulder);
  return {
    shoulderTilt: tiltFromFlat(p.leftShoulder, p.rightShoulder),
    hipTilt: tiltFromFlat(p.leftHip, p.rightHip),
    trunkLean: tiltFromVertical(p.pelvis, p.shoulderMid),
    headOffset: (Math.abs(p.nose.x - p.shoulderMid.x) / shoulderWidth) * 100,
  };
}

function measureSide(s) {
  const needed = [s.ear, s.shoulder, s.hip, s.ankle];
  if (needed.some((pt) => pt.seen < GOOD_SEEN)) return null;
  const height = Math.abs(s.ankle.y - s.ear.y);
  // How far forward of the ankle line a point sits, as % of ear-to-ankle height
  const offset = (pt) => ((pt.x - s.ankle.x) * s.forward / height) * 100;
  return {
    forwardHead: tiltFromVertical(s.shoulder, s.ear),
    shoulderOffset: Math.abs(offset(s.shoulder)),
    hipOffset: Math.abs(offset(s.hip)),
  };
}

// Names, units and threshold boxes for every measurement
const MEASURES = {
  shoulderTilt:   { label: "Shoulder tilt",              unit: "°" },
  hipTilt:        { label: "Hip tilt",                   unit: "°" },
  trunkLean:      { label: "Body side lean",             unit: "°" },
  headOffset:     { label: "Head off-centre",            unit: "%" },
  forwardHead:    { label: "Forward head",               unit: "°" },
  shoulderOffset: { label: "Shoulder off the line",      unit: "%" },
  hipOffset:      { label: "Hip off the line",           unit: "%" },
};

function threshold(key) {
  return Number($("t-" + key).value);
}

function judge(measurements) {
  const rows = Object.entries(measurements).map(([key, value]) => ({
    key,
    value: round1(value),
    limit: threshold(key),
    flagged: value > threshold(key),
  }));
  const flags = rows.filter((r) => r.flagged).length;
  return { rows, flags, suggest: flags >= threshold("flagsNeeded") };
}

// ---------- Drawing the dots and lines ----------

function line(a, b, dashed = false) {
  ctx.beginPath();
  ctx.setLineDash(dashed ? [10, 14] : []);
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
}

function dot(p, r) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
  ctx.fill();
}

function drawFront(p) {
  const size = canvas.width / 60;
  ctx.lineWidth = size * 0.8;
  ctx.lineCap = "round";
  ctx.strokeStyle = LINE_COLOUR;
  line(p.leftShoulder, p.neck); line(p.rightShoulder, p.neck);
  line(p.neck, p.chest); line(p.chest, p.pelvis);
  line(p.leftShoulder, p.leftElbow); line(p.leftElbow, p.leftWrist);
  line(p.rightShoulder, p.rightElbow); line(p.rightElbow, p.rightWrist);
  line(p.pelvis, p.leftKnee); line(p.pelvis, p.rightKnee);
  line(p.leftKnee, p.leftAnkle); line(p.rightKnee, p.rightAnkle);
  ctx.fillStyle = DOT_COLOUR;
  [p.neck, p.leftShoulder, p.rightShoulder, p.chest, p.pelvis,
   p.leftElbow, p.rightElbow, p.leftWrist, p.rightWrist,
   p.leftKnee, p.rightKnee, p.leftAnkle, p.rightAnkle]
    .filter((pt) => pt.seen >= GOOD_SEEN)
    .forEach((pt) => dot(pt, size));
}

function drawSide(s) {
  const size = canvas.width / 60;
  // Red dotted "plumb line": straight up from the ankle
  ctx.strokeStyle = DOT_COLOUR;
  ctx.lineWidth = size * 0.6;
  line({ x: s.ankle.x, y: canvas.height }, { x: s.ankle.x, y: 0 }, true);
  // Blue body line: ear -> shoulder -> hip -> knee -> ankle
  ctx.strokeStyle = LINE_COLOUR;
  ctx.lineWidth = size * 0.8;
  ctx.lineCap = "round";
  line(s.ear, s.shoulder); line(s.shoulder, s.hip); line(s.hip, s.knee); line(s.knee, s.ankle);
  // Circle around the head
  ctx.beginPath();
  ctx.arc(s.ear.x, s.ear.y, distance(s.ear, s.nose) * 1.6, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = DOT_COLOUR;
  [s.ear, s.shoulder, s.hip, s.knee, s.ankle]
    .filter((pt) => pt.seen >= GOOD_SEEN)
    .forEach((pt) => dot(pt, size));
}

// ---------- Showing results on the page ----------

function view() {
  return document.querySelector('input[name="view"]:checked').value;
}

function showResult(measurements, isSnapshot) {
  $("result-empty").hidden = Boolean(measurements);
  $("result").hidden = !measurements;
  if (!measurements) return;

  const verdict = judge(measurements);
  $("measure-rows").innerHTML = "";
  for (const r of verdict.rows) {
    const tr = document.createElement("tr");
    const m = MEASURES[r.key];
    [m.label, `${r.value}${m.unit}`, `${r.limit}${m.unit}`].forEach((text) => {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    });
    const status = document.createElement("td");
    status.textContent = r.flagged ? "Above" : "OK";
    status.className = r.flagged ? "flag" : "ok";
    tr.append(status);
    $("measure-rows").append(tr);
  }

  const headline = $("result-headline");
  headline.textContent = verdict.suggest
    ? `${verdict.flags} flag(s): could be invited to a BalanceStep trial`
    : `${verdict.flags} flag(s): no trial suggested at these thresholds`;
  headline.classList.toggle("is-flagged", verdict.suggest);
  $("result-title").textContent = isSnapshot ? "Snapshot result" : "Live measurements";
}

function setStatus(text) {
  $("camera-status").textContent = text;
}

// ---------- The main loop: runs for every video frame ----------

function loop() {
  if (!running) return;
  if (!frozen && video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, performance.now());
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const lms = result.landmarks && result.landmarks[0];
    let measurements = null;
    if (lms) {
      if (view() === "front") {
        const p = frontPoints(lms);
        drawFront(p);
        measurements = measureFront(p);
      } else {
        const s = sidePoints(lms);
        drawSide(s);
        measurements = measureSide(s);
      }
    }

    if (!lms) setStatus("No person found. Step back so your whole body is in the picture.");
    else if (!measurements) setStatus("Partly visible. Make sure head, shoulders, hips and feet are all in view.");
    else setStatus("Tracking.");

    // While taking a snapshot, collect about 30 frames (around 1 second)
    if (collecting && measurements) {
      collecting.push(measurements);
      if (collecting.length >= 30) finishSnapshot();
    }

    // Update the numbers 4 times a second so they are readable
    if (!collecting && !frozen && performance.now() - lastPanelUpdate > 250) {
      lastPanelUpdate = performance.now();
      showResult(measurements, false);
    }
  }
  requestAnimationFrame(loop);
}

// ---------- Snapshot ("freeze") ----------

function startSnapshot() {
  let count = 3;
  const box = $("countdown");
  box.hidden = false;
  box.textContent = count;
  $("snap-button").disabled = true;
  const timer = setInterval(() => {
    count -= 1;
    if (count > 0) {
      box.textContent = count;
    } else {
      clearInterval(timer);
      box.hidden = true;
      collecting = [];
      setStatus("Hold still, measuring...");
    }
  }, 1000);
}

function finishSnapshot() {
  // Average every measurement over the collected frames
  const average = {};
  for (const key of Object.keys(collecting[0])) {
    average[key] = collecting.reduce((sum, m) => sum + m[key], 0) / collecting.length;
  }
  collecting = null;
  frozen = true;
  video.pause();
  snapshot = { view: view(), measurements: average };
  showResult(average, true);
  $("save-area").hidden = false;
  $("save-message").textContent = "";
  setStatus("Snapshot frozen. Save the numbers, or go back to live.");
}

function backToLive() {
  frozen = false;
  snapshot = null;
  $("save-area").hidden = true;
  $("snap-button").disabled = false;
  video.play();
}

// ---------- Camera on / off / switch ----------

async function loadModel() {
  setStatus("Loading the body-tracking model (first time can take a few seconds)...");
  const files = await FilesetResolver.forVisionTasks(WASM_URL);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numPoses: 1,
  });
  try {
    return await PoseLandmarker.createFromOptions(files, options("GPU"));
  } catch (error) {
    // Some devices can't use the graphics chip, so fall back to the processor
    return await PoseLandmarker.createFromOptions(files, options("CPU"));
  }
}

async function startCamera() {
  if (!window.isSecureContext || !navigator.mediaDevices) {
    setStatus("The camera only works on an https:// page or localhost. See the steps Claude sent.");
    return;
  }
  try {
    if (!landmarker) landmarker = await loadModel();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 720 }, height: { ideal: 960 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    stage.classList.toggle("mirrored", facing === "user");
    $("stage-placeholder").hidden = true;
    $("camera-button").textContent = "Turn off camera";
    $("switch-button").disabled = false;
    $("snap-button").disabled = false;
    running = true;
    frozen = false;
    requestAnimationFrame(loop);
  } catch (error) {
    setStatus("Could not start the camera: " + error.message + ". Check that camera permission is allowed.");
  }
}

function stopCamera() {
  running = false;
  collecting = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("stage-placeholder").hidden = false;
  $("camera-button").textContent = "Turn on camera";
  $("switch-button").disabled = true;
  $("snap-button").disabled = true;
  $("save-area").hidden = true;
  showResult(null);
  setStatus("Camera is off.");
}

$("camera-button").addEventListener("click", () => (running ? stopCamera() : startCamera()));
$("switch-button").addEventListener("click", async () => {
  facing = facing === "user" ? "environment" : "user";
  stopCamera();
  await startCamera();
});
$("snap-button").addEventListener("click", startSnapshot);
$("retake-button").addEventListener("click", backToLive);

// ---------- Saving numbers (never pictures) ----------

function loadSaved() {
  try { return JSON.parse(localStorage.getItem(SAVE_KEY)) || []; } catch (e) { return []; }
}

function storeSaved(list) {
  try { localStorage.setItem(SAVE_KEY, JSON.stringify(list)); return true; } catch (e) { return false; }
}

function measurementText(m) {
  return Object.entries(m)
    .map(([k, v]) => `${MEASURES[k].label} ${round1(v)}${MEASURES[k].unit}`)
    .join(", ");
}

function renderSaved() {
  const list = loadSaved();
  const body = $("saved-rows");
  body.innerHTML = "";
  for (const r of list) {
    const tr = document.createElement("tr");
    [r.code, r.date, r.view, measurementText(r.measurements), r.flags, r.suggest ? "Yes" : "No"]
      .forEach((text) => {
        const td = document.createElement("td");
        td.textContent = text;
        tr.append(td);
      });
    body.append(tr);
  }
  $("saved-empty").hidden = list.length > 0;
}

$("save-button").addEventListener("click", () => {
  const code = $("participant").value.trim();
  const msg = $("save-message");
  msg.classList.add("is-error");
  if (!snapshot) { msg.textContent = "Take a snapshot first."; return; }
  if (!code) { msg.textContent = "Please enter a participant code (like P3), not a name."; return; }
  if (!$("consent").checked) { msg.textContent = "Please tick the consent box before saving."; return; }

  const verdict = judge(snapshot.measurements);
  const list = loadSaved();
  list.push({
    code,
    date: new Date().toLocaleString(),
    view: snapshot.view,
    measurements: snapshot.measurements,
    thresholds: Object.fromEntries(verdict.rows.map((r) => [r.key, r.limit])),
    flags: verdict.flags,
    suggest: verdict.suggest,
  });
  if (storeSaved(list)) {
    msg.classList.remove("is-error");
    msg.textContent = "Saved (numbers only, on this device).";
    renderSaved();
  } else {
    msg.textContent = "This browser blocked saving (private browsing?).";
  }
});

$("export-button").addEventListener("click", () => {
  const list = loadSaved();
  const keys = Object.keys(MEASURES);
  const header = ["code", "date", "view", ...keys, "flags", "suggestTrial"];
  const rows = list.map((r) => [
    r.code, r.date, r.view,
    ...keys.map((k) => (r.measurements[k] === undefined ? "" : round1(r.measurements[k]))),
    r.flags, r.suggest ? "yes" : "no",
  ]);
  const csv = [header, ...rows]
    .map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(","))
    .join("\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.download = "balancestep-posture.csv";
  link.click();
});

$("clear-saved-button").addEventListener("click", () => {
  if (!window.confirm("Delete all saved posture results on this device?")) return;
  storeSaved([]);
  renderSaved();
});

// Fill in the participant code from the Setup page, if there is one
try {
  const profile = JSON.parse(localStorage.getItem(PROFILE_KEY));
  if (profile && profile.nickname) $("participant").value = profile.nickname;
} catch (e) { /* no profile yet */ }

renderSaved();
