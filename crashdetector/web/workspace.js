"use strict";

const el = id => document.getElementById(id);
const player = el("player");
const run = el("run");
let current = null;
let running = false;

function clock(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const value = Math.floor(seconds);
  return Math.floor(value / 60) + ":" + String(value % 60).padStart(2, "0");
}

function notice(message = "") {
  el("notice").textContent = message;
  el("notice").hidden = !message;
}

function playerMessage(message = "") {
  el("player-msg").textContent = message;
  el("player-msg").hidden = !message;
}

function verdict(title, note, state = "") {
  el("verdict").dataset.state = state;
  el("result-title").textContent = title;
  el("result-note").textContent = note;
}

function updateAction() {
  run.disabled = running || !current?.blob || current.tooLong;
  run.querySelector("span").textContent = running ? "Analyzing clip…" : "Run prediction";
}

function selectClip(title, filename, key = null) {
  current?.controller.abort();
  player.pause();
  player.removeAttribute("src");
  player.removeAttribute("poster");
  player.load();
  if (current?.url) URL.revokeObjectURL(current.url);
  current = {key, controller: new AbortController(), blob: null, url: null, converted: false, tooLong: false};
  notice();
  playerMessage("Loading preview…");
  el("source").textContent = key ? "Sample clip" : "Uploaded clip";
  el("clip-title").textContent = title;
  el("clip-file").textContent = filename;
  el("clip-duration").textContent = "—";
  verdict("Awaiting analysis", "Run the model on the selected clip.");
  for (const field of ["score", "threshold", "role"]) el(field).textContent = "—";
  el("fill").style.width = "0";
  el("cutoff").hidden = true;
  for (const button of el("samples").children) {
    const active = button.dataset.key === key;
    button.setAttribute("aria-pressed", String(active));
    button.querySelector("use").setAttribute("href", active ? "#check" : "#arrow");
  }
  updateAction();
  return current;
}

function setVideo(clip, blob) {
  if (clip.url) URL.revokeObjectURL(clip.url);
  clip.url = URL.createObjectURL(blob);
  player.src = clip.url;
  playerMessage();
  updateAction();
}

async function selectSample(sample) {
  const clip = selectClip(sample.title, sample.filename, sample.key);
  player.poster = "/samples/" + sample.key + "/poster";
  try {
    const response = await fetch("/samples/" + sample.key + "/clip", {signal: clip.controller.signal});
    if (!response.ok) throw new Error("The sample could not be opened.");
    const blob = await response.blob();
    if (current !== clip) return;
    clip.blob = blob;
    setVideo(clip, blob);
  } catch (error) {
    if (current === clip) playerMessage(error.message);
  }
}

function selectFile(file) {
  if (!file) return;
  if (!file.size || file.size > 100 * 1024 * 1024) {
    notice("Choose a nonempty video up to 100 MB.");
    return;
  }
  const clip = selectClip(file.name, "Local upload · " + (file.size / 1048576).toFixed(1) + " MB");
  clip.blob = file;
  setVideo(clip, file);
}

async function submitClip(action, clip) {
  const response = await fetch("/api/" + action, {
    method: "POST", headers: {"X-Clip-Upload": "1", "Content-Type": "application/octet-stream"},
    body: clip.blob, signal: clip.controller.signal
  });
  if (!response.ok) {
    const body = await response.json();
    throw new Error(body.error || "The server could not process this clip.");
  }
  return response;
}

player.addEventListener("loadedmetadata", () => {
  if (!current || player.currentSrc !== current.url) return;
  el("clip-duration").textContent = clock(player.duration);
  current.tooLong = Number.isFinite(player.duration) && player.duration > 60.1;
  if (current.tooLong) notice("Choose a clip up to 60 seconds long to run a prediction.");
  updateAction();
});

player.addEventListener("error", async () => {
  const clip = current;
  if (!player.error || !clip?.blob || player.currentSrc !== clip.url) return;
  if (clip.converted) {
    playerMessage("This browser could not play the preview.");
    return;
  }
  clip.converted = true;
  playerMessage("Preparing a compatible preview…");
  try {
    const response = await submitClip("preview", clip);
    const preview = await response.blob();
    if (current !== clip) return;
    setVideo(clip, preview);
    notice("Showing a silent, browser-compatible preview. Analysis uses the original video.");
  } catch (error) {
    if (current === clip) playerMessage(error.message);
  }
});

run.addEventListener("click", async () => {
  const clip = current;
  if (!clip?.blob || running) return;
  running = true;
  updateAction();
  verdict("Analyzing footage", "Scoring the complete clip on this device.", "busy");
  try {
    const response = await submitClip("predict", clip);
    const result = await response.json();
    if (current !== clip) return;
    verdict(result.crash_detected ? "Crash detected" : "No crash detected",
      "Full clip analyzed in " + result.elapsed.toFixed(1) + " seconds.",
      result.crash_detected ? "positive" : "negative");
    el("score").textContent = result.crash_score.toFixed(4);
    el("threshold").textContent = result.threshold.toFixed(6);
    el("fill").style.width = (100 * result.crash_score) + "%";
    el("cutoff").style.left = (100 * result.threshold) + "%";
    el("cutoff").hidden = false;
    const roles = {own: "Camera vehicle", third_party: "Third party", unknown: "Unknown"};
    el("role").textContent = roles[result.involvement] || "Not applicable";
  } catch (error) {
    if (current === clip) verdict("Analysis unavailable", error.message, "error");
  } finally {
    running = false;
    updateAction();
  }
});

el("upload-btn").addEventListener("click", () => el("file").click());
el("file").addEventListener("change", event => {
  selectFile(event.target.files[0]);
  event.target.value = "";
});
const stage = el("stage");
stage.addEventListener("dragover", event => {
  event.preventDefault();
  stage.classList.add("dragging");
});
stage.addEventListener("dragleave", event => {
  if (!stage.contains(event.relatedTarget)) stage.classList.remove("dragging");
});
stage.addEventListener("drop", event => {
  event.preventDefault();
  stage.classList.remove("dragging");
  selectFile(event.dataTransfer.files[0]);
});

async function init() {
  const response = await fetch("/api/workspace");
  if (!response.ok) throw new Error("Could not load the local workspace.");
  const {model, samples} = await response.json();
  el("model").textContent = model;
  el("library-count").textContent = samples.length + " available";
  for (const sample of samples) {
    const button = document.createElement("button");
    button.className = "sample";
    button.dataset.key = sample.key;
    button.setAttribute("aria-pressed", "false");
    button.innerHTML = '<img alt=""><span><strong></strong><small class="mono"></small></span><svg aria-hidden="true"><use href="#arrow"/></svg>';
    button.querySelector("img").src = "/samples/" + sample.key + "/poster";
    button.querySelector("strong").textContent = sample.title;
    button.querySelector("small").textContent = clock(sample.duration) + " · MP4";
    button.addEventListener("click", () => selectSample(sample));
    el("samples").append(button);
  }
  el("samples").parentElement.hidden = !samples.length;
  if (samples.length && !current) await selectSample(samples[0]);
}

init().catch(error => notice(error.message));
