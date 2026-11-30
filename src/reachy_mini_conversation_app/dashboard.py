"""Localhost Person Intelligence Dashboard (Phase 1 + explicit enroll).

Served from the existing 127.0.0.1:8765 preview server. Reuses SDK MJPEG routes;
does not open a second camera reader or run inference. Visible faces stay UNKNOWN
until an authenticated localhost enroll names a track.
"""

from __future__ import annotations

import json
import logging
import os
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from reachy_mini_conversation_app.identity import IdentityStoreError
from reachy_mini_conversation_app.identity_observability import get_observatory

logger = logging.getLogger(__name__)

_SESSION_COOKIE = "reachy_dash_session"
_JSON_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "X-Content-Type-Options": "nosniff",
}


def _dashboard_html(*, camera_host: str) -> bytes:
    html = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Reachy Person Intelligence</title>
<style>
  :root { --bg:#0e1116; --panel:#171b22; --line:#2a3140; --text:#e8ecf1; --muted:#9aa7b8; --accent:#3d9cf0; --ok:#3ecf8e; --warn:#e6b84d; --bad:#e35d6a; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.45 ui-sans-serif, system-ui, sans-serif; background:var(--bg); color:var(--text); }
  header { display:flex; gap:12px; flex-wrap:wrap; align-items:center; padding:10px 14px; border-bottom:1px solid var(--line); background:#0a0d12; }
  header strong { font-size:15px; }
  header .muted { color:var(--muted); }
  header code { background:#11161e; padding:2px 6px; border-radius:4px; }
  nav { display:flex; gap:8px; }
  nav button, .btn { background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:6px 10px; cursor:pointer; }
  nav button.active { border-color:var(--accent); color:#fff; }
  main { display:none; padding:12px; gap:12px; }
  main.active { display:grid; }
  #live.active { grid-template-columns: 1.2fr 1fr; }
  #profiles.active, #timeline.active, #login.active { grid-template-columns: 1fr; }
  @media (max-width: 980px) { #live.active { grid-template-columns: 1fr; } }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px; min-height:0; }
  .card h2 { margin:0 0 8px; font-size:13px; color:var(--muted); font-weight:600; letter-spacing:.02em; text-transform:uppercase; }
  .stage { position:relative; background:#000; border-radius:8px; overflow:hidden; aspect-ratio:16/9; }
  .stage video, .stage canvas { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; display:block; background:transparent; }
  .stage video { background:#000; }
  .stage canvas { pointer-events:none; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color:var(--muted); font-weight:600; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:.04em; }
  .UNKNOWN { background:#2a3140; color:#c9d3e0; }
  .CANDIDATE { background:#3a2f12; color:var(--warn); }
  .CONFIRMED { background:#123526; color:var(--ok); }
  .status { font-size:12px; color:var(--muted); }
  .status.bad { color:var(--bad); }
  .status.warn { color:var(--warn); }
  .status.ok { color:var(--ok); }
  #timeline-list { max-height:70vh; overflow:auto; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; }
  .evt { padding:6px 0; border-bottom:1px solid var(--line); }
  .evt .k { color:var(--accent); }
  input[type=password], input[type=text] { width:min(420px,100%); padding:8px 10px; border-radius:6px; border:1px solid var(--line); background:#0a0d12; color:var(--text); }
  .empty { color:var(--muted); padding:12px 0; }
  .note { color:var(--muted); font-size:12px; margin-top:8px; }
</style>
</head><body>
<header>
  <strong>Reachy Person Intelligence</strong>
  <span class="muted">empty-DB first · no auto-named profiles · explicit enroll only</span>
  <nav>
    <button type="button" data-view="live" class="active">Live</button>
    <button type="button" data-view="profiles">Profiles</button>
    <button type="button" data-view="timeline">Timeline</button>
  </nav>
  <span id="health" class="status">connecting…</span>
  <button type="button" class="btn" id="logout" hidden>Log out</button>
</header>

<main id="login">
  <div class="card">
    <h2>Opening local dashboard…</h2>
    <p class="note">This page is localhost-only. No password — a session cookie is set automatically.</p>
    <p id="login-error" class="status bad"></p>
  </div>
</main>

<main id="live" class="active">
  <div class="card">
    <h2>Live camera (native H.264)</h2>
    <div class="stage">
      <video id="cam" autoplay playsinline muted disablepictureinpicture></video>
      <canvas id="cam-overlay"></canvas>
    </div>
    <p class="note" id="stream-status">Connecting WebRTC…</p>
    <p class="note">Smooth robot H.264 in the browser — YOLO/InsightFace boxes from <code>/overlay.json</code>. Keep only one H.264 tab open (close <a href="/" style="color:var(--accent)">/</a> if this page is live). No SDK <code>get_frame</code> stills.</p>
  </div>
  <div class="card">
    <h2>Tracks &amp; attention</h2>
    <div id="camera-note" class="status"></div>
    <table>
      <thead><tr><th>Track</th><th>Label</th><th>Profile</th><th>Similarity</th><th>Votes</th><th>Markers</th></tr></thead>
      <tbody id="tracks-body"><tr><td colspan="6" class="empty">No tracks yet</td></tr></tbody>
    </table>
    <div id="attention" class="note"></div>
    <div id="doaDiag" class="note" style="margin-top:8px;white-space:pre-wrap"></div>
    <div id="multiparty" class="note" style="margin-top:8px;white-space:pre-wrap"></div>
    <form id="enroll-form" style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;align-items:end">
      <label>Track <input type="text" id="enroll-track" value="1" style="width:64px"/></label>
      <label>Name <input type="text" id="enroll-name" placeholder="display name" autocomplete="off"/></label>
      <button class="btn" type="submit">Enroll name</button>
      <span id="enroll-status" class="status"></span>
    </form>
    <p class="note">Names a currently visible track from its live face crop. Does not invent profiles from empty scenes.</p>
  </div>
</main>

<main id="profiles">
  <div class="card">
    <h2>Saved people</h2>
    <p class="note">Fresh systems show an empty list until someone explicitly enrolls. Visible faces alone never create profiles.</p>
    <table>
      <thead><tr><th>ID</th><th>Name</th><th>Enrollment</th><th>Face</th><th>Voice</th><th>Facts</th><th>Last seen</th></tr></thead>
      <tbody id="profiles-body"><tr><td colspan="7" class="empty">Loading…</td></tr></tbody>
    </table>
  </div>
  <div class="card">
    <h2>Saved facts</h2>
    <table>
      <thead><tr><th>When</th><th>Person</th><th>Fact</th><th>Provenance</th></tr></thead>
      <tbody id="facts-body"><tr><td colspan="4" class="empty">Loading…</td></tr></tbody>
    </table>
  </div>
</main>

<main id="timeline">
  <div class="card">
    <h2>Decision timeline</h2>
    <div id="timeline-list" class="empty">Waiting for events…</div>
  </div>
</main>

<script>
const views = ["login","live","profiles","timeline"];
let afterSeq = 0;
let unlocked = false;

function show(view) {
  for (const id of views) document.getElementById(id).classList.toggle("active", id === view);
  document.querySelectorAll("nav button").forEach(btn => btn.classList.toggle("active", btn.dataset.view === view));
}

document.querySelectorAll("nav button").forEach(btn => btn.addEventListener("click", () => {
  if (!unlocked) { show("login"); return; }
  show(btn.dataset.view);
  if (btn.dataset.view === "profiles") loadProfiles();
}));

async function unlockWithToken(token) {
  const res = await fetch("/api/session/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    document.getElementById("login-error").textContent = data.error || "Login failed";
    return false;
  }
  unlocked = true;
  document.getElementById("logout").hidden = false;
  document.getElementById("login-error").textContent = "";
  show("live");
  tick();
  return true;
}

// Localhost: open a session with no password (optional ?token= still works).
(async () => {
  const q = new URLSearchParams(location.search).get("token");
  if (q) {
    if (await unlockWithToken(q)) return;
  }
  const res = await fetch("/api/session/open", { method: "POST" });
  if (res.ok) {
    unlocked = true;
    document.getElementById("logout").hidden = false;
    show("live");
    tick();
    return;
  }
  const data = await res.json().catch(() => ({}));
  document.getElementById("login-error").textContent = data.error || "Could not open local session";
  show("login");
})();

document.getElementById("enroll-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const status = document.getElementById("enroll-status");
  status.textContent = "saving…";
  status.className = "status";
  const track_id = Number(document.getElementById("enroll-track").value);
  const name = document.getElementById("enroll-name").value.trim();
  const res = await fetch("/api/enroll", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ track_id, name }),
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    status.textContent = payload.error || ("HTTP " + res.status);
    status.className = "status bad";
    return;
  }
  status.textContent = "saved " + esc(payload.display_name) + " → track " + esc(payload.track_id);
  status.className = "status ok";
  tick();
  loadProfiles();
});

document.getElementById("logout").addEventListener("click", async () => {
  await fetch("/api/session/logout", { method: "POST" });
  unlocked = false;
  document.getElementById("logout").hidden = true;
  show("login");
});

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}[c]));
}

function healthClass(status) {
  if (status === "live" || status === "empty_scene") return "ok";
  if (status === "stale" || status === "gap") return "warn";
  return "bad";
}

function fitMetrics(srcW, srcH, viewW, viewH) {
  const fit = Math.min(viewW / srcW, viewH / srcH);
  const drawW = srcW * fit;
  const drawH = srcH * fit;
  return { ox: (viewW - drawW) / 2, oy: (viewH - drawH) / 2, drawW, drawH };
}

function drawCamOverlay(data) {
  const img = document.getElementById("cam");
  const canvas = document.getElementById("cam-overlay");
  if (!img || !canvas) return;
  const ctx = canvas.getContext("2d");
  const r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width));
  const h = Math.max(1, Math.round(r.height));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const srcW = Number(data.width) || img.videoWidth || img.naturalWidth || 1280;
  const srcH = Number(data.height) || img.videoHeight || img.naturalHeight || 720;
  const { ox, oy, drawW, drawH } = fitMetrics(srcW, srcH, canvas.width, canvas.height);
  const sx = drawW / srcW;
  const sy = drawH / srcH;
  ctx.font = "13px sans-serif";
  for (const t of (data.tracks || [])) {
    const box = t.box || [];
    if (box.length < 4) continue;
    const [x, yy, bw, bh] = box;
    const color = t.stale ? "#55f" : (t.gaze ? "#0df" : (t.named ? "#2c2" : "#0af"));
    ctx.strokeStyle = color;
    ctx.lineWidth = t.gaze ? 3 : 2;
    ctx.strokeRect(ox + x * sx, oy + yy * sy, bw * sx, bh * sy);
    const name = t.name || "?";
    const mark = t.markers ? "[" + t.markers + "] " : "";
    const label = mark + (name !== "?" && name !== "Unknown" ? name : ("Person " + t.id));
    ctx.fillStyle = color;
    ctx.fillText(label, ox + x * sx, Math.max(14, oy + yy * sy - 6));
  }
}

async function tick() {
  if (!unlocked) return;
  try {
    const [tracksRes, eventsRes, diagRes, overlayRes] = await Promise.all([
      fetch("/api/tracks", { cache: "no-store" }),
      fetch("/api/identity-events?after=" + afterSeq, { cache: "no-store" }),
      fetch("/api/diagnostics", { cache: "no-store" }),
      fetch("/overlay.json", { cache: "no-store" }),
    ]);
    if (tracksRes.status === 401 || eventsRes.status === 401) {
      unlocked = false;
      show("login");
      return;
    }
    const tracks = await tracksRes.json();
    const events = await eventsRes.json();
    const diag = await diagRes.json();
    renderTracks(tracks);
    renderEvents(events.events || []);
    let overlay = null;
    if (overlayRes.ok) {
      overlay = await overlayRes.json();
      drawCamOverlay(overlay);
      renderDoA(overlay.asd || {});
      renderMultiparty(overlay.multiparty || {});
    }
    const cam = (tracks.camera || diag.camera || {});
    const health = document.getElementById("health");
    health.textContent = `camera=${cam.status || "?"} faces=${cam.visible_faces ?? 0} frame=${cam.frame_id ?? 0}`;
    health.className = "status " + healthClass(cam.status || "");
  } catch (e) {
    document.getElementById("health").textContent = "dashboard poll failed";
    document.getElementById("health").className = "status bad";
  }
  setTimeout(tick, 500);
}

function renderTracks(data) {
  const cam = data.camera || {};
  const note = document.getElementById("camera-note");
  note.textContent = cam.note || "";
  note.className = "status " + healthClass(cam.status || "");
  const body = document.getElementById("tracks-body");
  const rows = data.tracks || [];
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty">${esc(cam.status === "empty_scene" ? "Empty scene — no faces" : "No tracks")}</td></tr>`;
  } else {
    body.innerHTML = rows.map(t => `
      <tr>
        <td>#${esc(t.track_id)}</td>
        <td><span class="pill ${esc(t.label)}">${esc(t.label)}</span></td>
        <td>${t.profile_id != null ? esc(t.profile_id) + " / " + esc(t.display_name || "") : "—"}</td>
        <td>${t.similarity == null ? "—" : Number(t.similarity).toFixed(3) + " <span class='muted'>(cosine)</span>"}</td>
        <td>${esc(t.votes)}${t.vote_name ? " → " + esc(t.vote_name) : ""}</td>
        <td>${esc(t.markers || "")}</td>
      </tr>`).join("");
  }
  const a = data.attention || {};
  document.getElementById("attention").textContent =
    `state=${a.state || "?"} speaker=${a.speaker_id ?? "none"} addressee=${a.addressee_id ?? "none"} gaze=${a.gaze_target_id ?? "none"} attribution=${a.speaker_attribution || "unavailable"} reason=${a.reason || ""}`;
}

function renderDoA(asd) {
  const el = document.getElementById("doaDiag");
  if (!el) return;
  const d = (asd && asd.doa) || {};
  if (!d.status && asd.doa_ok == null) {
    el.textContent = "DoA: waiting for shared observation diagnostics…";
    return;
  }
  const status = d.status || (asd.doa_ok ? "LIVE" : "UNAVAILABLE");
  const fresh = d.fresh_angle_rad;
  const known = d.last_known_angle_rad;
  const fmt = (v) => v == null ? "—" : Number(v).toFixed(3) + " rad";
  el.textContent =
    `DoA status=${status} speech=${d.speech_detected ? "yes" : "no"} frame=${d.coordinate_frame || "robot_head_relative"}\\n`
    + `fresh=${fmt(fresh)} last_known=${fmt(known)} age=${d.observation_age_s ?? "—"}s latency=${d.poll_latency_ms ?? asd.doa_latency_ms ?? "—"}ms\\n`
    + `polls ok/fail/timeout=${d.poll_success_count ?? 0}/${d.poll_failure_count ?? 0}/${d.poll_timeout_count ?? 0}`
    + ` timeout_rate=${d.timeout_rate ?? 0} polling=${!!d.polling} in_flight=${!!d.in_flight}\\n`
    + `last_error=${d.last_error || asd.doa_error || "none"}`;
  el.className = "note " + (status === "LIVE" ? "ok" : (status === "STALE" ? "warn" : "bad"));
}

function renderMultiparty(mp) {
  const el = document.getElementById("multiparty");
  if (!el) return;
  if (!mp || Object.keys(mp).length === 0) {
    el.textContent = "Social Attention: waiting for overlay multiparty dry-run…";
    return;
  }
  const mode = mp.enabled ? (mp.applied ? "ON/applied" : "ON") : "dry-run (flag off)";
  const src = mp.speaker_source === "doa_uncertain" ? "doa_uncertain (not confirmed)" : (mp.speaker_source || "none");
  const rows = (mp.per_person || []).map(p => {
    const tags = [];
    if (p.is_gaze_target) tags.push("GAZE");
    if (p.is_addressee) tags.push("ADDR");
    if (p.is_speaker_claim) tags.push(p.speaker_source === "voice" || p.speaker_source === "verified" ? "SPK" : "DoA?");
    return `#${p.track_id} ${p.identity || "unknown"} age=${p.observation_age_s ?? "?"}s [${tags.join(",")}] eligible=${!!p.eligible}`;
  }).join("\\n");
  const actual = mp.actual_gaze_track_id ?? mp.baseline_preferred;
  const proposed = mp.proposed_gaze_track_id ?? mp.gaze_track_id;
  const metrics = mp.metrics || {};
  const events = (mp.events || []).slice().reverse().slice(0, 8).map(e => {
    const when = e.wall_time ? new Date(e.wall_time * 1000).toLocaleTimeString() : "?";
    return `${when} prop=${e.proposed_gaze_track_id ?? "—"} act=${e.actual_gaze_track_id ?? "—"} why=${e.reason || ""} src=${e.evidence_source || "?"} conf=${e.confidence ?? "?"} dwell=${e.dwell_before_s ?? "—"}`;
  }).join("\\n");
  el.textContent =
    `Social Attention mode=${mode} n=${mp.visible_count ?? 0} state=${mp.attention_state || "?"}\\n`
    + `ACTUAL(motors)=${actual ?? "—"}  PROPOSED(policy)=${proposed ?? "—"}  match=${actual === proposed}\\n`
    + `reason=${mp.reason || ""} suppress=${mp.suppressed_reason || "none"}\\n`
    + `speaker_src=${src} verified=${!!mp.speaker_verified} speaker=${mp.speaker_track_id ?? "—"} addressee=${mp.addressee_track_id ?? "—"}\\n`
    + `switches=${metrics.proposed_switch_count ?? 0} avg_dwell=${metrics.avg_dwell_before_switch_s ?? "—"} latency_ms=${metrics.avg_observation_latency_ms ?? mp.observation_latency_ms ?? "—"}\\n`
    + (mp.social ? (
      `Research shadow: ${mp.social.mode} · ${mp.social.intent} · ${mp.social.motor_status}\\n`
      + `primary=${mp.social.primary ?? "—"} glance=${mp.social.glance ?? "—"} `
      + `dwell=${mp.social.remaining_dwell.toFixed(1)}s reason=${mp.social.reason}\\n`
      + mp.social.people.map(p => `#${p.track_id} ${p.role} · ${p.evidence}`).join("\\n") + "\\n"
    ) : "")
    + (rows || "no people")
    + (events ? ("\\n--- events ---\\n" + events) : "");
}

function renderEvents(events) {
  if (!events.length) return;
  const list = document.getElementById("timeline-list");
  if (list.classList.contains("empty")) { list.classList.remove("empty"); list.innerHTML = ""; }
  for (const e of events) {
    afterSeq = Math.max(afterSeq, e.seq || 0);
    const div = document.createElement("div");
    div.className = "evt";
    const when = new Date((e.wall_time || 0) * 1000).toLocaleTimeString();
    div.innerHTML = `<span class="k">#${esc(e.seq)} ${esc(e.kind)}</span> ${esc(when)} · ${esc(e.reason)}`
      + (e.track_id != null ? ` · track=${esc(e.track_id)}` : "")
      + (e.display_name ? ` · name=${esc(e.display_name)}` : "")
      + (e.similarity != null ? ` · sim=${Number(e.similarity).toFixed(3)}` : "")
      + (e.votes != null ? ` · votes=${esc(e.votes)}` : "");
    list.prepend(div);
  }
}

async function loadProfiles() {
  const [peopleRes, factsRes] = await Promise.all([
    fetch("/api/people", { cache: "no-store" }),
    fetch("/api/facts", { cache: "no-store" }),
  ]);
  if (peopleRes.status === 401) { unlocked = false; show("login"); return; }
  const people = await peopleRes.json();
  const facts = await factsRes.json();
  const pbody = document.getElementById("profiles-body");
  const profiles = people.profiles || [];
  if (!profiles.length) {
    pbody.innerHTML = `<tr><td colspan="7" class="empty">No enrolled people — identity database is empty. Tracks remain UNKNOWN until explicit enrollment.</td></tr>`;
  } else {
    pbody.innerHTML = profiles.map(p => `
      <tr>
        <td>${esc(p.profile_id)}</td>
        <td>${esc(p.display_name)}</td>
        <td>${esc(p.enrollment_status)}</td>
        <td>${esc(p.face_template_count)}</td>
        <td>${p.has_voice_template ? "yes" : "no"}</td>
        <td>${esc(p.fact_count)}</td>
        <td>${p.last_seen_ms ? new Date(p.last_seen_ms).toLocaleString() : "—"}</td>
      </tr>`).join("");
  }
  const fbody = document.getElementById("facts-body");
  const flist = facts.facts || [];
  if (!flist.length) {
    fbody.innerHTML = `<tr><td colspan="4" class="empty">No saved facts</td></tr>`;
  } else {
    fbody.innerHTML = flist.map(f => `
      <tr>
        <td>${new Date(f.created_at_ms).toLocaleString()}</td>
        <td>${esc(f.display_name)}</td>
        <td>${esc(f.text)}</td>
        <td>${esc(f.provenance)}</td>
      </tr>`).join("");
  }
}

// Probe existing session cookie
fetch("/api/diagnostics", { cache: "no-store" }).then(async res => {
  if (res.ok) { unlocked = true; document.getElementById("logout").hidden = false; show("live"); tick(); }
}).catch(() => {});
</script>
<script type="module">

// Native H.264 — same path as / preview. No JPEG stills / get_frame conversion.
import GstWebRTCAPI from "/static/gstwebrtc-api.esm.js";
const CAMERA_HOST = __REACHY_CAMERA_HOST__;
(function startH264() {
  const video = document.getElementById("cam");
  const note = document.getElementById("stream-status");
  if (!video) return;
  const setNote = (t, ok=true) => { if (note) { note.textContent = t; note.className = "note" + (ok ? "" : " status bad"); } };
  let session = null;
  let visionBusy = false;
  let lastVisionPost = 0;
  let visionPumpStarted = false;
  const grabCanvas = document.createElement("canvas");
  function tuneLowLatency(sess) {
    try {
      const pc = sess?.peerConnection || sess?._peerConnection;
      if (!pc) return;
      for (const r of pc.getReceivers()) {
        if (r.track?.kind === "video" && "jitterBufferTarget" in r) r.jitterBufferTarget = 0;
      }
    } catch (_) {}
  }
  async function postVisionFrame() {
    if (visionBusy || !video.videoWidth || video.readyState < 2) return;
    const now = performance.now();
    if (now - lastVisionPost < 200) return;
    visionBusy = true;
    lastVisionPost = now;
    try {
      const w = video.videoWidth, h = video.videoHeight;
      if (grabCanvas.width !== w || grabCanvas.height !== h) { grabCanvas.width = w; grabCanvas.height = h; }
      grabCanvas.getContext("2d", { willReadFrequently: true }).drawImage(video, 0, 0, w, h);
      const blob = await new Promise((resolve) => grabCanvas.toBlob(resolve, "image/jpeg", 0.6));
      if (!blob) return;
      await fetch("/vision_frame", { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob, cache: "no-store" });
    } catch (_) {
    } finally { visionBusy = false; }
  }
  function startVisionPump() {
    if (visionPumpStarted) return;
    visionPumpStarted = true;
    setInterval(() => { postVisionFrame(); }, 200);
  }
  function attachProducer(api, producer) {
    if (session) return;
    setNote("negotiating camera…");
    session = api.createConsumerSessionWithOfferOptions(producer.id, {
      offerToReceiveAudio: false,
      offerToReceiveVideo: true,
    });
    session.addEventListener("error", (ev) => setNote("WebRTC error: " + (ev.message || ev.type), false));
    session.addEventListener("closed", () => {
      session = null; video.srcObject = null; setNote("stream closed — reconnecting…", false);
      setTimeout(() => { for (const p of api.getAvailableProducers()) attachProducer(api, p); }, 500);
    });
    session.addEventListener("streamsChanged", () => {
      const streams = session.streams;
      if (!streams.length) return;
      const vtracks = streams[0].getVideoTracks();
      for (const t of vtracks) { try { t.contentHint = "motion"; } catch (_) {} }
      video.srcObject = new MediaStream(vtracks);
      tuneLowLatency(session);
      video.play().catch(() => {});
      setNote("H.264 live (" + (video.videoWidth || "?") + "x" + (video.videoHeight || "?") + ") · CV @5Hz — close other preview tabs");
      startVisionPump();
    });
    session.connect();
  }
  const api = new GstWebRTCAPI({
    signalingServerUrl: "ws://" + CAMERA_HOST + ":8443",
    meta: { name: "reachy-dashboard" },
    webrtcConfig: { iceTransportPolicy: "all", bundlePolicy: "max-bundle" },
  });
  api.registerConnectionListener({
    connected(id) { setNote("signaling ok — waiting for robot camera…"); },
    disconnected() { setNote("signaling disconnected", false); session = null; },
  });
  api.registerPeerListener({ producerAdded(producer) { attachProducer(api, producer); } });
  for (const producer of api.getAvailableProducers()) attachProducer(api, producer);
})();

</script>
</body></html>
"""
    return (
        html.replace("__REACHY_CAMERA_HOST__", json.dumps(camera_host))
        .encode("utf-8")
    )



class DashboardRouter:
    """Delegate for preview-server GET/POST paths under /dashboard and /api/*."""

    def __init__(
        self,
        *,
        identity_store_provider: Callable[[], Any] | None = None,
        people_provider: Callable[[], Any] | None = None,
        camera_host: str | None = None,
    ) -> None:
        self._identity_store_provider = identity_store_provider
        self._people_provider = people_provider
        host = (camera_host or os.environ.get("REACHY_MINI_CAMERA_HOST", "") or "192.168.1.141").strip()
        self._camera_host = host or "192.168.1.141"

    def handles(self, path: str) -> bool:
        return path == "/dashboard" or path.startswith("/api/")

    def handle(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urlparse(handler.path)
        path = parsed.path
        if not self._localhost_ok(handler):
            self._json(handler, 403, {"error": "localhost_only"})
            return
        if not self._host_ok(handler):
            self._json(handler, 403, {"error": "invalid_host"})
            return
        method = handler.command.upper()
        if method == "POST" and path == "/api/session/login":
            self._login(handler)
            return
        if method == "POST" and path == "/api/session/open":
            self._open_local_session(handler)
            return
        if method == "POST" and path == "/api/session/logout":
            self._logout(handler)
            return
        if method == "POST" and path == "/api/enroll":
            if not get_observatory().authorized(self._session(handler)):
                self._json(handler, 401, {"error": "unauthorized"})
                return
            self._enroll(handler)
            return
        if method != "GET":
            handler.send_error(405)
            return
        if path == "/dashboard":
            # Auto-issue a localhost session cookie so /dashboard needs no password.
            session = self._session(handler)
            obs = get_observatory()
            set_cookie = None
            if not obs.authorized(session):
                set_cookie = obs.open_session()
            self._html(
                handler,
                _dashboard_html(camera_host=self._camera_host),
                session_cookie=set_cookie,
            )
            return
        if path == "/api/session/status":
            obs = get_observatory()
            self._json(handler, 200, {"authorized": obs.authorized(self._session(handler))})
            return
        if not get_observatory().authorized(self._session(handler)):
            self._json(handler, 401, {"error": "unauthorized"})
            return
        if path == "/api/tracks":
            self._json(handler, 200, get_observatory().tracks_payload())
            return
        if path == "/api/identity-events":
            after = int((parse_qs(parsed.query).get("after") or ["0"])[0] or 0)
            self._json(handler, 200, {"events": get_observatory().events_since(after)})
            return
        if path == "/api/speaker-events":
            after = int((parse_qs(parsed.query).get("after") or ["0"])[0] or 0)
            self._json(handler, 200, {"events": get_observatory().speaker_events_since(after)})
            return
        if path == "/api/diagnostics":
            self._json(handler, 200, get_observatory().diagnostics())
            return
        if path == "/api/people":
            store = self._store()
            profiles = store.list_profile_summaries() if store is not None else []
            self._json(
                handler,
                200,
                {
                    "profiles": profiles,
                    "empty": len(profiles) == 0,
                    "note": "Visible faces do not create profiles. Enrollment requires an explicit name (dashboard or spoken intro).",
                },
            )
            return
        if path == "/api/facts":
            store = self._store()
            facts = store.list_fact_summaries() if store is not None else []
            self._json(handler, 200, {"facts": facts, "empty": len(facts) == 0})
            return
        handler.send_error(404)

    def _store(self) -> Any:
        if self._identity_store_provider is None:
            return None
        return self._identity_store_provider()

    def _people(self) -> Any:
        if self._people_provider is None:
            return None
        return self._people_provider()

    def _enroll(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers.get("Content-Length", "0") or 0)
        raw = handler.rfile.read(min(length, 4096)) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._json(handler, 400, {"error": "invalid_json"})
            return
        try:
            track_id = int(payload.get("track_id"))
        except (TypeError, ValueError):
            self._json(handler, 400, {"error": "track_id must be an integer"})
            return
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            self._json(handler, 400, {"error": "name is required"})
            return
        people = self._people()
        if people is None or not hasattr(people, "name_track"):
            self._json(handler, 503, {"error": "people tracker unavailable"})
            return
        try:
            result = people.name_track(track_id, name)
        except IdentityStoreError as exc:
            self._json(handler, 409, {"error": str(exc)})
            return
        except Exception as exc:
            logger.exception("Dashboard enroll failed")
            self._json(handler, 500, {"error": str(exc)})
            return
        self._json(handler, 200, {"ok": True, **result})

    def _session(self, handler: BaseHTTPRequestHandler) -> str | None:
        raw = handler.headers.get("Cookie", "")
        cookie = SimpleCookie()
        try:
            cookie.load(raw)
        except Exception:
            return None
        morsel = cookie.get(_SESSION_COOKIE)
        return None if morsel is None else morsel.value

    def _localhost_ok(self, handler: BaseHTTPRequestHandler) -> bool:
        host = handler.client_address[0]
        return host in {"127.0.0.1", "::1", "localhost"}

    def _host_ok(self, handler: BaseHTTPRequestHandler) -> bool:
        host = (handler.headers.get("Host") or "").split(":")[0].strip().lower()
        return host in {"127.0.0.1", "localhost"}

    def _set_session_cookie(self, handler: BaseHTTPRequestHandler, session: str) -> None:
        handler.send_header(
            "Set-Cookie",
            f"{_SESSION_COOKIE}={session}; Path=/; HttpOnly; SameSite=Strict; Max-Age=86400",
        )

    def _open_local_session(self, handler: BaseHTTPRequestHandler) -> None:
        """Passwordless unlock for localhost (already gated by _localhost_ok / _host_ok)."""
        session = get_observatory().open_session()
        body = b'{"ok":true,"mode":"localhost_open"}'
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        self._set_session_cookie(handler, session)
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _login(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers.get("Content-Length", "0") or 0)
        raw = handler.rfile.read(min(length, 4096)) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._json(handler, 400, {"error": "invalid_json"})
            return
        token = str(payload.get("token") or "")
        session = get_observatory().login(token)
        if session is None:
            self._json(handler, 401, {"error": "invalid_token"})
            return
        body = json.dumps({"ok": True}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        self._set_session_cookie(handler, session)
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _logout(self, handler: BaseHTTPRequestHandler) -> None:
        get_observatory().logout(self._session(handler))
        body = b'{"ok":true}'
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header(
            "Set-Cookie",
            f"{_SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0",
        )
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _json(self, handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _html(
        self,
        handler: BaseHTTPRequestHandler,
        body: bytes,
        *,
        session_cookie: str | None = None,
    ) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        if session_cookie:
            self._set_session_cookie(handler, session_cookie)
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
