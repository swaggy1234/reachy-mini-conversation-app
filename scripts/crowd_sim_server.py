#!/usr/bin/env python3
"""Isolated Crowd Simulator UI — does NOT attach to production Face Insight.

Default: http://127.0.0.1:8767/
Never commands motors, never writes identity DB, never reads the camera.

Keep REACHY_MINI_MULTIPARTY_ATTENTION=0 on the production app.
"""

from __future__ import annotations
import sys
import json
import argparse
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reachy_mini_conversation_app.multiparty_crowd_sim import (  # noqa: E402
    CrowdSimulator,
    run_all_scenarios,
)
from reachy_mini_conversation_app.simulation.speech_direction_demo import replay  # noqa: E402


HTML = r"""<!doctype html>
<html><head>
<meta charset="utf-8"/>
<title>Reachy · Crowd Simulator (isolated)</title>
<style>
:root{--bg:#0b0d10;--panel:#151a21;--text:#e8eef7;--muted:#9aa7b8;--accent:#3dd6c6;--gt:#3dd68c;--det:#f0a060;--ver:#c6a0ff;--gaze:#5ad0ff;--addr:#ffd166}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 "IBM Plex Sans",system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid #243041;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header b{color:var(--accent)}
main{display:grid;grid-template-columns:1fr 360px;min-height:calc(100vh - 54px)}
#stage{display:flex;flex-direction:column;background:#000;min-height:480px}
#stage canvas#c{width:100%;flex:1;display:block;min-height:420px}
#timelineWrap{background:#0f141b;border-top:1px solid #243041;padding:8px 10px}
#timelineWrap .muted{margin:0 0 6px}
#tl{width:100%;height:84px;display:block;background:#090c10}
#side{background:var(--panel);border-left:1px solid #243041;padding:14px;overflow:auto}
.stat{display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-bottom:1px solid #243041}
.stat b{font-variant-numeric:tabular-nums;text-align:right;max-width:58%}
button,select{padding:8px 10px;border-radius:6px;border:1px solid #334155;background:#0f141b;color:var(--text);cursor:pointer}
button.primary{background:#1d4f4a;border-color:#2a7a70}
.muted{color:var(--muted);font-size:12px}
.leg div{margin:2px 0}
.leg span{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}
.log{font:11px/1.35 ui-monospace,Menlo,monospace;white-space:pre-wrap;max-height:180px;overflow:auto;background:#0f141b;padding:8px;border-radius:6px}
.safe{color:#3dd68c;font-size:12px;margin-top:10px}
h3{font:600 12px/1.2 "IBM Plex Sans",system-ui;color:var(--accent);margin:12px 0 6px}
</style></head><body>
<header>
  <b>Crowd Simulator</b>
  <span class="muted">isolated · no motors · no identity · no camera</span>
  <select id="scenario"></select>
  <button class="primary" id="load">Load</button>
  <button id="play">Play</button>
  <button id="pause">Pause</button>
  <button id="step">Step</button>
  <button id="reset">Reset</button>
  <button id="report">Eval report</button>
  <span id="clock" class="muted">t=0</span>
</header>
<main>
  <div id="stage">
    <canvas id="c" width="1280" height="720"></canvas>
    <div id="timelineWrap">
      <p class="muted">Timeline — green: GT speaker · orange: detected · cyan: legacy gaze · ticks: switches</p>
      <canvas id="tl" width="1280" height="84"></canvas>
    </div>
  </div>
  <aside id="side">
    <div class="leg muted">
      <div><span style="background:var(--gt)"></span>Ground-truth speaker</div>
      <div><span style="background:var(--det)"></span>Detected speaker (DoA/claim)</div>
      <div><span style="background:var(--ver)"></span>Verified speaker evidence</div>
      <div><span style="background:var(--gaze)"></span>Legacy gaze</div>
      <div><span style="background:var(--addr)"></span>Intended addressee</div>
    </div>
    <details id="directionReplay">
      <summary>PARCS speech-direction replay</summary>
      <p class="muted">Synthetic DoA, VAD and head pose through the production direction adapter.</p>
      <label>Replay time <input id="directionFrame" type="range" min="0" value="0" disabled></label>
      <div id="directionReadout" class="log" aria-live="polite"></div>
    </details>
    <h3>Roles</h3>
    <div class="stat"><span>Scenario</span><b id="scName">—</b></div>
    <div class="stat"><span>Seed</span><b id="seed">—</b></div>
    <div class="stat"><span>Conv state</span><b id="state">—</b></div>
    <div class="stat"><span>GT speaker</span><b id="gt">—</b></div>
    <div class="stat"><span>Detected</span><b id="det">—</b></div>
    <div class="stat"><span>Verified</span><b id="ver">—</b></div>
    <div class="stat"><span>Evidence src</span><b id="src">—</b></div>
    <div class="stat"><span>Legacy gaze</span><b id="gaze">—</b></div>
    <div class="stat"><span>Social primary</span><b id="socialGaze">—</b></div>
    <div class="stat"><span>Proposed group gaze</span><b id="groupGaze">—</b></div>
    <div class="stat"><span>Addressee</span><b id="addr">—</b></div>
    <div class="stat"><span>Reason</span><b id="why">—</b></div>
    <div class="stat"><span>Dwell</span><b id="dwell">0s</b></div>
    <h3>Metrics</h3>
    <div class="stat"><span>Switches</span><b id="nsw">0</b></div>
    <div class="stat"><span>Incorrect</span><b id="bad">0</b></div>
    <div class="stat"><span>Silence switches</span><b id="sil">0</b></div>
    <div class="stat"><span>Correct-gaze %</span><b id="acc">—</b></div>
    <div class="stat"><span>Switch latency</span><b id="lat">—</b></div>
    <div class="stat"><span>Unknown hold rate</span><b id="unk">—</b></div>
    <h3>Switch log</h3>
    <div class="log" id="log"></div>
    <p class="safe">Production :8765 untouched. Multiparty motors stay OFF (flag=0).</p>
  </aside>
</main>
<script>
const canvas=document.getElementById('c');
const ctx=canvas.getContext('2d');
const tl=document.getElementById('tl');
const tctx=tl.getContext('2d');
let timer=null;
let lastSnap=null;
async function api(path, opts){
  const res=await fetch(path, opts);
  return res.json();
}
function idOrDash(v){ return v==null ? '—' : ('#'+v); }
function draw(snap){
  const L=snap.latest;
  ctx.fillStyle='#05070a'; ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle='#1c2530'; ctx.strokeRect(40,40,canvas.width-80,canvas.height-80);
  if(!L) return;
  for(const p of (L.people||[])){
    if(!p.visible) continue;
    const x=p.x-p.box_w/2, y=p.y-p.box_h/2;
    let color='#6ea8fe';
    if(p.is_addressee) color='#ffd166';
    if(p.is_detected) color='#f0a060';
    if(p.is_verified) color='#c6a0ff';
    if(p.is_gt_speaker) color='#3dd68c';
    if(p.is_proposed) color='#5ad0ff';
    ctx.lineWidth = p.is_proposed ? 4 : 2;
    ctx.strokeStyle=color; ctx.strokeRect(x,y,p.box_w,p.box_h);
    ctx.fillStyle=color; ctx.font='13px IBM Plex Sans,system-ui';
    const tags=[];
    if(p.is_gt_speaker) tags.push('GT');
    if(p.is_detected) tags.push('DET');
    if(p.is_verified) tags.push('VER');
    if(p.is_proposed) tags.push('GAZE');
    if(p.is_addressee) tags.push('ADDR');
    ctx.fillText('#'+p.track_id+' '+p.label+(tags.length?(' ['+tags.join(',')+']'):''), x, Math.max(24,y-6));
  }
}
function drawTimeline(snap){
  const frames=snap.frames||[];
  tctx.fillStyle='#090c10'; tctx.fillRect(0,0,tl.width,tl.height);
  if(frames.length<2) return;
  const t0=frames[0].t, t1=frames[frames.length-1].t || t0+1;
  const span=Math.max(0.1, t1-t0);
  const W=tl.width, H=tl.height;
  function xAt(t){ return 8 + (W-16)*((t-t0)/span); }
  // lanes
  tctx.fillStyle='#1a222d'; tctx.fillRect(8,12,W-16,14);
  tctx.fillRect(8,36,W-16,14);
  tctx.fillRect(8,60,W-16,14);
  tctx.fillStyle='#9aa7b8'; tctx.font='10px sans-serif';
  tctx.fillText('GT', 10, 10);
  tctx.fillText('DET', 10, 34);
  tctx.fillText('GAZE', 10, 58);
  let lastGt=null, lastDet=null, lastGaze=null, gStart=null, dStart=null, zStart=null;
  function flush(laneY, color, a, b){
    if(a==null||b==null||b<=a) return;
    tctx.fillStyle=color;
    tctx.fillRect(xAt(a), laneY, Math.max(2, xAt(b)-xAt(a)), 14);
  }
  for(const f of frames){
    const gt=(f.gt_speakers&&f.gt_speakers[0]!=null)?f.gt_speakers[0]:null;
    if(gt!==lastGt){ flush(12,'#3dd68c', gStart, f.t); gStart=f.t; lastGt=gt; }
    if(f.detected_speaker_id!==lastDet){ flush(36,'#f0a060', dStart, f.t); dStart=f.t; lastDet=f.detected_speaker_id; }
    if(f.proposed_gaze_id!==lastGaze){ flush(60,'#5ad0ff', zStart, f.t); zStart=f.t; lastGaze=f.proposed_gaze_id; }
    if(f.switch){
      const x=xAt(f.t);
      tctx.strokeStyle='#fff'; tctx.beginPath(); tctx.moveTo(x,8); tctx.lineTo(x,H-6); tctx.stroke();
    }
  }
  const end=frames[frames.length-1].t;
  flush(12,'#3dd68c', gStart, end);
  flush(36,'#f0a060', dStart, end);
  flush(60,'#5ad0ff', zStart, end);
}
function render(snap){
  lastSnap=snap;
  document.getElementById('clock').textContent=`t=${snap.t.toFixed(1)}s step=${snap.step}${snap.paused?' (paused)':''}${snap.finished?' DONE':''}`;
  document.getElementById('scName').textContent=snap.scenario;
  document.getElementById('seed').textContent=String(snap.seed??'—');
  const L=snap.latest||{};
  document.getElementById('state').textContent=L.conversation_state||'—';
  document.getElementById('gt').textContent=(L.gt_speakers||[]).join(',')||'—';
  document.getElementById('det').textContent=idOrDash(L.detected_speaker_id);
  document.getElementById('ver').textContent=idOrDash(L.verified_speaker_id);
  document.getElementById('src').textContent=(L.believed_source||'none')+(L.believed_verified?' (verified)':'');
  document.getElementById('gaze').textContent=idOrDash(L.proposed_gaze_id);
  document.getElementById('socialGaze').textContent=idOrDash(L.social?.primary);
  document.getElementById('groupGaze').textContent=idOrDash(L.group_selection?.target);
  document.getElementById('addr').textContent=idOrDash(L.addressee_id);
  document.getElementById('why').textContent=L.reason||'—';
  document.getElementById('dwell').textContent=(L.dwell_s??0)+'s';
  const m=snap.metrics||{};
  document.getElementById('nsw').textContent=String(m.gaze_switches??0);
  document.getElementById('bad').textContent=String(m.incorrect_attention_switches??0);
  document.getElementById('sil').textContent=String(m.unnecessary_silence_switches??0);
  document.getElementById('acc').textContent=m.correct_speaker_gaze_proportion==null?'—':m.correct_speaker_gaze_proportion;
  document.getElementById('lat').textContent=m.switch_latency_avg_s==null?'—':(m.switch_latency_avg_s+'s');
  document.getElementById('unk').textContent=m.unknown_hold_rate==null?'—':m.unknown_hold_rate;
  const switches=(snap.timeline||[]).filter(e=>e.kind==='gaze_switch'||e.kind==='gaze_switch_suppressed'||e.kind==='speaker_turn'||e.kind==='social_attention').slice(-14).reverse();
  document.getElementById('log').textContent=switches.map(e=>{
    if(e.kind==='social_attention') return `t=${e.t} SOCIAL ${e.mode} primary=${e.primary??'—'} glance=${e.glance??'—'} ${e.reason}`;
    if(e.kind==='speaker_turn') return `t=${e.t} SPEAK gt=[${(e.gt_speakers||[]).join(',')}] det=${e.detected??'—'} ver=${e.verified??'—'}`;
    if(e.kind==='gaze_switch_suppressed') return `t=${e.t} SUP ${e.reason||''}`;
    return `t=${e.t} SW ${e.from??'—'}→${e.to??'—'} dwell=${e.dwell_before_s??'—'} ${e.reason||''}`;
  }).join('\n') || 'No events yet';
  draw(snap);
  drawTimeline(snap);
}
async function refresh(){ render(await api('/api/state')); }
async function init(){
  const snap=await api('/api/state');
  const sel=document.getElementById('scenario');
  sel.innerHTML=(snap.scenarios||[]).map(s=>`<option value="${s}" ${s===snap.scenario?'selected':''}>${s}</option>`).join('');
  render(snap);
}
document.getElementById('load').onclick=async()=>{
  const s=document.getElementById('scenario').value;
  render(await api('/api/load?scenario='+encodeURIComponent(s), {method:'POST'}));
};
document.getElementById('play').onclick=async()=>{
  await api('/api/play',{method:'POST'});
  if(timer) clearInterval(timer);
  timer=setInterval(refresh, 100);
};
document.getElementById('pause').onclick=async()=>{
  await api('/api/pause',{method:'POST'});
  if(timer) clearInterval(timer); timer=null;
  refresh();
};
document.getElementById('step').onclick=async()=>{
  render(await api('/api/step?n=1',{method:'POST'}));
};
document.getElementById('reset').onclick=async()=>{
  render(await api('/api/reset',{method:'POST'}));
};
document.getElementById('report').onclick=async()=>{
  const rep=await api('/api/report');
  alert('Eval seed='+rep.totals.seed+
    '\naccuracy_mean='+rep.totals.speaker_selection_accuracy_mean+
    '\ncorrect_gaze_mean='+rep.totals.correct_speaker_gaze_proportion_mean+
    '\nincorrect_switches='+rep.totals.incorrect_attention_switches+
    '\nsilence_switches='+rep.totals.unnecessary_silence_switches+
    '\nunknown_hold_mean='+rep.totals.unknown_hold_rate_mean+
    '\n(full JSON at /api/report)');
};
const replayPanel = document.getElementById('directionReplay');
const replaySlider = document.getElementById('directionFrame');
const replayReadout = document.getElementById('directionReadout');
let directionFrames;
function showDirectionFrame() {
  const frame = directionFrames[Number(replaySlider.value)];
  const actual = frame.overlapping ? 'overlap' : frame.offscreen ? 'offscreen' : frame.speaker_fixture ?? 'quiet';
  replayReadout.textContent = [
    `Time ${frame.t.toFixed(1)} s · head yaw ${frame.head_yaw_rad.toFixed(2)} rad`,
    `Ground truth ${actual}`,
    `Detector-attributed speaker ${frame.detected_speaker ?? 'UNKNOWN'}`,
    `Directional face ${frame.direction.track_id ?? 'UNKNOWN'} · ${frame.direction.reason}`,
    `Raw DoA ${frame.raw_doa_rad.toFixed(2)} rad · confidence ${frame.direction.confidence.toFixed(2)}`,
    `Conversational addressee ${frame.addressee ?? '—'}`,
    `Legacy gaze ${frame.legacy_gaze ?? '—'} · social primary ${frame.gaze.primary ?? '—'} · proposed group gaze ${frame.group_gaze ?? '—'}`,
  ].join('\n');
}
replaySlider.addEventListener('input', showDirectionFrame);
replayPanel.addEventListener('toggle', async () => {
  if (!replayPanel.open || directionFrames) return;
  try {
    directionFrames = (await api('/api/speech-direction-replay')).frames;
    replaySlider.max = directionFrames.length - 1;
    replaySlider.disabled = false;
    showDirectionFrame();
  } catch {
    directionFrames = undefined;
    replayReadout.textContent = 'Replay unavailable. Reopen this section to retry.';
  }
});

init();
</script>
</body></html>
"""


def main() -> int:
    """Serve the crowd simulator scenario over HTTP until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--scenario", default="n2_natural_alt")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    sim = CrowdSimulator(dt=0.1, seed=args.seed)
    sim.load(args.scenario, seed=args.seed)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a) -> None:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % a))

        def _json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self) -> None:
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                self._html()
                return
            if path == "/api/state":
                with lock:
                    self._json(200, sim.snapshot())
                return
            if path == "/api/speech-direction-replay":
                self._json(200, {"frames": replay()})
                return
            if path == "/api/report":
                with lock:
                    self._json(200, run_all_scenarios(seed=sim.seed))
                return
            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            with lock:
                if path == "/api/load":
                    name = (qs.get("scenario") or [sim.scenario_name])[0]
                    seed = int((qs.get("seed") or [str(sim.seed)])[0])
                    sim.load(name, seed=seed)
                    sim.step(1)
                    self._json(200, sim.snapshot())
                    return
                if path == "/api/reset":
                    sim.load(sim.scenario_name, seed=sim.seed)
                    sim.step(1)
                    self._json(200, sim.snapshot())
                    return
                if path == "/api/pause":
                    sim.paused = True
                    self._json(200, sim.snapshot())
                    return
                if path == "/api/play":
                    sim.paused = False
                    self._json(200, sim.snapshot())
                    return
                if path == "/api/step":
                    n = int((qs.get("n") or ["1"])[0])
                    sim.paused = False
                    sim.step(n)
                    sim.paused = True
                    self._json(200, sim.snapshot())
                    return
            self.send_error(404)

    def runner() -> None:
        import time

        while True:
            time.sleep(0.1)
            with lock:
                if not sim.paused and not sim.finished:
                    sim.tick()

    threading.Thread(target=runner, daemon=True).start()
    sim.step(1)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"Crowd simulator (ISOLATED) at http://{args.host}:{args.port}/  scenario={args.scenario} seed={args.seed}",
        flush=True,
    )
    print("Production :8765 is not modified. Motors are not connected.", flush=True)
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
