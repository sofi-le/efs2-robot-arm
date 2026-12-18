"""Live view: a web page served by the Pi showing every camera, its detections and the arm."""
from __future__ import annotations

import json
import mimetypes
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

from .geometry import base_angle_to, deproject, on_plane

ROOT = Path(__file__).resolve().parent.parent
STATIC = ("hud", "cad")         # folders the 3D view needs


def static_file(url: str) -> Path | None:
    """The file for a /hud/ or /cad/ address, or None if it isn't in those folders."""
    path = (ROOT / unquote(urlsplit(url).path).lstrip("/")).resolve()
    if path.is_dir():
        path = path / "index.html"
    ok = any(path.is_relative_to(ROOT / d) for d in STATIC) and path.is_file()
    return path if ok else None


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Arm live view</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;--bg:#111417;--card:#1b2025;--line:#2c333a;--dim:#8b96a1;--ok:#4caf7a;--bad:#e5534b}
*{box-sizing:border-box}body{margin:0;font:14px/1.4 system-ui,sans-serif;background:var(--bg);color:#e6e9ec}
header{display:flex;gap:16px;align-items:baseline;padding:12px 18px;border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0}#conn{color:var(--dim)}#conn.bad{color:var(--bad)}
main{display:grid;grid-template-columns:1fr 320px;gap:16px;padding:16px}
#feeds{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px;align-content:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
.card h2{font-size:14px;margin:0 0 8px;display:flex;justify-content:space-between}
.card h2 span{color:var(--dim);font-weight:400}
img{width:100%;border-radius:6px;background:#000;display:block}
table{width:100%;border-collapse:collapse;margin-top:8px;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:3px 6px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--dim);font-weight:500}.none{color:var(--dim);margin-top:8px}
aside .card{margin-bottom:16px}dl{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:0}
dt{color:var(--dim)}dd{margin:0;font-variant-numeric:tabular-nums}
.bar{height:6px;background:var(--line);border-radius:3px;margin-top:2px}.bar i{display:block;height:100%;background:var(--ok);border-radius:3px}
#log{font:12px ui-monospace,monospace;max-height:320px;overflow:auto;white-space:pre-wrap;color:#c9d1d9}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Arm live view</h1><span id="conn">connecting...</span></header>
<main><section id="feeds"></section>
<aside><div class="card"><h2>Arm</h2><dl id="state"></dl></div>
<div class="card"><h2>Joints</h2><dl id="joints"></dl></div>
<div class="card"><h2>Log</h2><div id="log"></div></div></aside></main>
<script>
const feeds=document.getElementById('feeds'),made={};
const LIM={base:[-135,111],shoulder:[-35,73],elbow:[-62,90],wrist:[-90,90],roll:[-135,135],grip:[0,270]};
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function card(name){
  const c=document.createElement('div');c.className='card';
  c.innerHTML=`<h2>${esc(name)}<span></span></h2><img alt="${esc(name)} camera"><div class="rows"></div>`;
  c.querySelector('img').src='feed/'+encodeURIComponent(name);feeds.append(c);return c}
function rows(list){
  if(!list)return'';if(!list.length)return'<div class="none">Nothing detected</div>';
  const keys=Object.keys(list[0]);
  return'<table><tr>'+keys.map(k=>`<th>${esc(k)}</th>`).join('')+'</tr>'+
    list.map(r=>'<tr>'+keys.map(k=>`<td>${esc(Array.isArray(r[k])?r[k].join(', '):r[k]??'')}</td>`).join('')+'</tr>').join('')+'</table>'}
async function tick(){
  try{
    const s=await (await fetch('state.json',{cache:'no-store'})).json();
    document.getElementById('conn').textContent='live';document.getElementById('conn').className='';
    for(const f of s.feeds){const c=made[f.name]||(made[f.name]=card(f.name));
      c.querySelector('h2 span').textContent=f.fps?f.fps+' fps':'';c.querySelector('.rows').innerHTML=rows(f.rows)}
    document.getElementById('state').innerHTML=Object.entries(s.state).filter(([k])=>k!=='joints')
      .map(([k,v])=>`<dt>${esc(k)}</dt><dd>${esc(Array.isArray(v)?v.join(', '):v)}</dd>`).join('')||'<dd>idle</dd>';
    const j=s.state.joints||{};
    document.getElementById('joints').innerHTML=Object.entries(j).map(([k,v])=>{
      if(v===null)return`<dt>${k}</dt><dd>off</dd>`;const [a,b]=LIM[k]||[-180,180];
      return`<dt>${k}</dt><dd>${v.toFixed(1)}°<div class="bar"><i style="width:${Math.max(0,Math.min(100,(v-a)/(b-a)*100))}%"></i></div></dd>`}).join('')||'<dd>not running</dd>';
    const log=document.getElementById('log'),end=log.scrollTop+log.clientHeight>=log.scrollHeight-4;
    log.textContent=s.log.join('\\n');if(end)log.scrollTop=log.scrollHeight;
  }catch(e){document.getElementById('conn').textContent='lost connection: is the Pi script still running?';
    document.getElementById('conn').className='bad'}
  setTimeout(tick,400)}
tick();
</script></body></html>"""


def local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))      # picks the outgoing interface; sends nothing
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class LiveView:
    def __init__(self, port: int = 8000, max_width: int = 800, page: str | None = None):
        self.max_width = max_width
        self.page = page or PAGE
        self.on_post = None                 # callable(path, data) -> dict
        self.feeds: dict[str, dict] = {}
        self.state: dict = {}
        self.lines: list[str] = []
        self.watch = None
        self.cond = threading.Condition()
        self.server = ThreadingHTTPServer(("0.0.0.0", port), self._handler())
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://{local_ip()}:{port}"
        print(f"Live view: open {self.url} on your laptop (or http://{socket.gethostname()}.local:{port})")

    def show(self, name: str, bgr: np.ndarray, rows: list | None = None):
        h, w = bgr.shape[:2]
        if w > self.max_width:
            bgr = cv2.resize(bgr, (self.max_width, int(h * self.max_width / w)))
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        now = time.time()
        with self.cond:
            f = self.feeds.setdefault(name, {"n": 0, "t": now, "fps": 0.0})
            dt = now - f["t"]
            f["fps"] = round(0.7 * f["fps"] + 0.3 / dt, 1) if dt > 0 else f["fps"]
            f.update(jpg=jpg.tobytes(), rows=rows, t=now)
            f["n"] += 1
            self.cond.notify_all()

    def set(self, **kv):
        with self.cond:
            self.state.update(kv)

    def say(self, msg: str):
        print(msg)
        with self.cond:
            self.lines = (self.lines + [time.strftime("%H:%M:%S ") + msg])[-200:]

    def close(self):
        self.server.shutdown()

    def _snapshot(self):
        with self.cond:
            state = dict(self.state)
            if self.watch:
                try:
                    state.update(self.watch())
                except Exception:
                    pass
            feeds = [{"name": k, "rows": v.get("rows"), "fps": v["fps"]} for k, v in self.feeds.items()]
            return {"feeds": feeds, "state": state, "log": list(self.lines)}

    def _handler(self):
        view = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body: bytes, ctype: str):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(view.page.encode(), "text/html; charset=utf-8")
                elif self.path.startswith("/state.json"):
                    self._send(json.dumps(view._snapshot(), default=float).encode(), "application/json")
                elif self.path.startswith("/feed/"):
                    self._stream(self.path[len("/feed/"):])
                elif f := static_file(self.path):
                    self._send(f.read_bytes(), "text/javascript" if f.suffix == ".js" else
                               mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                else:
                    self.send_error(404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    data = json.loads(self.rfile.read(n) or b"{}")
                    out = view.on_post(self.path, data) if view.on_post else {"error": "read only"}
                except Exception as e:
                    out = {"error": str(e)}
                self._send(json.dumps(out, default=float).encode(), "application/json")

            def _stream(self, quoted):
                from urllib.parse import unquote
                name = unquote(quoted)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with view.cond:
                            view.cond.wait_for(lambda: view.feeds.get(name, {}).get("n", -1) != last, timeout=2)
                            f = view.feeds.get(name)
                            if not f or f["n"] == last:
                                continue
                            last, jpg = f["n"], f["jpg"]
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        return H


def depth_image(depth_m: np.ndarray, near: float = 0.2, far: float = 1.5) -> np.ndarray:
    """Depth as colours: red near, blue far, black = no reading."""
    d = np.clip((depth_m - near) / (far - near), 0, 1)
    img = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~(depth_m > 0)] = 0
    return img


def annotate(frame, dets, cam2arm=None, base_deg=0.0, centre_z=None, crosshair=False):
    """Draw detections and return (image, table rows) for the live view."""
    from .detect import draw
    intr = frame.intrinsics
    rows, labels = [], []
    for i, d in enumerate(dets, 1):
        u, v = d.center_px
        right = float(np.degrees(np.arctan2(u - intr.cx, intr.fx)))
        down = float(np.degrees(np.arctan2(v - intr.cy, intr.fy)))
        row = {"#": i, "what": d.color, "score": round(d.score, 2),
               "aim right/down": [round(right, 1), round(down, 1)]}
        label = f"#{i} {d.color} {d.score:.2f}"
        p = None
        if d.depth_m is not None:
            row["depth mm"] = round(d.depth_m * 1000)
            label += f" {d.depth_m * 1000:.0f}mm"
            if cam2arm is not None:
                p = cam2arm.to_arm(deproject(u, v, d.depth_m, intr), base_deg)
        elif cam2arm is not None and centre_z is not None:
            p = on_plane(u, v, intr, cam2arm, centre_z, base_deg)
        if p is not None:
            row["arm x, y, z mm"] = [round(float(c)) for c in p]
            row["base to"] = round(base_angle_to(p), 1)
        rows.append(row)
        labels.append(label)
    img = draw(frame.color, dets, labels)
    if crosshair:
        c = (int(intr.cx), int(intr.cy))
        cv2.drawMarker(img, c, (0, 0, 255), cv2.MARKER_CROSS, 40, 1)
    return img, rows
