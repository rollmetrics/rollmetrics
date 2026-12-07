#!/usr/bin/env python3
"""Local burst-level labeling page for referee hand signals (pure CV training labels, $0.00).

Shows one stable raised-hand burst at a time (up to 8 frames, sharpest first) WITHOUT the HUD
label, so labels are independent of scoreboard timing. Keyboard:
  2 / 3 / 4  = finger count (IBJJF points)       f = closed fist (penalty)
  o = open palm / advantage / wave               n = not a signal (hair, pointing, other)
  x = can't tell (blur, wrong crop, occluded)    Backspace = undo last   s = skip

Usage:
  .venv/bin/python scripts/label_hand_bursts.py --crops data/runtime/hand_crops/hand_harvest_v2 \
      [--out knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl] [--port 8091]
Then open http://127.0.0.1:8091
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hand_cls_v2 as T  # noqa: E402

KEYS = {"2": "two", "3": "three", "4": "four", "f": "fist", "o": "open_palm", "n": "not_signal", "x": "cant_tell",
        "h": "hand_not_visible", "r": "ref_not_tracked", "w": "winner_raise"}


def sample_id(burst_id: str) -> str:
    """Stable, human-readable unique ID for every labeling sample (burst)."""
    return "HB-" + hashlib.sha1(burst_id.encode()).hexdigest()[:8]


def _safe(burst_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", burst_id)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>RollMetrics hand labels</title>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<style>
*{box-sizing:border-box}
body{background:#0B0E13;color:#F8FAFC;font-family:-apple-system,system-ui,sans-serif;margin:0;padding:12px 12px 320px}
h1{font-size:15px;margin:0 0 4px} #meta{color:#94A3B8;font-size:12px;margin-bottom:10px}
#frames{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:6px;margin-top:8px}
#frames img{width:100%;aspect-ratio:1;object-fit:cover;border:1px solid #334155;border-radius:6px}
#gif{display:block;width:100%;max-width:440px;margin:0 auto;border:1px solid #334155;border-radius:8px;image-rendering:auto}
#pair{display:none;gap:14px;justify-content:center}
.panel{width:min(44vw,460px);aspect-ratio:1;overflow:hidden;position:relative;border:1px solid #334155;border-radius:8px}
.panel img{position:absolute;left:0;width:100%}
.panel .cap{position:absolute;left:6px;top:4px;font-size:11px;color:#E2E8F0;background:rgba(11,14,19,.7);padding:1px 6px;border-radius:4px;z-index:2}
#sid{color:#FDE047;font-weight:700;font-family:ui-monospace,Menlo,monospace}
@media(min-width:900px){#gif{display:none !important}#pair.on{display:flex}body{padding-bottom:200px}}
#ftoggle{color:#94A3B8;font-size:12px;margin-top:8px;text-decoration:underline;cursor:pointer}
#bar{position:fixed;left:0;right:0;bottom:0;background:#11161F;border-top:1px solid #334155;padding:8px 8px calc(8px + env(safe-area-inset-bottom));
 display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
#bar button{font-size:17px;font-weight:600;padding:14px 4px;border-radius:10px;border:1px solid #475569;background:#1E293B;color:#F8FAFC;touch-action:manipulation}
#bar button.pts{background:#14532D;border-color:#22C55E;font-size:22px}
#bar button.dim{background:#0F172A;color:#94A3B8}
#bar button.warn{background:#7F1D1D;border-color:#EF4444;color:#FEE2E2}
#bar button.wide{grid-column:span 3;padding:8px 4px;font-size:14px}
#flash{height:18px;color:#22C55E;font-size:12px;margin-top:6px}
#help{color:#64748B;font-size:12px;margin-top:8px}
#comment{width:100%;max-width:920px;display:block;margin:10px auto 0;padding:10px 12px;font-size:16px;border-radius:8px;border:1px solid #475569;background:#0F172A;color:#F8FAFC}
#review{display:none;color:#FDE047;font-size:13px;margin:4px 0 6px}
@media(min-width:900px){#frames img{max-width:224px}}
</style></head><body>
<h1>What is the referee showing?</h1>
<div id="review"></div>
<div id="meta">loading...</div><img id="gif" alt="">
<div id="pair"><div class="panel"><span class="cap">referee</span><img id="gtop" alt="" style="top:0"></div>
<div class="panel"><span class="cap">hand (green = held)</span><img id="gbot" alt="" style="top:-102.5%"></div></div>
<div id="ftoggle">show still frames</div><div id="frames"></div><div id="flash"></div>
<input id="comment" type="text" autocomplete="off" placeholder="optional note, saved with your label (e.g. circle is on a foot)">
<div id="help">Keyboard: 2 3 4, f fist, o open palm, n not a signal, w raising winner's arm, r referee not tracked (wrong person), h hand not in crop, x hand visible but too blurry, s skip, Backspace or b back to previous</div>
<div id="bar">
<button class="pts" data-l="two">2</button><button class="pts" data-l="three">3</button><button class="pts" data-l="four">4</button>
<button data-l="fist">Fist</button><button data-l="open_palm">Open palm</button><button data-l="not_signal">Not signal</button>
<button data-l="winner_raise" style="grid-column:span 3">Raising winner's arm (match over)</button>
<button class="warn" data-l="ref_not_tracked">Ref not tracked</button><button class="warn" data-l="hand_not_visible">Hand not in crop</button><button class="dim" data-l="cant_tell">Hand visible, too blurry</button>
<button class="dim" id="back">&#9664; Back</button><button class="dim" data-l="skip">Skip</button><button class="dim" id="fwd">Newest &#9654;</button>
</div>
<script>
let cur=null, busy=false, showFrames=false;
function renderFrames(){const el=document.getElementById('frames');
 if(!cur||cur.done){el.innerHTML='';return;}
 const show=showFrames||!cur.has_gif;
 el.innerHTML=show?cur.frames.map(f=>`<img loading="eager" src="/img?f=${encodeURIComponent(f)}">`).join(''):'';
 document.getElementById('ftoggle').style.display=cur.has_gif?'block':'none';
 document.getElementById('ftoggle').textContent=showFrames?'hide still frames':'show still frames';}
document.getElementById('ftoggle').addEventListener('click',()=>{showFrames=!showFrames;renderFrames();});
async function show(d){cur=d;
 const g=document.getElementById('gif'), pair=document.getElementById('pair'), rv=document.getElementById('review');
 if(cur.done){document.getElementById('meta').textContent='All done. Thank you!';g.style.display='none';pair.classList.remove('on');renderFrames();return;}
 document.getElementById('meta').innerHTML=`<span id="sid">${cur.sample_id}</span>  |  #${cur.n_done+1} of ${cur.n_total}  |  venue ${cur.venue}  |  ${cur.arm} arm`;
 if(cur.review){rv.style.display='block';rv.textContent=`Reviewing earlier sample (${backK} back). Current label: ${cur.label}. Tap a label to change it, or Newest to return.`;}
 else{rv.style.display='none';}
 document.getElementById('comment').value=cur.comment||'';
 if(cur.has_gif){const src='/gif?b='+encodeURIComponent(cur.burst_id)+'&v='+Date.now();
  g.src=src;g.style.display='block';document.getElementById('gtop').src=src;document.getElementById('gbot').src=src;pair.classList.add('on');}
 else{g.removeAttribute('src');g.style.display='none';pair.classList.remove('on');}
 renderFrames(); window.scrollTo(0,0);}
let backK=0;
async function next(){backK=0;const r=await fetch('/next');await show(await r.json());}
async function back(){if(busy)return;const r=await fetch('/back?k='+(backK+1));const d=await r.json();
 if(d.none){document.getElementById('flash').textContent='no earlier samples';return;}backK+=1;await show(d);}
async function send(label){if(!cur||cur.done||busy)return;busy=true;
 const comment=document.getElementById('comment').value.trim();
 try{await fetch('/label',{method:'POST',body:JSON.stringify({burst_id:cur.burst_id,label,comment,replace:!!cur.review})});
 document.getElementById('flash').textContent=`saved ${cur.sample_id}: ${label}`+(comment?` (note: ${comment})`:'');
 if(cur.review&&backK>1){backK-=1;const r=await fetch('/back?k='+backK);await show(await r.json());}else{await next();}}finally{busy=false;}}
async function undo(){if(busy)return;busy=true;try{await fetch('/undo',{method:'POST'});document.getElementById('flash').textContent='undone';await next();}finally{busy=false;}}
document.querySelectorAll('#bar button[data-l]').forEach(b=>b.addEventListener('click',()=>send(b.dataset.l)));
document.getElementById('back').addEventListener('click',back);
document.getElementById('fwd').addEventListener('click',next);
document.getElementById('comment').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();e.target.blur();}e.stopPropagation();});
document.addEventListener('keydown',e=>{if(e.target&&e.target.id==='comment')return;
 const m={'2':'two','3':'three','4':'four','f':'fist','o':'open_palm','n':'not_signal','x':'cant_tell','h':'hand_not_visible','r':'ref_not_tracked','w':'winner_raise','s':'skip'};
 if(m[e.key])send(m[e.key]); else if(e.key==='Backspace'||e.key==='b'){e.preventDefault();back();}});
next();
</script></body></html>"""


def _relaxed_ok(f: dict[str, Any]) -> bool:
    """Looser frame filter for human labeling (humans mark unreadable ones as can't tell)."""
    return f.get("black_frac", 0.0) <= 0.10 and f["crop_px"] >= 20 and f["wr_up"] >= 0.25


def _relaxed_bursts(frames: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for arm in ("left", "right"):
        fr = sorted((f for f in frames if f["arm"] == arm and _relaxed_ok(f)), key=lambda f: f["t"])
        cur: list[dict[str, Any]] = []
        for f in fr:
            if cur and f["t"] - cur[-1]["t"] > 0.40:
                out.append(cur)
                cur = []
            cur.append(f)
        if cur:
            out.append(cur)
    return [b for b in out if len(b) >= 3]


def build_bursts(crops_root: Path, seed: int) -> list[dict[str, Any]]:
    meta = [json.loads(x) for x in (crops_root / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
    crops = [m for m in meta if m.get("kind", "crop") == "crop"]
    by_win: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for m in crops:
        by_win[(m["match_id"], m.get("win_idx", m.get("hud_t")))].append(m)
    bursts: list[dict[str, Any]] = []
    for (mid, wkey), fr in by_win.items():
        for b in _relaxed_bursts(fr):
            frames = sorted(b, key=lambda f: -f["sharp"])[:8]
            bursts.append({
                "burst_id": f"{mid}@{wkey}@{b[0]['arm']}@{b[0]['t']:.2f}",
                "match_id": mid, "venue": b[0].get("event_id") or mid, "arm": b[0]["arm"],
                "win_type": b[0]["win_type"], "hud_value": b[0].get("win_value"),
                "rel_t_mean": round(sum(f["rel_t"] for f in b) / len(b), 2) if b[0].get("rel_t") is not None else None,
                "t0": b[0]["t"], "t1": b[-1]["t"],
                "frames": [f"{mid}/{f['file']}" for f in frames], "n_frames": len(b),
            })
    rng = random.Random(seed)
    by_venue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bursts:
        by_venue[b["venue"]].append(b)
    for v in by_venue.values():
        rng.shuffle(v)
    ordered: list[dict[str, Any]] = []
    while any(by_venue.values()):  # round-robin across venues for diversity
        for v in sorted(by_venue):
            if by_venue[v]:
                ordered.append(by_venue[v].pop())
    return ordered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, nargs="+", required=True, help="One or more harvest dirs (interleaved)")
    ap.add_argument("--out", type=Path, default=Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"))
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--host", type=str, default="127.0.0.1", help="Use 0.0.0.0 to reach it from a phone on the same Wi-Fi")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gif-only", action="store_true", help="Serve bursts that already have a rendered GIF first")
    args = ap.parse_args()
    roots: list[Path] = list(args.crops)
    pools = [[{**b, "root": ri} for b in build_bursts(r, args.seed)] for ri, r in enumerate(roots)]
    bursts: list[dict[str, Any]] = []
    while any(pools):  # interleave pools 1:1 (HUD-aligned bursts + new-venue scan bursts)
        for p in pools:
            if p:
                bursts.append(p.pop(0))
    by_id = {b["burst_id"]: b for b in bursts}

    def gif_path(b: dict[str, Any]) -> Path:
        return roots[b["root"]] / "gifs" / f"{_safe(b['burst_id'])}.gif"
    done: list[str] = []
    if args.out.exists():
        done = [json.loads(x)["burst_id"] for x in args.out.read_text().splitlines() if x.strip()]
    done_set = set(done)
    print(f"{len(bursts)} bursts available, {len(done_set)} already labeled -> http://127.0.0.1:{args.port}", flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/next":
                pending = [b for b in bursts if b["burst_id"] not in done_set]
                if args.gif_only:
                    pending = [b for b in pending if gif_path(b).exists()] or pending
                nxt = pending[0] if pending else None
                payload = {"done": True} if nxt is None else {
                    "done": False, "burst_id": nxt["burst_id"], "sample_id": sample_id(nxt["burst_id"]),
                    "frames": [f"{nxt['root']}/{f}" for f in nxt["frames"]],
                    "venue": nxt["venue"], "arm": nxt["arm"], "n_frames": nxt["n_frames"], "n_done": len(done_set),
                    "n_total": len(bursts), "has_gif": gif_path(nxt).exists()}
                self._send(200, json.dumps(payload).encode(), "application/json")
            elif u.path == "/back":
                k = int(parse_qs(u.query).get("k", ["1"])[0] or 1)
                labeled = [json.loads(x) for x in args.out.read_text().splitlines() if x.strip()] if args.out.exists() else []
                labeled = [r for r in labeled if r["burst_id"] in by_id]
                if k < 1 or k > len(labeled):
                    self._send(200, json.dumps({"none": True}).encode(), "application/json")
                    return
                r = labeled[-k]
                b = by_id[r["burst_id"]]
                payload = {"done": False, "review": True, "burst_id": b["burst_id"], "sample_id": sample_id(b["burst_id"]),
                           "frames": [f"{b['root']}/{f}" for f in b["frames"]], "venue": b["venue"], "arm": b["arm"],
                           "n_frames": b["n_frames"], "n_done": len(done_set) - k, "n_total": len(bursts),
                           "has_gif": gif_path(b).exists(), "label": r.get("label"), "comment": r.get("comment", "")}
                self._send(200, json.dumps(payload).encode(), "application/json")
            elif u.path == "/gif":
                bid = parse_qs(u.query).get("b", [""])[0]
                b = by_id.get(bid)
                p = gif_path(b) if b else None
                if p is None or not p.is_file():
                    self._send(404, b"", "text/plain")
                    return
                self._send(200, p.read_bytes(), "image/gif")
            elif u.path == "/img":
                rel = parse_qs(u.query).get("f", [""])[0]
                ri_s, _, rest = rel.partition("/")
                if not ri_s.isdigit() or int(ri_s) >= len(roots):
                    self._send(404, b"", "text/plain")
                    return
                base = (roots[int(ri_s)] / "raw").resolve()
                p = (base / rest).resolve()
                if not str(p).startswith(str(base)) or not p.is_file():
                    self._send(404, b"", "text/plain")
                    return
                self._send(200, p.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/label":
                b = by_id.get(body.get("burst_id"))
                if b is not None and body.get("label") in (*KEYS.values(), "skip"):
                    rec = {"sample_id": sample_id(b["burst_id"])} | {k: v for k, v in b.items() if k not in ("frames", "root")} | {
                        "label": body["label"], "comment": str(body.get("comment") or "")[:500], "frames": b["frames"],
                        "crops_root": str(roots[b["root"]]), "labeled_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    if b["burst_id"] in done_set:
                        # Re-label from Back: replace in place, keep history order
                        lines = [x for x in args.out.read_text().splitlines() if x.strip()]
                        lines = [json.dumps(rec) if json.loads(x)["burst_id"] == b["burst_id"] else x for x in lines]
                        args.out.write_text("".join(x + "\n" for x in lines))
                    else:
                        with args.out.open("a") as fh:
                            fh.write(json.dumps(rec) + "\n")
                        done.append(b["burst_id"])
                        done_set.add(b["burst_id"])
                self._send(200, b"{}", "application/json")
            elif self.path == "/undo":
                if done:
                    last = done.pop()
                    done_set.discard(last)
                    lines = [x for x in args.out.read_text().splitlines() if x.strip()]
                    for i in range(len(lines) - 1, -1, -1):
                        if json.loads(lines[i])["burst_id"] == last:
                            lines.pop(i)
                            break
                    args.out.write_text("".join(x + "\n" for x in lines))
                self._send(200, b"{}", "application/json")
            else:
                self._send(404, b"", "text/plain")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
