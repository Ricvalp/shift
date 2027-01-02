"""Generate one self-contained, scrubbable browser view of saved recovery clips."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from ..io import encode, write_text


def _entry(root, archive, out):
    from .playback import _Clip, _error, _Frames

    clip = _Clip.load(archive)
    view = _Frames(clip)
    entry = {
        "name": str(archive.relative_to(root).with_suffix("")),
        "labels": clip.labels,
        "color": view.colors,
        "refs": view.refs,
        "dt": clip.dt,
        "phases": clip.phases,
        "h": view.scene_height,
        "files": {
            ext: quote(os.path.relpath(archive.with_suffix("." + ext), out.parent))
            for ext in ("gif", "png")
            if archive.with_suffix("." + ext).is_file()
        },
    }
    if clip.comparison:
        p, a = (clip.labels.index(k) for k in clip.comparison)
        entry["errors"] = [
            _error(clip.task, u, v) for u, v in zip(clip.states[p], clip.states[a], strict=True)
        ]
    if view.table:
        # Keep the exact same camera and geometry as the GIF. Image y points down.
        t = view.table
        entry.update(
            pusher=t.project(clip.states[..., :2]),
            centers=t.project(clip.states[..., 2:4]),
            angles=clip.states[..., 4],
            pusherRadius=t.body.pusher_radius * t.scale,
            radius=t.body.radius * t.scale,
            offsets=t.body.centers * t.xy_scale,
            goal=t.project(t._world(clip.goal)),
            walls=t.walls,
        )
    else:
        entry.update(angles=clip.states[..., 0])
    return entry


def build(root: Path, out: Path) -> Path:
    if out.exists() or out.suffix.lower() != ".html":
        raise ValueError("Choose a fresh .html output path")
    return write_gallery(root, out, sorted(root.rglob("motion/*.npz")))


def write_gallery(root, out, archives):
    clips = [_entry(root, a, out) for a in archives]
    if not clips:
        raise ValueError(f"No saved motion/*.npz clips below {root}")
    payload = encode(clips).replace("<", r"\u003c")
    write_text(out, _HTML.replace("CLIPS_JSON", payload))
    return out


_HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ReCHUNK motion replay</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:2vw;max-width:1540px;color:#162b43;background:white;
font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
nav,footer,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
select,button{padding:.44em .64em;background:white;color:#162b43;border:1px solid #718398;
border-radius:.5em;max-width:100%;font:inherit;cursor:pointer}
a{color:#155a98} nav{margin-bottom:20px} #clip{flex:1;min-width:40%;font-weight:600}
#panels{display:flex;flex-wrap:wrap;justify-content:center;gap:14px}
section{flex:1 1 270px;min-width:0;max-width:510px;text-align:center}
strong{font-size:clamp(18px,2vw,24px)}
canvas{display:block;width:100%;height:auto}
.key{color:#41516a}.key:before{display:inline-block;content:"";width:2em;margin-right:.45em;
vertical-align:middle;border-bottom:2px dashed}
.goal{color:#137053}.goal:before{width:.68em;height:.68em;border:2px solid;border-radius:50%;
background:#dcf4e9}
.controls{margin:1rem 0}#play{background:#155a98;color:white;border-color:#155a98;width:6em}
input{cursor:pointer;accent-color:#155a98}#step{width:100%;margin:.6em 0}
output{margin-left:auto;color:#a23808;font-weight:600;white-space:pre-wrap}
small{color:#465a6d}
</style>
<nav>
<button id="back" aria-label="Previous clip">←</button>
<select aria-label="Clip" id="clip"></select>
<button id="next" aria-label="Next clip">→</button>
<span id="count"></span>
</nav>
<div id="panels"></div>
<input aria-label="Control step" id="step" type="range" min="0">
<div class="controls">
<button id="play">Play</button>
<button id="prev" aria-label="Previous step">−1</button>
<button id="plus" aria-label="Next step">+1</button>
<select aria-label="Speed" id="speed">
<option value=".125">⅛×</option><option value=".25">¼×</option><option value=".5">½×</option>
<option value="1">1×</option><option value="2">2×</option>
</select>
<span id="clock"></span>
<strong id="phase"></strong>
<output id="error"></output>
</div>
<footer>
<label><input type="checkbox" id="ghost" checked> Overlay</label>
<label><input type="checkbox" id="trail" checked> Trails</label>
<span id="files"></span>
<small>Space · play/pause &nbsp; ← → · step</small>
</footer>
<script>
"use strict";
const clips=CLIPS_JSON;
const el=id=>document.getElementById(id);
let clip,stage,n,k,timer;
const ink='#162b43', ghost='#41516a', green='#137053', pale='#dcf4e9';
const step=el('step'), menu=el('clip');
for (const item of clips) menu.add(new Option(item.name));

function draw(ctx,i) {
  const {color,refs,angles,h}=clip, ref=el('ghost').checked?refs[i]:null;
  const start=Math.max(0,k-Math.max(4,Math.round(.35/clip.dt)));
  ctx.clearRect(0,0,600,h);
  function circle([x,y],r,fill,edge,width=4) {
    ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2);
    if(fill){ ctx.fillStyle=fill; ctx.fill(); }
    if(edge){ ctx.lineWidth=width; ctx.strokeStyle=edge; ctx.stroke(); }
  }
  function line(points,c,w) {
    ctx.beginPath(); ctx.moveTo(...points[0]); for(const p of points.slice(1))ctx.lineTo(...p);
    ctx.strokeStyle=c; ctx.lineWidth=w; ctx.stroke();
  }
  function trail(pts,c) {
    if(!el('trail').checked)return;
    ctx.globalAlpha=.45; line(pts.slice(start,k+1),c,6); ctx.globalAlpha=1;
  }
  if(!clip.centers){
    const c=[300,300], bob=t=>[300+238*Math.sin(t),300+238*Math.cos(t)];
    circle(c,238,null,'#dce4ec',3); circle([300,62],42,pale,green);
    trail(angles[i].map(bob),color[i]);
    if(ref!==null) {
      const q=bob(angles[ref][k]);
      ctx.setLineDash([12,9]); line([c,q],ghost,4); circle(q,30,null,ghost); ctx.setLineDash([]);
    }
    const p=bob(angles[i][k]);
    line([c,p],color[i],14); circle(c,19,ink); circle(c,8,'white');
    circle(p,30,color[i],ink); circle(p,8,'white');
    return;
  }
  const {centers,pusher,offsets,radius:r,pusherRadius:s}=clip;
  const gate=clip.walls.length>0;
  function body(j) {
    const [x,y]=centers[j][k], c=Math.cos(angles[j][k]), d=Math.sin(angles[j][k]);
    return offsets.map(([a,b])=>[x+a*c+b*d,y+b*c-a*d]);
  }
  function solid(pts,c,edge) {
    for(const p of pts)circle(p,gate?r:r+4,edge);
    for(const p of pts)circle(p,gate?Math.max(0,r-3):r,c);
  }
  for(const [left,y0,right,y1] of clip.walls){
    ctx.fillStyle='#ffd7ad';ctx.fillRect(left,y0,right-left,y1-y0);
    ctx.lineWidth=2;ctx.strokeStyle='#c04914';ctx.strokeRect(left+1,y0+1,right-left-2,y1-y0-2);
  }
  solid(clip.goal,pale,green);
  trail(centers[i],color[i]); trail(pusher[i],ink);
  solid(body(i),color[i],ink); circle(centers[i][k],6,'white');
  circle(pusher[i][k],s,ink,'white',3); circle(pusher[i][k],.30*s,'white');
  if(ref!==null) {
    const overlay=document.createElement("canvas");
    overlay.width=600;overlay.height=h;
    const base=ctx;
    ctx=overlay.getContext('2d'); ctx.setLineDash([11,7]);
    const q=body(ref);
    for(const p of q)circle(p,gate?Math.max(0,r-2.5):r+2,null,ghost,5);
    ctx.globalCompositeOperation="destination-out";
    for(const p of q)circle(p,gate?Math.max(0,r-5):r,ink);
    ctx.globalCompositeOperation="source-over";
    circle(pusher[ref][k],gate?Math.max(0,s-2.5):s+2,null,ghost,5);
    base.drawImage(overlay,0,0);
  }
}
function seek(t) {
  k=Math.max(0,Math.min(t,n));step.value=k;stage.forEach(draw);
  el('clock').textContent='Step '+k+' / '+n+'   ·   '+(k*clip.dt).toFixed(2)+' s';
  el('phase').textContent=clip.phases[k]||'';
  el('error').textContent=clip.errors?'Prediction error    '+clip.errors[k]:'';
}
function pause() {clearTimeout(timer); timer=null; el('play').textContent='Play'}
function play(){
  if(timer){pause();return;}
  if(k===n)seek(0);
  el('play').textContent='Pause';
  function tick(){
    if(k===n){pause();return;}
    timer=setTimeout(()=>{seek(k+1);tick()},1000*clip.dt/Number(el('speed').value));
  }
  tick();
}
function load(i){
  pause(); i=(i+clips.length)%clips.length; menu.selectedIndex=i; clip=clips[i];
  el('count').textContent=(i+1)+' / '+clips.length;
  step.max=n=clip.angles[0].length-1;
  el('speed').value=n*clip.dt<.5?'.125':n*clip.dt<2?'.25':'1';
  el('panels').replaceChildren();el('files').replaceChildren();
  stage=clip.labels.map((label,j)=>{
    const panel=document.createElement('section'), tag=document.createElement('strong');
    tag.textContent=label;tag.style.color=clip.color[j];
    const key=document.createElement('div'), ref=clip.refs[j];
    key.className=ref===null?'key goal':'key'; key.textContent=ref===null?'Goal':clip.labels[ref];
    const canvas=document.createElement('canvas');canvas.width=600;canvas.height=clip.h;
    panel.append(tag,key,canvas);el('panels').append(panel); return canvas.getContext('2d');
  });
  for(const [name,url] of Object.entries(clip.files)){
    const a=document.createElement('a');a.textContent=name.toUpperCase();a.href=url;
    a.target='_blank';a.rel='noopener';el('files').append(a,' ');
  }
  seek(0);
}
el('play').onclick=play;
el('prev').onclick=()=>{pause();seek(k-1)};
el('plus').onclick=()=>{pause();seek(k+1)};
el('back').onclick=()=>load(menu.selectedIndex-1);
el('next').onclick=()=>load(menu.selectedIndex+1);
menu.onchange=()=>load(menu.selectedIndex);
step.oninput=()=>{pause();seek(Number(step.value))};
el('trail').onchange=el('ghost').onchange=()=>seek(k);
document.onkeydown=e=>{
  if(['SELECT','INPUT','BUTTON'].includes(e.target.tagName)||e.metaKey||e.ctrlKey||e.altKey)return;
  if(e.code==='Space'){e.preventDefault();play()}
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){pause();seek(k+(e.key==='ArrowRight'?1:-1))}
};
load(0);
</script>
</html>
"""
