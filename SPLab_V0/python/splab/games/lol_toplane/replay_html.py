"""Record omniscient spectator frames and play them offline in an HTML5 canvas."""

import argparse
import json
from pathlib import Path

from . import Batch, Cmd, FIELDS, ITEMS, Kind, _toplane
from .bots import actions


def frame(batch, game=0):
    truth = batch.priv_obs()
    seat = 2 * game
    f, u = FIELDS["fighters"], FIELDS["entities"]
    champions = []
    for c in truth["fighters"][seat]:
        record = {key: round(float(c[f[key]]), 2) for key in (
            "x", "y", "hp", "max_hp", "gold", "cs", "level", "recall", "q_stage", "cast", "aim_x", "aim_y", "ult"
        )}
        record["items"] = [int(i) for i in c[f["slot0"]:f["slot0"] + 6] if i >= 0]
        champions.append(record)
    entities = [[round(float(e[u[key]]), 2) for key in ("kind", "side", "x", "y", "hp", "max_hp", "radius", "radius_y")]
                for e in truth["entities"][seat, truth["entity_mask"][seat]]]
    return dict(**batch.status(game), champions=champions, entities=entities)


def write_replay(path, frames):
    if not frames:
        raise ValueError("A replay needs at least one frame")
    data = dict(frames=frames, map=_toplane.MAP, items=[i["name"] for i in ITEMS],
                kinds={k.name: k.value for k in Kind}, q=Cmd.Q)
    content = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path = Path(path)
    path.write_text(_HTML.replace("__DATA__", content), encoding="utf-8")
    return path


def play_replay(path, *, seed=0, max_time=900, start_level=1):
    batch = Batch(seed=seed, max_time=max_time, start_level=start_level)
    frames = [frame(batch)]
    while frames[-1]["result"] == "playing":
        batch.batch_step(actions(batch.obs()))
        frames.append(frame(batch))
    write_replay(path, frames)
    return batch.status()


_HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Top lane · Match replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10191e;color:#ecf0e9;font:16px system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:clamp(12px,3vw,38px)}header,nav,.boards{display:flex;align-items:center;justify-content:space-between;gap:14px}
h1{font:normal clamp(24px,4vw,42px) Georgia,serif;margin:0}header{margin-bottom:20px}
canvas{width:100%;height:clamp(225px,34vw,420px);display:block;background:#192a2b;border-radius:8px}
.boards{align-items:stretch;margin:18px 0}.board{flex:1;border-left:4px solid;padding:4px 12px;line-height:1.55}
#blue{border-color:#69bff4}#red{border-color:#ef896f}.items{color:#b9c7be;font-size:.88em}
nav{margin-top:16px;flex-wrap:wrap}input{flex:1;min-width:140px;accent-color:#d5bd80}
button,select{background:#233639;color:#eef4ed;border:1px solid #607470;border-radius:4px;padding:6px 12px}
output{font-variant-numeric:tabular-nums}p{margin:2px 0}
</style><main><header><h1>Top lane 1v1</h1><output id="result"></output></header>
<canvas aria-label="Top lane spectator replay"></canvas><nav><button id="play">Play</button>
<input id="scrub" type="range" min="0" value="0" aria-label="Replay position"><output id="clock"></output>
<select id="speed" aria-label="Playback speed"><option>1</option><option>2</option><option>4</option><option>8</option></select>
<label><input id="follow" type="checkbox"> Follow champions</label></nav>
<section class="boards"><div class="board" id="blue"></div><div class="board" id="red"></div></section></main>
<script id="match" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('match').textContent), frames=data.frames, map=data.map, K=data.kinds;
const byId=id=>document.getElementById(id), canvas=document.querySelector('canvas'), ctx=canvas.getContext('2d');
const scrub=byId('scrub'), play=byId('play'), follow=byId('follow');
scrub.max=frames.length-1;
const color=s=>s===1?'#69bff4':'#ef896f';
function path(pts,fill,stroke){
  ctx.beginPath(); pts.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y)); ctx.closePath();
  if(fill){ctx.fillStyle=fill;ctx.fill()} if(stroke){ctx.strokeStyle=stroke;ctx.stroke()}
}
function oval(x,y,rx,ry,fill){
  ctx.beginPath();ctx.ellipse(x,y,rx,ry,0,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill()
}
function bar(x,y,w,hp,max){
  ctx.fillStyle='#0d1619';ctx.fillRect(x-w/2,y,w,16);
  ctx.fillStyle='#d0e1a3';ctx.fillRect(x-w/2,y,w*Math.max(0,hp/max),16)
}
function telegraph(c){
  if(c.cast!==data.q) return;
  const [circle,lo,hi,a,b,edge,center,r,sweet]=map.q_shapes[c.q_stage];
  ctx.save();ctx.translate(c.x,c.y);ctx.rotate(Math.atan2(c.aim_y,c.aim_x));
  if(circle){oval(center,0,r,r,'#e6ae5f66');oval(center,0,sweet,sweet,'#eb755e99')}
  else {path([[lo,-a],[hi,-b],[hi,b],[lo,a]],'#e6ae5f66');
    const mid=a+(b-a)*(edge-lo)/(hi-lo);path([[edge,-mid],[hi,-b],[hi,b],[edge,mid]],'#eb755e99')}
  ctx.restore()
}
function render(){
  const f=frames[+scrub.value], [a,b]=f.champions, rect=canvas.getBoundingClientRect(), dpr=devicePixelRatio||1;
  canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);
  const span=follow.checked?Math.min(8600,Math.max(2300,Math.abs(a.x-b.x)+1400)):8600;
  const center=Math.min(4300-span/2,Math.max(-4300+span/2,(a.x+b.x)/2));
  const scale=Math.min(canvas.width/span,canvas.height/1350);
  ctx.setTransform(scale,0,0,-scale,canvas.width/2-center*scale,canvas.height/2);
  path([...map.upper,...[...map.lower].reverse()],'#495e4d','#70806a');
  for(const s of [1,-1]) oval(s*map.fountain_x,0,map.fountain_radius,map.fountain_radius,s===1?'#396577':'#705348');
  for(const [k,s,x,y,hp,max,r,ry] of f.entities){
    if(k===K.BUSH){oval(x,y,r,ry,'#284e38');oval(x,y+14,r*.91,ry*.65,'#386e46')}
    else if(k===K.TURRET){path([[x-90,y-90],[x+90,y-90],[x+85,y+55],[x,y+120],[x-85,y+55]],color(s));bar(x,y+150,240,hp,max)}
    else if(k>=K.MELEE && k<=K.CANNON){
      const size=k===K.CANNON?44:k===K.MELEE?29:22;oval(x,y,size,size,color(s));bar(x,y+size+10,66,hp,max)
    }else if(k===K.TETHER){oval(x,y,28,28,'#dec589')}
    else {const size=k===K.TOWER_SHOT?24:14;oval(x,y,size,size,k===K.W?'#efc76c':color(s))}
  }
  f.champions.forEach(telegraph);
  f.champions.forEach((c,i)=>{
    if(c.recall>0 || c.ult>0)oval(c.x,c.y,95,95,c.recall?'#a0e2dc':'#d19081');
    oval(c.x,c.y,68,68,'#1b2728');oval(c.x,c.y,54,54,color(i?-1:1));bar(c.x,c.y+95,180,c.hp,c.max_hp);
    const board=byId(i?'red':'blue');board.replaceChildren();
    for(const [line,cls] of [[(i?'Red':'Blue')+' · Aatrox · Lv '+c.level,''],
      [Math.ceil(c.hp)+' / '+Math.ceil(c.max_hp)+' HP · '+Math.floor(c.gold)+' gold · '+c.cs+' CS',''],
      [c.items.map(id=>data.items[id]).join(' · ') || 'Empty inventory','items']]){
      const p=document.createElement('p');p.textContent=line;p.className=cls;board.appendChild(p)}
  });
  byId('clock').textContent=f.time.toFixed(1)+' s';
  byId('result').textContent=f.result==='playing'?'Wave '+f.wave:
    (f.score===.5?'Draw':f.score===1?'Blue wins':'Red wins')+' · '+f.result.replaceAll('_',' ');
}
let active=false,last=0,elapsed=0;
function animate(ts){
  if(!active)return;
  if(last)elapsed+=(ts-last)*Number(byId('speed').value)/1000;last=ts;
  let i=+scrub.value;
  while(i+1<frames.length && elapsed>=frames[i+1].time-frames[i].time){
    elapsed-=frames[i+1].time-frames[i].time;i++
  }
  if(i!==+scrub.value){scrub.value=i;render()}
  if(i+1===frames.length){active=false;play.textContent='Play'}else requestAnimationFrame(animate)
}
play.onclick=()=>{active=!active;play.textContent=active?'Pause':'Play';last=elapsed=0;
  if(active){if(+scrub.value===frames.length-1)scrub.value=0;render();requestAnimationFrame(animate)}};
scrub.oninput=()=>{last=elapsed=0;render()};follow.onchange=render;window.onresize=render;render();
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--max-time", type=float, default=900)
    cli.add_argument("--start-level", type=int, default=1)
    args = cli.parse_args()
    print(play_replay(args.output, seed=args.seed, max_time=args.max_time, start_level=args.start_level))
