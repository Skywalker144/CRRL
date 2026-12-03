import {floatingNumbers} from "./effects.js";
import {bodyRadius} from "./controls.js";
import {clamp} from "./mesh.js";

const TAU = Math.PI*2;
export const TEAM = ["#4cb8ff","#ff595e"];

export function surface(canvas) {
  const {width,height} = canvas.getBoundingClientRect();
  const dpr = Math.min(2,devicePixelRatio || 1);
  const w = Math.max(1,Math.round(width*dpr)), h = Math.max(1,Math.round(height*dpr));
  if (canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,width,height);
  return [ctx,width,height];
}

function circle(ctx,x,y,r) {
  ctx.beginPath();
  ctx.arc(x,y,r,0,TAU);
}
function barAnchor(cam,p,head) {
  if (p.hp<=0) return null;
  const screen = cam.project(head);
  if (!screen) return null;
  const [x,y] = screen;
  const [headX,headZ,headY] = head;
  const end = cam.project([headX+.92*bodyRadius(p),headZ,headY]);
  const width = clamp(2*Math.abs((end?.[0] ?? x+30)-x),60,108);
  return {x,y:y-(p.resource_max>0 && p.resource_type!=="none" ? 19 : 14),width};
}

function drawStackPips(ctx,x,y,count,max,activeColor,fullColor) {
  const gap = 11, start = x - (max-1)*gap/2;
  for (let i=0;i<max;i++) {
    const dx = start + i*gap, dy = y - 10;
    ctx.beginPath();
    ctx.moveTo(dx,dy-5); ctx.lineTo(dx+4.2,dy);
    ctx.lineTo(dx,dy+4.2); ctx.lineTo(dx-4.2,dy);
    ctx.closePath();
    ctx.fillStyle = i<count ? (count>=max ? fullColor : activeColor) : "#2a202c";
    ctx.fill();
    ctx.strokeStyle = "#0c0f16";
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }
}

function healthBar(ctx,anchor,p,frame,config,seat,mode) {
  if (!anchor) return;
  const {x,y,width} = anchor;
  const left = x-width/2, h = 8.5;
  const maximum = p.hp_max ?? frame.hp_max ?? 1;
  const shields = [[p.shield_all,"#e8f7ff"],[p.shield_phys,"#ffaf63"],[p.shield_magic,"#ce90fb"]];
  const capacity = Math.max(maximum,p.hp+shields.reduce((total,[value])=>total+(value ?? 0),0));

  // Outer Hextech metallic frame
  ctx.fillStyle = "#070b12ee";
  ctx.fillRect(left-2.5,y-2.5,width+5,h+5);
  ctx.strokeStyle = "#c89b3caa";
  ctx.lineWidth = 1;
  ctx.strokeRect(left-2,y-2,width+4,h+4);

  // Depleted background + white recent-damage trail
  ctx.fillStyle = "#1c1f28";
  ctx.fillRect(left,y,width,h);
  ctx.fillStyle = "#f2eee6";
  ctx.fillRect(left,y,width*clamp((p.white??p.hp)/capacity),h);

  // LoL-authentic health gradient: vibrant emerald for own live seat, blue/crimson for replay/enemy
  const grad = ctx.createLinearGradient(0,y,0,y+h);
  if (mode==="live" && seat===0) {
    grad.addColorStop(0,"#5be882");
    grad.addColorStop(1,"#1d8f44");
  } else if (seat===0) {
    grad.addColorStop(0,"#5ec8ff");
    grad.addColorStop(1,"#2070b8");
  } else {
    grad.addColorStop(0,"#ff5a56");
    grad.addColorStop(1,"#b32024");
  }
  ctx.fillStyle = grad;
  ctx.fillRect(left,y,width*clamp(p.hp/capacity),h);

  let segment = p.hp;
  for (const [value,color] of shields) {
    if (!(value>0)) continue;
    ctx.fillStyle = color;
    ctx.fillRect(left+segment*width/capacity,y,value*width/capacity,h);
    segment += value;
  }

  // Crisp LoL 100-HP and 1000-HP segment ticks
  ctx.fillStyle = "#0c1017cc";
  for (let hp=100;hp<capacity;hp+=100) {
    const big = hp%1000===0;
    ctx.fillRect(left+hp*width/capacity,y,big ? 2 : 1,big ? h : h*.72);
  }

  // Resource bar (Mana / Energy / Fury)
  if (p.resource_max>0 && p.resource_type!=="none") {
    const level = clamp(p.resource/p.resource_max);
    const fury = p.resource_type==="fury";
    const full = fury && p.resource>=50;
    ctx.fillStyle = "#090d14";
    ctx.fillRect(left-2,y+h+2,width+4,5.5);
    ctx.fillStyle = full ? "#ff4636" : fury ? "#f0ae32" : p.resource_type==="energy" ? "#f9dc66" : "#3898ff";
    ctx.globalAlpha = full ? .84+.16*Math.sin(frame.t*15) : 1;
    ctx.fillRect(left,y+h+3,level*width,3.5);
    ctx.globalAlpha = 1;
    if (fury) {
      ctx.fillStyle = "#fff1c4";
      ctx.fillRect(left+width*.5-.5,y+h+3,1.2,3.5);
    }
  }

  // Gold-rimmed Hex Level badge
  ctx.beginPath();
  ctx.moveTo(left-21,y-5);
  ctx.lineTo(left-3.5,y-5);
  ctx.lineTo(left-3.5,y+9.5);
  ctx.lineTo(left-12.25,y+15);
  ctx.lineTo(left-21,y+9.5);
  ctx.closePath();
  ctx.fillStyle = "#101722";
  ctx.strokeStyle = "#c89b3c";
  ctx.lineWidth = 1.2;
  ctx.fill();
  ctx.stroke();
  ctx.font = "800 11px system-ui";
  ctx.textAlign = "center";
  ctx.fillStyle = "#f7e6bd";
  ctx.fillText(config.level,left-12.25,y+7.5);

  // Champion combat stack pips (Darius bleed, Talon wounds, Ekko resonance, Irelia fervor)
  const opponent = frame.players[1-seat];
  let pipOffset = 0;
  if (opponent.champion==="darius" && opponent.stacks>0) {
    drawStackPips(ctx,x,y,Math.min(5,opponent.stacks),5,"#ff4064","#ffb0be");
    pipOffset = 13;
  } else if (opponent.champion==="talon" && opponent.stacks>0) {
    drawStackPips(ctx,x,y,Math.min(3,opponent.stacks),3,"#e6485c","#ffd49e");
    pipOffset = 13;
  } else if (opponent.champion==="ekko" && opponent.stacks>0) {
    drawStackPips(ctx,x,y,Math.min(3,opponent.stacks),3,"#5cf0f5","#ffffff");
    pipOffset = 13;
  } else if (p.champion==="irelia" && p.stacks>0) {
    drawStackPips(ctx,x,y,Math.min(4,p.stacks),4,"#f5c46c","#fff3c4");
    pipOffset = 13;
  }

  // Crowd Control bar above head
  const pull = frame.effects.find(e=>e.type==="w_pull" && e.seat!==seat);
  const durationOf = (kind,fallback)=>frame.effects.find(e=>e.type===kind && e.seat!==seat)?.amount ?? fallback;
  const cc = [
    [p.charm,"♥ 魅惑",durationOf("charm",1.2),"#ff9dd5"], [p.stun,"眩晕",durationOf("stun",1.5),"#ffe07a"],
    [p.fear,"恐惧",durationOf("fear",1),"#d8b0ff"], [p.root,"禁锢",durationOf("root",1.2),"#9eeeff"],
    [p.knockback,"击退",durationOf("knockback",.48),"#c6ddff"],
    [p.cc,"击飞",p.timings?.cc || frame.timings?.cc || .25,"#fff6e7"],
    [p.pull ? Math.max(.03,.3-(pull?.age ?? 0)) : 0,"拉回",.3,"#efe8fb"],
    [p.slow,"减速",frame.timings?.tether ?? 1.5,"#c8e6ff"],
  ].find(([time])=>time>0);
  if (cc) {
    const [leftover,name,duration,color] = cc;
    const fraction = leftover/Math.max(.01,duration);
    ctx.strokeStyle = "#07090f";
    ctx.lineWidth = 3.5;
    ctx.font = "800 13px system-ui";
    ctx.strokeText(name,x,y-16-pipOffset);
    ctx.fillStyle = color;
    ctx.fillText(name,x,y-16-pipOffset);
    ctx.fillStyle = "#0b1019";
    ctx.fillRect(left-1,y-11-pipOffset,width+2,5);
    ctx.fillStyle = color;
    ctx.fillRect(left,y-10-pipOffset,width*clamp(fraction),3);
  }
}

export function minimapMetrics(w,h,radius,bottom) {
  const size = Math.min(76,w*.14,h*.20);
  const x = w-size-18, y = h-size-16-bottom;
  return {x,y,size,scale:size*.76/radius};
}

function minimap(ctx,w,h,radius,players,cam,bottom) {
  const {x,y,size,scale} = minimapMetrics(w,h,radius,bottom);
  ctx.save();
  circle(ctx,x,y,size);
  ctx.fillStyle = "#09101ae8";
  ctx.fill();
  ctx.strokeStyle = "#c89b3ccc";
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.clip();

  // Inner arena stone disk + turf margin
  circle(ctx,x,y,size*.88);
  ctx.fillStyle = "#1d3126";
  ctx.fill();
  circle(ctx,x,y,size*.76);
  ctx.fillStyle = "#3a4547";
  ctx.fill();
  ctx.strokeStyle = "#b89658aa";
  ctx.lineWidth = 1.2;
  ctx.stroke();

  for (const r of [.30,.55,.78]) {
    circle(ctx,x,y,size*.76*r);
    ctx.strokeStyle = "#c8b99438";
    ctx.stroke();
  }
  const view = [[0,0],[w,0],[w,h],[0,h]].map(p=>cam.ground(...p));
  if (view.every(Boolean)) {
    ctx.beginPath();
    view.forEach(([a,b],i)=>ctx[i===0?"moveTo":"lineTo"](x+a*scale,y+b*scale));
    ctx.closePath();
    ctx.fillStyle = "#f4dca01c";
    ctx.strokeStyle = "#f0deb2c8";
    ctx.lineWidth = 1.1;
    ctx.fill();
    ctx.stroke();
  }
  players?.forEach((p,i)=>{
    if (!p) return;
    const px = x+p.pos[0]*scale, py = y+p.pos[1]*scale;
    circle(ctx,px,py,5.2);
    ctx.fillStyle = "#070b12";
    ctx.fill();
    circle(ctx,px,py,4);
    ctx.fillStyle = TEAM[i];
    ctx.fill();
  });
  ctx.restore();
}

export function renderOverlay(canvas,frame,cam,configs,mode,heads) {
  const [ctx,w,h] = surface(canvas);
  const players = frame?.players.map((p,i)=>mode==="live" && i===1 && p.visible===false ? null : p);
  if (frame) {
    const anchors = players.map((p,i)=>p ? barAnchor(cam,p,heads[i]) : null);
    const [first,second] = anchors;
    if (first && second && Math.abs(first.x-second.x)<(first.width+second.width)/2+23) {
      const rear = first.y <= second.y ? first : second;
      const near = rear===first ? second : first;
      rear.y = Math.min(rear.y,near.y-42);
    }
    frame.players.forEach((p,i)=>healthBar(ctx,anchors[i],p,frame,configs[i],i,mode));
    floatingNumbers({
      number(point,text,color,alpha,size) {
        const p = cam.project(point);
        if (!p) return;
        ctx.globalAlpha = alpha;
        ctx.font = `800 ${size}px system-ui`;
        ctx.textAlign = "center";
        ctx.strokeStyle = "#100c14";
        ctx.lineWidth = 3.5;
        ctx.strokeText(text,...p);
        ctx.fillStyle = color;
        ctx.fillText(text,...p);
        ctx.globalAlpha = 1;
      },
    },frame);
  }
  const dock = mode==="live" && canvas.closest(":fullscreen,.immersive");
  minimap(ctx,w,h,frame?.radius ?? 1000,players,cam,dock ? dock.querySelector(".live-dock").offsetHeight : 0);
}
