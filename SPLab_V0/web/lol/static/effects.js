import {attackRangeDetails,bodyRadius} from "./controls.js";
import {jumpHeight} from "./animation.js";

const TAU = Math.PI*2;
const GROUND_HEIGHT = 1.25;
const WARM = "#fa7f62", GOLD = "#ffd394", BLOOD = "#bd4567", PALE = "#e5eafc";
const GREEN = "#94f5aa", MAGIC = "#e381da";
const at = (a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);
const add = (p,x,y,z=0)=>[p[0]+x,p[1]+y,z];
const polar = (p,r,a,z=0)=>add(p,Math.cos(a)*r,Math.sin(a)*r,z);

export function circlePoints(center,r,steps=48,z=3.1) {
  return Array.from({length:steps},(_,i)=>polar(center,r,i*TAU/steps,z));
}

export function warning(g,shape,charge,{blood,warm,gold},impact=false) {
  const ground = p=>[p[0],p[1],GROUND_HEIGHT];
  const poly = shape.poly?.map(ground) ?? circlePoints(shape.center,shape.radius,96,GROUND_HEIGHT);
  const sweet = shape.sweet?.map(ground) ?? (shape.center
    ? circlePoints(shape.center,shape.sweet_radius,96,GROUND_HEIGHT) : poly);
  if(impact) {
    g.surface(poly,blood,null,.26*charge,2,0);
    g.surface(sweet,warm,null,.22*charge,2,0);
    g.boundary(poly,warm,.80*charge,3.2);
    g.boundary(sweet,gold,.66*charge,2.6);
    return;
  }
  g.surface(poly,"#6d243d",null,.26,2,0);
  g.surface(sweet,blood,null,.26+.38*charge,2,0);
  g.sweep(poly,charge,warm,shape.center && ground(shape.center));
  g.boundary(poly,warm,.78,2.6);
  g.boundary(sweet,gold,.62,2.0);
}

export function drawTether(g,chain,target,{blood:BLOOD,warm:WARM,gold:GOLD,pale:PALE}) {
  const t = Math.min(1,Math.max(0,chain.progress ?? (1-chain.left/1.5)));
  const poly = chain.poly.map(point=>add(point,0,0,GROUND_HEIGHT));
  g.surface(poly,"#6a2846",null,.26+.22*t,2,0);
  g.boundary(poly,"#e2687e",.92,2.2);
  const inner = poly.map(p=>at(p,add(chain.anchor,0,0,GROUND_HEIGHT),.035+t*.32));
  g.boundary(inner,"#ef866e",.42+.36*t,1.2);
  const mid = at(chain.anchor,target,.5);
  const a0 = add(chain.anchor,0,0,10), a1 = add(mid,0,0,26*(1-t)+8), a2 = add(target,0,0,34);
  g.segment(a0,a1,BLOOD,.82,7+t*2);
  g.segment(a1,a2,WARM,.82+t*.16,6.5+t*2);
  g.segment(a0,a1,PALE,.62,2.2);
  g.segment(a1,a2,GOLD,.72,2.2);
  const length = Math.hypot(target[0]-chain.anchor[0],target[1]-chain.anchor[1]);
  const links = Math.min(18,Math.floor(length/28));
  for (let i=1;i<links;i++) {
    const u = i/links;
    const p = u<.5 ? at(a0,a1,u*2) : at(a1,a2,(u-.5)*2);
    g.dot(p,i%2 ? GOLD : WARM,12,.72);
  }
}
export function drawMissile(g,m,{blood:BLOOD,warm:WARM,gold:GOLD,pale:PALE}) {
  const [x,y]=m.pos, [dx,dy]=m.dir;
  const halfW = Math.min(34,Math.max(18,(m.width ?? 80)*.34));
  const point = (a,b,z=24)=>[x+dx*a-dy*b,y+dy*a+dx*b,z];
  for (let j=4;j>=0;j--) {
    g.segment(point(-42*j,0),point(-42*j-54,0),j<2?WARM:BLOOD,.74-j*.12,11-j*1.2);
    if (j<3) {
      g.dot(point(-42*j-24,0),GOLD,11-j*2,.68-j*.15);
      g.segment(point(-42*j-10,halfW*.55),point(-42*j-32,-halfW*.55),GOLD,.68-j*.16,2.2);
    }
  }
  g.dot(point(14,0),BLOOD,halfW*1.1,.52);
  g.surface([point(42,0),point(-14,-halfW),point(-4,0),point(-14,halfW)],WARM,PALE,.98,1.5);
}

function spark(g,pos,t,color,count,phase=0,speed=115) {
  for(let i=0;i<count;i++) {
    const angle = i*2.39996+phase;
    const radius = t*speed*(.45+(i%7)*.13);
    const point = polar(pos,radius,angle,8+50*Math.sin(Math.PI*t)*(i%5+1)/5);
    const tail = polar(pos,Math.max(0,radius-8-12*t),angle,point[2]*.85);
    g.segment(tail,point,color,(1-t)**1.5,i%3===0?2.4:1.35);
  }
}
function ring(g,pos,size,t,color,thickness=2) {
  g.stroke(circlePoints(pos,size*(.34+.66*t),40),color,(1-t)**1.5,thickness);
}
function rootStar(g,pos,t) {
  const points = Array.from({length:12},(_,i)=>polar(pos,(i%2?24:95)*(.24+t*.77),i*TAU/12,16));
  g.surface(points,GOLD,PALE,(1-t)**1.5,2);
  spark(g,pos,t,GOLD,13,.9,170);
}
export function drawEffects(g,frame,styles,concealedSeat=null) {
  for(const e of frame.effects) {
    const age=e.age, phase=e.tick*.71, pos=e.pos;
    const {blood:BLOOD,warm:WARM,gold:GOLD,pale:PALE} = styles[e.seat];
    if(e.type==="flash_cast" && age<.48) {
      rootStar(g,e.from,age/.48);
      rootStar(g,e.to,age/.48);
    }
    if(e.type==="e_cast" && age<.38) {
      const t=age/.38;
      for(let i=0;i<3;i++) {
        const p=at(e.from,e.to,Math.max(0,t-i*.16));
        const alpha = .39*(1-t)*(1-i*.18);
        for (const [height,width] of [[31,30],[63,37],[103,24]]) {
          g.dot(add(p,0,0,height),BLOOD,width,alpha);
        }
        g.segment(add(p,0,0,46+i*9),add(e.to,0,0,26),WARM,.45*(1-t),4+i);
      }
    }
    if(e.type==="r_cast" && age<.72) {
      ring(g,pos,222,age/.72,BLOOD,4);
      ring(g,pos,162,age/.72,GOLD,1.8);
      spark(g,pos,age/.72,WARM,18,phase,235);
    }
    if(e.type==="q_impact" && age<.65) {
      if (e.impactShape && age<.28) warning(g,e.impactShape,1-age/.28,styles[e.seat],true);
      if (e.sweet && e.hit && 1-e.seat!==concealedSeat) airborne(g,e,frame,GOLD,PALE);
    }
    if(["w_hit","w_escape","w_pull"].includes(e.type) && age<.52) {
      const t=age/.52;
      spark(g,pos,t,e.type==="w_escape"?GOLD:WARM,10,phase,52);
      if(e.type==="w_pull") {
        g.segment(add(pos,0,0,22),add(e.to,0,0,18),BLOOD,(1-t)*.65,8*(1-t)+1);
        g.segment(add(pos,0,0,22),add(e.to,0,0,18),WARM,(1-t)*.82,1.6);
      }
    }
    if(e.type==="passive_hit" && age<.57) {
      const t=age/.57, mid=at(e.from,e.target,.72);
      g.segment(add(e.from,0,0,54),add(e.target,0,0,36),BLOOD,(1-t)*.65,16*(1-t)+2);
      g.segment(add(mid,0,0,63),add(e.target,0,0,43),PALE,(1-t)*.73,2.6);
      spark(g,pos,t,WARM,16,phase,60);
      if(e.passive_heal>0) {
        for(let i=0;i<9;i++) {
          const u=Math.max(0,(t-i*.024)/(1-i*.024));
          const p=at(e.target,e.from,u);
          const q=add(p,Math.sin(i*1.5)*36*Math.sin(u*Math.PI),0,48+65*Math.sin(u*Math.PI));
          g.dot(q,GREEN,7+(i%3)*4,1-u);
        }
      }
    }
    if(e.type==="aa_hit" && age<.35) {
      const t=age/.35;
      spark(g,pos,t,GOLD,12,phase,55);
      g.dot(add(pos,0,0,70),PALE,38*(1-t),1-t);
      for (const direction of [-1,1])
        g.segment(add(pos,-20,-8*direction,70-25*direction),
          add(pos,22,8*direction,70+25*direction),PALE,(1-t)**3,4.5);
    }
    if (e.type==="heal" && age<.48) {
      const t=age/.48;
      ring(g,pos,94,t,GREEN,4);
      for (let i=0;i<8;i++) {
        const p=polar(pos,53*(1-t),i*TAU/8+timeAngle(t),26+t*(106+i*5));
        g.dot(p,GREEN,10,(1-t)*.83);
      }
    }
  }
  for (const [i,p] of frame.players.entries()) {
    if (i===concealedSeat || p.attack_range_base>=400) continue;
    let swing = p.aa_swing;
    if (!swing) {
      const hit = frame.effects.find(e=>e.seat===i && ["aa_hit","passive_hit"].includes(e.type));
      if (hit?.target) {
        const origin = hit.from ?? p.pos;
        swing = {start:frame.t-hit.age,empowered:hit.type==="passive_hit",target:hit.target,origin,
          dir:[hit.target[0]-origin[0],hit.target[1]-origin[1]]};
      }
    }
    if (!swing) continue;
    const life = swing.empowered ? .29 : .22;
    const age = frame.t-swing.start;
    if (age<0 || age>life) continue;
    slash(g,p,frame.players[1-i],swing,age/life,styles[i]);
  }
}

function timeAngle(t) { return t*Math.PI*1.5; }

function airborne(g,event,frame,gold,pale) {
  const target = frame.players[1-event.seat];
  const duration = frame.timings?.cc ?? .25;
  const height = jumpHeight(target,duration);
  if (target.cc>0 && event.age<duration) {
    const alpha = Math.max(.15,1-event.age/duration);
    for (let ring=0;ring<3;ring++) {
      const points = Array.from({length:29},(_,i)=>
        polar(target.pos,58+ring*10,i*TAU/28+event.age*27+ring*1.8,
          23+height*.74+ring*23+i*.63));
      g.stroke(points,ring===0?gold:pale,alpha*.76,4-ring*.7,false);
    }
    for (let i=0;i<13;i++) {
      const a=i*TAU/13, r=41+i%4*16;
      g.segment(polar(target.pos,r,a,12+height*.18),polar(target.pos,r-6,a,44+height*.87),pale,alpha*.72,2.7);
    }
  } else if (event.age>=duration && event.age<duration+.26) {
    const t=(event.age-duration)/.26;
    for (let i=0;i<13;i++)
      g.dot(polar(target.pos,30+t*72,i*TAU/13+1,9+t*25),"#c3afa3",11+t*24,(1-t)**2*.48);
  }
}

function slash(g,p,other,swing,t,{blood,pale}) {
  const forward = Math.atan2(swing.dir[1],swing.dir[0]);
  const sign = p.attackSequence%2===0 ? 1 : -1;
  const origin = swing.origin ?? p.pos;
  const details = attackRangeDetails(p,other);
  const aatrox = !p.champion || p.champion==="aatrox";
  const measured = swing.reach ?? details.radius;
  const reach = !aatrox ? measured : !swing.empowered ? details.baseRadius
    : measured>details.baseRadius ? measured : details.baseRadius+50;
  const contact = Math.hypot(swing.target[0]-origin[0],swing.target[1]-origin[1])-bodyRadius(other);
  const range = Math.min(reach,contact);
  if (!(range>0)) return;
  const outer=[],inner=[];
  for (let i=0;i<=24;i++) {
    const u = i/24;
    const width = Math.sin(u*Math.PI)**.74*Math.min(range,swing.empowered?86:55);
    if (swing.empowered) {
      const tilt = -.53+u*1.48+t*.54;
      const point = angle=>polar(origin,Math.cos(angle)*range,forward,91+Math.sin(angle)*range*.65);
      outer.push(point(tilt));
      inner.push(polar(origin,Math.cos(tilt)*(range-width),forward+.22*Math.sin(u*Math.PI),81+Math.sin(tilt)*range*.48));
    } else {
      const angle = forward + sign*(1.24*(u-1)+t*1.19);
      const height = 78+sign*53*(u-.5)+20*Math.sin(u*Math.PI);
      outer.push(polar(origin,range,angle,height));
      inner.push(polar(origin,range-width,angle,height-width*.22));
    }
  }
  const fade = (1-t)**1.4;
  g.ribbon(inner,outer,pale,blood,fade*.96);
}

export function floatingNumbers(g,frame) {
  for(const e of frame.effects) {
    if(e.age>.85) continue;
    const t=e.age/.85, a=Math.min(1,(1-t)*2.2);
    const z=146+150*t-69*t*t;
    const physical=e.type==="true_dmg" ? 0 : e.physical ?? e.damage;
    if(physical>=.5) g.number(add(e.pos,-16,-7,z),e.sweet ? `✦ ${Math.round(physical)}` : Math.round(physical),
      e.sweet ? GOLD : WARM,a,e.sweet?21:15);
    if(e.magic>=.5) g.number(add(e.pos,30,8,z+10),Math.round(e.magic),MAGIC,a,15);
    const trueDamage = e.amount ?? e.damage ?? 0;
    if(e.type==="true_dmg" && trueDamage>=.5)
      g.number(add(e.pos,5,-14,z+16),Math.round(trueDamage),"#ffffff",a,23);
    if(e.type==="heal" && e.amount>=.5) g.number(add(e.pos,23,16,z+20),`+${Math.round(e.amount)}`,GREEN,a,14);
  }
}

export function drawMarker(g,marker) {
  const t = Math.max(0,Math.min(1,(marker.until-performance.now())/480));
  if (marker.kind==="target") {
    ring(g,marker.point,135,1-t,"#ff4548",6);
    return;
  }
  const attack = marker.kind==="attack_move";
  const color = attack ? "#ff5750" : "#9fe392";
  const size=22+58*t;
  const count=attack ? 4 : 3;
  for (let i=0;i<count;i++) {
    const a=i*TAU/count-Math.PI/2+(attack?Math.PI/4:0);
    g.stroke([polar(marker.point,size,a-.29),polar(marker.point,size-20,a),polar(marker.point,size,a+.29)],
      color,t,attack?5:3,false);
  }
}
