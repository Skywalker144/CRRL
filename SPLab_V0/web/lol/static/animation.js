const blend = (a,b,t) => a+(b-a)*t;
const vector = (a,b,t) => [blend(a[0],b[0],t),blend(a[1],b[1],t)];

function facing(a,b,t) {
  const delta = Math.atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1]);
  const angle = Math.atan2(a[1],a[0])+delta*t;
  return [Math.cos(angle),Math.sin(angle)];
}

function shape(from,to,t) {
  if (!from || !to) return from;
  if (from.poly && to.poly) {
    return {...from,poly:from.poly.map((p,i)=>vector(p,to.poly[i],t)),
            sweet:from.sweet?.map((p,i)=>to.sweet?.[i] ? vector(p,to.sweet[i],t) : p)};
  }
  return from.center && to.center ? {...from,center:vector(from.center,to.center,t)} : from;
}

function floorIndex(frames,time) {
  let lo = 0, hi = frames.length;
  while (lo+1 < hi) {
    const mid = (lo+hi)>>1;
    if (frames[mid].t <= time+1e-9) lo = mid;
    else hi = mid;
  }
  return lo;
}

const sequences = new WeakMap();
function posesThrough(frames,index) {
  let cache = sequences.get(frames);
  if (!cache) {
    cache = [];
    sequences.set(frames,cache);
  }
  for (let k=cache.length;k<=index;k++) {
    cache.push(frames[k].players.map((p,i)=>{
      const previous = cache[k-1]?.[i];
      const start = p.aa_swing?.start ?? previous?.start;
      const began = start!=null && start!==previous?.start;
      const sequence = (previous?.sequence ?? 0)+(began ? 1 : 0);
      const before = frames[k-1]?.players[i];
      // A hit may consume its range bonus before the current snapshot is written.
      const swing = began ? {origin:p.pos,reach:before?.aa_edge_range ?? p.aa_edge_range} : previous?.swing;
      const deathTime = p.hp<=0 ? previous?.deathTime ?? frames[k].t : undefined;
      return {start,sequence,deathTime,swing};
    }));
  }
  return cache[index];
}

export function sampleFrames(frames,time) {
  if (!frames.length) return null;
  const index = floorIndex(frames,time);
  const a = frames[index], b = frames[index+1] ?? a;
  const t = b.t > a.t ? Math.max(0,Math.min(1,(time-a.t)/(b.t-a.t))) : 0;
  const lag = Math.max(0,time-.36);
  const lagIndex = floorIndex(frames,lag);
  const past = frames[lagIndex], nextPast = frames[lagIndex+1] ?? past;
  const pastWeight = nextPast.t > past.t ? Math.min(1,(lag-past.t)/(nextPast.t-past.t)) : 0;
  const poses = posesThrough(frames,index);
  const players = a.players.map((p,i)=>{
    if (!p.pos) return p;
    const q = b.players[i].pos ? b.players[i] : p;
    const flash = !p.flash_used && q.flash_used;
    const sameCast = p.cast && p.cast === q.cast;
    const cc = p.cc ?? 0, nextCC = q.cc ?? 0;
    const ccContinues = cc > 0 && nextCC <= cc;
    const aaContinues = p.aa_windup > 0 && q.aa_windup <= p.aa_windup;
    const hp = blend(p.hp,q.hp,t);
    const white = Math.max(hp,blend(past.players[i].hp ?? hp,nextPast.players[i].hp ?? hp,pastWeight));
    return {...p,
      pos: flash ? p.pos : vector(p.pos,q.pos,t),
      velocity: vector(p.velocity ?? [0,0],q.velocity ?? [0,0],t),
      face:facing(p.face ?? [1,0],q.face ?? [1,0],t),
      hp, white,
      cc:ccContinues ? blend(cc,nextCC,t) : cc,
      attackSequence:p.aa_windup > 0 ? poses[i].sequence+1 : poses[i].sequence,
      deathTime:poses[i].deathTime,
      cast_left:sameCast ? blend(p.cast_left,q.cast_left,t) : p.cast_left,
      aa_windup:aaContinues ? blend(p.aa_windup,q.aa_windup,t) : p.aa_windup,
      aa_swing:p.aa_swing ? {...p.aa_swing,...poses[i].swing} : p.aa_swing,
      q_zone: sameCast && p.q_stage===q.q_stage && !flash ? shape(p.q_zone,q.q_zone,t) : p.q_zone,
    };
  });
  const interpolateObjects = (key, fn) => (a[key] ?? []).map(item=>{
    const next = b[key]?.find(x=>x.seat===item.seat && x.kind===item.kind
      && x.slot===item.slot && x.returning===item.returning);
    return next ? fn(item,next) : item;
  });
  const missiles = interpolateObjects("missiles",(x,y)=>({...x,pos:vector(x.pos,y.pos,t)}));
  const tethers = interpolateObjects("tethers",(x,y)=>({...x,left:blend(x.left,y.left,t),
    progress:x.progress == null || y.progress == null ? undefined : blend(x.progress,y.progress,t)}));
  const zones = interpolateObjects("zones",(x,y)=>({...x,pos:vector(x.pos,y.pos,t),
    dir:x.dir && y.dir ? facing(x.dir,y.dir,t) : x.dir,
    left:x.left == null || y.left == null ? x.left : blend(x.left,y.left,t),
    from:x.from && y.from ? vector(x.from,y.from,t) : x.from,
    to:x.to && y.to ? vector(x.to,y.to,t) : x.to}));
  const objects = interpolateObjects("objects",(x,y)=>({...x,pos:vector(x.pos,y.pos,t),
    to:x.to && y.to ? vector(x.to,y.to,t) : x.to,
    radius:x.radius == null || y.radius == null ? x.radius : blend(x.radius,y.radius,t),
    activate:x.activate == null || y.activate == null ? x.activate : blend(x.activate,y.activate,t),
    left:x.left == null || y.left == null ? x.left : blend(x.left,y.left,t)}));
  const effects = [];
  for (let k=index;k>=0 && time-frames[k].t<1.05;k--) {
    const eventFrame = frames[k], before = frames[k-1];
    for (const event of eventFrame.events ?? []) {
      const effect = {...event,age:Math.max(0,time-eventFrame.t),tick:eventFrame.tick};
      const caster = eventFrame.players[event.seat];
      if (event.type==="q_impact") effect.impactShape = caster?.impact;
      if (!effect.castZone && ["darius_q","darius_e","camille_w","renekton_q","akali_q","syndra_e","irelia_w"].includes(event.kind)) {
        // Cast zones vanish on the tick that resolves the skill.
        effect.castZone = before?.zones?.find(zone=>zone.seat===event.seat && zone.kind===event.kind);
      }
      if (event.kind==="camille_w" && !effect.castZone?.dir) {
        effect.castDirection = before?.players[event.seat]?.w_aim;
      }
      if (event.kind==="renekton_q") effect.ultimate = caster?.r_left>0;
      effects.push(effect);
    }
  }
  return {...a,t:time,players,missiles,tethers,zones,objects,effects};
}

export function jumpHeight(unit,airborne=.25) {
  const arc = (progress,height) => height*4*progress*(1-progress);
  if (unit.cc > 0) return arc(Math.min(1,.046+.954*Math.max(0,1-unit.cc/Math.max(.01,airborne))),129);
  if (unit.untargetable > 0 && unit.cast_time>0) return arc(1-unit.cast_left/unit.cast_time,210);
  if (unit.knockback > 0) return arc(Math.max(.06,1-unit.knockback/.48),53);
  if (unit.wall_hang) return 32;
  if (unit.champion==="darius" && unit.cast===6 && unit.cast_time>0)
    return arc(1-unit.cast_left/unit.cast_time,101);
  if (unit.champion==="jayce" && unit.form===1 && unit.dash)
    return arc(Math.min(1,Math.max(.04,1-(unit.trail?.left ?? .22)/.28)),83);
  if (unit.cast === 3 && unit.cast_time > 0) {
    const legacy = !unit.champion || unit.champion==="aatrox";
    if (legacy || unit.champion==="jayce" && unit.form===1)
      return arc(1-unit.cast_left/unit.cast_time,unit.q_stage===3 ? 78 : unit.q_stage===2 ? 62 : 52);
  }
  return 0;
}

export function cameraShake(frame) {
  const event = frame.effects?.find(e=>e.age<.18 && (e.type==="q_impact" && e.sweet
    || e.kind==="jayce_q" && e.sweet || e.kind==="darius_r"));
  if (!event) return [0,0];
  const fade = 4*(1-event.age/.18)**2;
  return [Math.sin(event.age*93)*fade,Math.sin(event.age*127)*fade*.5];
}
