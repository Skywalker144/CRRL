import {AnimationMixer, Box3, Color, Group, LoopOnce, LoopRepeat, Vector3} from "three";
import {clone} from "three/addons/utils/SkeletonUtils.js";
import {championFor,championModel} from "./champions/registry.js";
import {bodyRadius} from "./controls.js";
import {clamp} from "./mesh.js";

import {TEAM} from "./overlay.js";
const WHITE = new Color(0xffebdd);
const TARGET = new Color(0xff2435);
const STEALTH_TINT = new Color(0x52e0c4);
const PHASE_TINT = new Color(0xb7f2ff);
const RAGE_TINT = new Color(0xff4258);

export function combatPose(unit,other,frame,wasMoving=false) {
  const time = frame.t;
  const swing = unit.aa_swing;
  const sequence = unit.attackSequence ?? 0;
  const charged = Boolean(swing?.empowered || (unit.aa_empowered ?? (unit.passive_cd <= .01)));
  const speed = Math.hypot(...(unit.velocity ?? [0,0]));
  let state = "idle", phase = 0;
  if (unit.hp <= 0) {
    state = "death";
    phase = clamp((time-(unit.deathTime ?? time))/.58);
  } else if (unit.cc > 0) {
    state = "airborne";
    phase = 1-unit.cc/Math.max(.01,unit.timings?.cc ?? frame.timings?.cc ?? .25);
  } else if (unit.knockback>0) {
    state = "airborne";
    phase = 1-unit.knockback/.48;
  } else if (unit.cast === 3 || unit.impact) {
    state = `q${unit.cast === 3 ? (unit.q_stage ?? 1) : Math.max(1,(unit.q_stage ?? 2)-1)}`;
    if (unit.cast === 3) phase = .75*(1-unit.cast_left/(unit.cast_time || .60));
    else {
      const impact = frame.effects.find(e=>e.type==="q_impact" && e.seat===unit.seat);
      if (impact) state = `q${impact.stage}`;
      phase = .97+.03*clamp((impact?.age ?? 0)/.14);
    }
  } else if (unit.cast===4 || unit.cast===6) {
    state = unit.cast===4 ? "w" : "r_cast";
    phase = 1-unit.cast_left/(unit.cast_time || .25);
  } else if (unit.dash || unit.cast===5) {
    state = "e";
    phase = unit.cast===5 ? 1-unit.cast_left/(unit.cast_time || .3) : clamp(1-(unit.trail?.left ?? .25)/.3);
  } else if (unit.aa_windup > 0 || swing) {
    state = charged ? "attack_passive" : sequence%2===0 ? "attack_1" : "attack_2";
    phase = unit.aa_windup > 0 ? 1-unit.aa_windup/(unit.aa_windup_total || .276)
      : (time-swing.start)/(swing.end-swing.start || .32);
  } else if (speed > (wasMoving ? 10 : 22) || unit.pull) {
    state = "run";
  }
  const target = swing?.target ?? other.pos ?? unit.pos;
  const distance = Math.hypot(target[0]-unit.pos[0],target[1]-unit.pos[1])-bodyRadius(other);
  return {unit,state,time,phase:clamp(phase),sequence,charged,distance};
}

function addRim(material,uniforms) {
  if (!material.isMeshStandardMaterial && !material.isMeshPhongMaterial) return;
  material.onBeforeCompile = shader=>{
    Object.assign(shader.uniforms,uniforms);
    shader.fragmentShader = `
      uniform vec3 rimTint;
      uniform float rimStrength;
      uniform vec3 hitTint;
      uniform float hitStrength;
      uniform float ambientLift;
    ${shader.fragmentShader}`.replace("#include <opaque_fragment>",`
      float rim = pow(1.0 - max(dot(normal, normalize(vViewPosition)), 0.0), 2.2);
      outgoingLight += diffuseColor.rgb * ambientLift;
      outgoingLight += rimTint * rim * rimStrength;
      outgoingLight = mix(outgoingLight, hitTint, hitStrength);
      #include <opaque_fragment>
    `);
  };
}

const normClip = name => String(name ?? "").toLowerCase().replace(/[^a-z0-9]/g,"");

class ClipPlayer {
  constructor(root,clips,config,manifest) {
    this.mixer = new AnimationMixer(root);
    this.actions = new Map();
    const byExact = new Map(clips.map(clip=>[clip.name.toLowerCase(),clip]));
    const byNorm = new Map(clips.map(clip=>[normClip(clip.name),clip]));
    const normList = clips.map(clip=>[normClip(clip.name),clip]);
    const authored = manifest.animations ?? {};
    const states = new Set([...Object.keys(config.animations),...Object.keys(authored)]);
    const resolve = name=>{
      const exact = byExact.get(name.toLowerCase());
      if (exact) return exact;
      const key = normClip(name);
      if (!key) return null;
      return byNorm.get(key) ?? (key.length>2 ? normList.find(([k])=>k.endsWith(key))?.[1] : null);
    };
    for (const key of states) {
      const names = config.animations[key] ?? [key];
      const choices = typeof authored[key]==="string" ? [authored[key],...names] : names;
      const clip = choices.map(resolve).find(Boolean);
      if (clip) this.actions.set(key,this.mixer.clipAction(clip));
    }
    this.hasAnyClips = this.actions.size > 0;
  }
  pose({state,time,phase,unit}) {
    const action = this.actions.get(state) ?? this.actions.get("idle");
    if (!action) return false;
    const delta = time-(this.time ?? time);
    const seek = this.time==null || delta<0 || delta>.16;
    if (seek) {
      this.mixer.stopAllAction();
      this.action = null;
    }
    const loop = state==="idle" || state==="run" || !this.actions.has(state);
    if (this.action!==action) {
      action.reset().setEffectiveWeight(1);
      if (loop) {
        action.setLoop(LoopRepeat,Infinity);
        action.clampWhenFinished = false;
      } else {
        action.setLoop(LoopOnce,1);
        action.clampWhenFinished = true;
      }
      action.play();
      if (this.action) this.action.crossFadeTo(action,.10,false);
      this.action = action;
    }
    const duration = Math.max(.001,action.getClip().duration);
    if (loop) {
      if (seek || delta===0) {
        action.paused = true;
        action.time = ((time%duration)+duration)%duration;
        this.mixer.update(0);
      } else {
        action.paused = false;
        this.mixer.update(delta);
      }
    } else {
      if (!seek && delta>0) this.mixer.update(delta);
      action.paused = true;
      const progress = state.startsWith("attack") ? (unit.aa_windup > 0 ? phase*.43 : .43+phase*.57) : phase;
      action.time = Math.min(duration-.00001,Math.max(0,progress)*duration);
      this.mixer.update(0);
    }
    this.time = time;
    return true;
  }
}

function fitModel(model,targetHeight,{bottom,top,offset=new Vector3(),scale}) {
  const mount = new Group(), origin = new Group();
  origin.position.copy(offset);
  origin.position.y -= bottom;
  origin.add(model);
  mount.add(origin);
  mount.scale.setScalar(Number.isFinite(scale) && scale>0 ? scale : targetHeight/Math.max(.001,top-bottom));
  return mount;
}

export class Fighter {
  constructor(seat,scene,invalidate) {
    this.seat = seat;
    this.invalidate = invalidate;
    this.anchor = new Group();
    scene.add(this.anchor);
    this.worldHead = new Vector3();
    this.uniforms = {
      rimTint:{value:new Color(TEAM[seat])},
      rimStrength:{value:.38},
      hitTint:{value:WHITE},
      hitStrength:{value:0},
      ambientLift:{value:.14},
    };
    this.materials = [];
    this.toggleNodes = new Map();
    this.smooth = {rx:0,ry:0,rz:0,py:0,pz:0,yaw:null,lastTime:null,moving:false};
  }
  setChampion({id,config}) {
    if (this.id===id) return;
    this.id = id;
    this.toggleNodes.clear();
    this.smooth = {rx:0,ry:0,rz:0,py:0,pz:0,yaw:null,lastTime:null,moving:false};
    if (this.model) {
      const materials = new Set(), geometry = new Set();
      this.model.traverse(part=>{
        if (part.material) for (const item of [part.material].flat()) materials.add(item);
        if (!this.imported && part.geometry) geometry.add(part.geometry);
      });
      this.model.removeFromParent();
      materials.forEach(mat=>mat.dispose());
      geometry.forEach(shape=>shape.dispose());
    }
    this.config = config;
    this.rig = config.createFallback(TEAM[this.seat]);
    const {root,head=root,feet=[root]} = this.rig;
    root.updateWorldMatrix(true,true);
    // Anchor the overhead health bar stably at targetHeight so model animation never shakes the HUD.
    const top = new Box3().setFromObject(head,true).max.y;
    const bottom = Math.min(...feet.map(part=>new Box3().setFromObject(part,true).min.y));
    this.headNode = this.anchor;
    this.headPoint = new Vector3(0,config.targetHeight,0);
    this.setModel(fitModel(root,config.targetHeight,{bottom,top}),false);
    championModel(id).then(asset=>{
      if (!asset || this.id!==id || this.imported) return;
      const {data,manifest} = asset;
      const model = clone(data.scene);
      const transform = manifest.transform ?? {};
      model.rotation.y = Number.isFinite(transform.yaw) ? transform.yaw : 0;
      const hiddenNames = new Set((manifest.hiddenSubmeshes ?? []).map(n=>String(n).toLowerCase()));
      this.toggleNodes.clear();
      if (hiddenNames.size) {
        model.traverse(part=>{
          const lname = (part.name ?? "").toLowerCase();
          if (hiddenNames.has(lname)) {
            part.visible = false;
            this.toggleNodes.set(lname,part);
          }
        });
      }
      const offset = Array.isArray(transform.offset) && transform.offset.length===3 && transform.offset.every(Number.isFinite)
        ? new Vector3(...transform.offset) : new Vector3();
      let mount;
      if (transform.useOrigin && Number.isFinite(transform.scale) && transform.scale>0) {
        mount = fitModel(model,config.targetHeight,{
          bottom:0,top:config.targetHeight/transform.scale,offset,scale:transform.scale,
        });
      } else {
        const bounds = new Box3().setFromObject(model);
        if (bounds.isEmpty()) return;
        const center = bounds.getCenter(new Vector3());
        const {y:bottom} = bounds.min, {y:top} = bounds.max;
        mount = fitModel(model,config.targetHeight,{
          bottom,top,offset:offset.clone().sub(new Vector3(center.x,0,center.z)),scale:transform.scale,
        });
      }
      this.headNode = this.anchor;
      this.headPoint = new Vector3(0,config.targetHeight,0);
      this.baseScale = mount.scale.x;
      this.rig.root.visible = false;
      this.setModel(mount,true);
      this.clips = new ClipPlayer(model,data.animations,config,manifest);
      this.invalidate();
    });
  }
  headPosition() {
    const p = this.headNode.localToWorld(this.worldHead.copy(this.headPoint));
    return [p.x,p.z,p.y];
  }
  setModel(model,imported) {
    if (imported) this.fallback = this.model;
    else if (this.fallback) {
      this.fallback.removeFromParent();
      const geometry = new Set(), materials = new Set();
      this.fallback.traverse(part=>{
        if (part.geometry) geometry.add(part.geometry);
        if (part.material) materials.add(part.material);
      });
      geometry.forEach(shape=>shape.dispose());
      materials.forEach(mat=>mat.dispose());
      this.fallback = null;
    }
    this.imported = imported;
    this.model = model;
    this.baseScale = model.scale.x;
    this.clips = null;
    this.materials = [];
    this.anchor.add(model);
    const copies = new Map();
    const prepare = material=>{
      if (!imported) {
        addRim(material,this.uniforms);
        this.materials.push(material);
        return material;
      }
      if (!copies.has(material)) {
        const copy = material.clone();
        if (copy.isMeshStandardMaterial) {
          copy.roughness = Math.min(.92,Math.max(copy.roughness ?? .82,.78));
          copy.metalness = Math.min(copy.metalness ?? .05,.06);
        }
        addRim(copy,this.uniforms);
        copies.set(material,copy);
        this.materials.push(copy);
      }
      return copies.get(material);
    };
    model.traverse(part=>{
      if (!part.isMesh) return;
      if (imported) part.castShadow = true;
      part.material = Array.isArray(part.material) ? part.material.map(prepare) : prepare(part.material);
    });
  }
  applyProceduralMotion(pose,unit,dt,seek) {
    const m = this.model, s = this.baseScale || 1;
    const t = pose.time, p = pose.phase;
    let rx = 0, ry = 0, rz = 0, py = 0, pz = 0;
    const hover = (this.config?.hover ?? 0) >= 8 ? Math.sin(t*2.0)*3.5 + 8 : 0;
    py += hover;

    if (pose.state==="death") {
      const fall = Math.min(1,p*1.4);
      const ease = fall*fall*(3-2*fall);
      rx = -Math.PI*.48*ease;
      py = -12*ease;
    } else if (pose.state==="airborne") {
      rx = -.32*Math.sin(p*Math.PI)-.10;
    } else if (pose.state==="run") {
      rx = .08;
    } else if (pose.state.startsWith("attack")) {
      const sign = pose.state==="attack_2" ? -1 : 1;
      const wind = p<.42 ? p/.42 : 1-(p-.42)/.58;
      const strike = Math.sin(Math.min(1,Math.max(0,(p-.35)/.45))*Math.PI);
      ry = sign*(-.14*wind + .24*strike);
      rx = -.05*wind + .14*strike;
      pz = strike*(pose.charged ? 16 : 10);
    } else if (pose.state.startsWith("q")) {
      const surge = Math.sin(p*Math.PI);
      const heavy = pose.state==="q3" ? 1.25 : pose.state==="q2" ? 1.1 : 1;
      rx = (p<.55 ? -.12 : .18)*surge*heavy;
      ry = (pose.state==="q2" ? .24 : .12)*Math.sin(p*Math.PI);
      pz = 14*surge*heavy;
    } else if (pose.state==="w") {
      const pulse = Math.sin(p*Math.PI);
      rx = -.08*pulse;
      pz = 6*pulse;
    } else if (pose.state==="e") {
      const dash = Math.sin(p*Math.PI);
      rx = .18*dash;
      pz = 10*dash;
    } else if (pose.state==="r_cast") {
      const rise = Math.sin(p*Math.PI);
      rx = -.14*rise;
      py += 10*rise;
    }

    if (unit.channel>0) {
      rx = -.08;
    }

    const alpha = seek || dt<=0 ? 1 : 1-Math.exp(-16*dt);
    const sm = this.smooth;
    sm.rx += (rx-sm.rx)*alpha;
    sm.ry += (ry-sm.ry)*alpha;
    sm.rz += (rz-sm.rz)*alpha;
    sm.py += (py-sm.py)*alpha;
    sm.pz += (pz-sm.pz)*alpha;

    m.rotation.set(sm.rx,sm.ry,sm.rz);
    m.position.set(0,sm.py,sm.pz);
    m.scale.setScalar(s);
  }
  update(unit,other,frame,lift,aiming,locked) {
    this.setChampion(championFor(unit,frame));
    this.anchor.visible = Boolean(unit.pos);
    if (!unit.pos) return;
    const scale = bodyRadius(unit)/(unit.radius ?? 65);
    this.anchor.scale.setScalar(scale);
    this.anchor.position.set(unit.pos[0],lift,unit.pos[1]);

    const t = frame.t;
    const rawDt = this.smooth.lastTime == null ? 0 : t - this.smooth.lastTime;
    const seek = this.smooth.lastTime == null || rawDt < 0 || rawDt > .16;
    const dt = seek ? 0 : rawDt;
    this.smooth.lastTime = t;

    const speed = Math.hypot(...(unit.velocity ?? [0,0]));
    const face = speed <= 25 && unit.aa_swing?.dir ? unit.aa_swing.dir : (unit.face ?? [1,0]);
    const targetYaw = Math.atan2(...face);
    if (seek || this.smooth.yaw == null) {
      this.smooth.yaw = targetYaw;
    } else {
      const diff = Math.atan2(Math.sin(targetYaw-this.smooth.yaw),Math.cos(targetYaw-this.smooth.yaw));
      this.smooth.yaw += diff*(1-Math.exp(-22*dt));
    }
    this.anchor.rotation.y = this.smooth.yaw;

    const hit = frame.effects.find(e=>e.seat!==this.seat && e.age<.10 &&
      (["aa_hit","passive_hit","w_hit","w_pull","projectile_impact","true_dmg","shield_absorb"].includes(e.type)
        || e.type==="q_impact" && e.hit));
    this.uniforms.hitStrength.value = hit ? .72*(1-hit.age/.10) : 0;

    const stealth = unit.stealth>0 || unit.visible===false;
    const phased = unit.untargetable>0;
    const raging = (unit.champion==="darius" && unit.buff_active) || (unit.champion==="aatrox" && unit.r_left>0);
    if (aiming) {
      this.uniforms.rimTint.value.set(TARGET);
      this.uniforms.rimStrength.value = locked ? 2.5 : 1.5;
    } else if (phased) {
      this.uniforms.rimTint.value.set(PHASE_TINT);
      this.uniforms.rimStrength.value = 1.4;
    } else if (stealth) {
      this.uniforms.rimTint.value.set(STEALTH_TINT);
      this.uniforms.rimStrength.value = 1.1;
    } else if (raging) {
      this.uniforms.rimTint.value.set(RAGE_TINT);
      this.uniforms.rimStrength.value = .95+.35*Math.sin(frame.t*9);
    } else {
      this.uniforms.rimTint.value.set(TEAM[this.seat]);
      this.uniforms.rimStrength.value = .34;
    }
    this.uniforms.ambientLift.value = this.imported ? .16 : .06;

    // Opacity for stealth & untargetable phase states
    const targetOpacity = phased ? .34 : stealth ? .48 : 1;
    for (const mat of this.materials) {
      const wantTransparent = targetOpacity < .99;
      if (mat.transparent !== wantTransparent && mat.alphaMode !== "MASK") {
        mat.transparent = wantTransparent;
        mat.needsUpdate = true;
      }
      mat.opacity = targetOpacity;
    }

    // Dynamic submeshes (e.g., Aatrox Darkin Wings unfurl during World Ender R!)
    const wings = this.toggleNodes.get("wings");
    if (wings) {
      const show = unit.r_left > 0;
      wings.visible = show;
      if (show) {
        const beat = Math.sin(frame.t*7.5);
        wings.rotation.x = .08*beat;
        wings.scale.set(1+.04*beat,1,1);
      }
    }

    const pose = combatPose({...unit,seat:this.seat},other,frame,this.smooth.moving);
    this.smooth.moving = pose.state === "run";
    if (this.imported) {
      if (this.clips?.hasAnyClips) {
        this.clips.pose(pose);
        this.model.position.set(0,0,0);
        this.model.scale.setScalar(this.baseScale || 1);
        let targetRx = 0;
        if (pose.state==="airborne" && !this.clips.actions.has("airborne")) {
          targetRx = -.34*Math.sin(pose.phase*Math.PI)-.12;
        } else if (pose.state==="death" && !this.clips.actions.has("death")) {
          const fall = Math.min(1,pose.phase*1.4);
          targetRx = -Math.PI*.48*fall*fall*(3-2*fall);
        }
        const alpha = seek || dt<=0 ? 1 : 1-Math.exp(-16*dt);
        this.smooth.rx += (targetRx-this.smooth.rx)*alpha;
        this.model.rotation.set(this.smooth.rx,0,0);
      } else {
        this.applyProceduralMotion(pose,unit,dt,seek);
      }
    } else {
      this.rig.pose(pose);
    }
  }
}
