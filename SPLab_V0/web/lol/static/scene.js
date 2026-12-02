import {
  ACESFilmicToneMapping, Color, DirectionalLight, FogExp2, HemisphereLight,
  PCFSoftShadowMap, PointLight, Scene as World, WebGLRenderer,
} from "three";
import {Camera,DEFAULT_DISTANCE,FOV,PITCH} from "./camera.js";
import {Arena} from "./arena.js";
import {cameraShake,jumpHeight} from "./animation.js";
import {Fighter} from "./fighter.js";
import {TEAM,renderOverlay} from "./overlay.js";
import {WorldEffects,drawChampionEffects} from "./world-effects.js";
import {circlePoints,drawEffects,drawMarker,drawMissile,drawTether,warning} from "./effects.js";
import {attackRangeDetails,bodyRadius,targetsEnemy} from "./controls.js";
import {clamp} from "./mesh.js";

export class Scene {
  constructor(canvas,overlay,invalidate) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.centerOn([0,0]);
    this.camera = new Camera();
    this.world = new World();
    this.world.background = new Color(0x0f1923);
    this.world.fog = new FogExp2(0x111c27,.00017);
    const renderer = this.renderer = new WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
    renderer.toneMapping = ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.10;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFSoftShadowMap;
    canvas.dataset.pitch = String(PITCH);
    canvas.dataset.fov = String(FOV);

    // 3-point Summoner's Rift daylight + cool rim lighting so painted LoL textures pop cleanly
    const sky = new HemisphereLight(0xd4ebff,0x646c59,1.75);
    const sun = new DirectionalLight(0xfff1d6,2.45);
    sun.position.set(-460,1180,-420);
    sun.castShadow = true;
    Object.assign(sun.shadow.camera,{left:-1300,right:1300,top:1300,bottom:-1300,far:3200});
    sun.shadow.mapSize.set(2048,2048);
    sun.shadow.normalBias = 3.5;
    sun.shadow.bias = -.00015;
    const rimLight = new DirectionalLight(0x88bfff,0.92);
    rimLight.position.set(520,640,680);

    this.light = new PointLight(0xff7d45,0,420,1.4);
    this.world.add(sky,sun,rimLight,this.light);
    this.arena = new Arena(this.world,invalidate);
    this.ground = new WorldEffects(this.world,2);
    this.effects = new WorldEffects(this.world,11);
    this.fighters = [0,1].map(seat=>new Fighter(seat,this.world,invalidate));
  }
  centerOn(pos) { this.liveCenter = [...pos]; }
  point(x,y) {
    const rect = this.canvas.getBoundingClientRect();
    return this.camera.ground(x-rect.left,y-rect.top);
  }
  pan(cursor,bounds,seconds,radius,distance) {
    const x = cursor[0]-bounds.left, y = cursor[1]-bounds.top;
    if (x<0 || y<0 || x>bounds.width || y>bounds.height) return false;
    const edge = clamp(Math.min(bounds.width,bounds.height)*.032,15,31);
    const side = (pos,span)=>pos<edge ? (1-pos/edge)**1.6*-1
      : pos>span-edge ? ((pos-span+edge)/edge)**1.6 : 0;
    const dx = side(x,bounds.width), dy = side(y,bounds.height);
    if (!dx && !dy) return false;
    const step = 1030*seconds*(distance/DEFAULT_DISTANCE)/Math.max(1,Math.hypot(dx,dy));
    const [px,py] = [this.liveCenter[0]+dx*step,this.liveCenter[1]+dy*step];
    const scale = Math.max(1,Math.hypot(px,py)/radius);
    this.centerOn([px/scale,py/scale]);
    return true;
  }
  draw(frame,mode,{follow,distance,ghost,marker,attackAim,cursor,now}) {
    const {width:w,height:h} = this.canvas.getBoundingClientRect();
    if (w<=0 || h<=0) return;
    const dpr = Math.min(2,devicePixelRatio || 1);
    if (this.w!==w || this.h!==h || this.dpr!==dpr) {
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(w,h,false);
      this.w=w;
      this.h=h;
      this.dpr=dpr;
    }
    const radius = frame?.radius ?? 1000, players = frame?.players;
    this.arena.setRadius(radius);
    let center = [0,0];
    if (mode==="live" && players) {
      if (follow) this.centerOn(players[0].pos);
      center = this.liveCenter;
    } else if (mode==="replay" && players && follow) {
      center = players[0].pos.map((v,i)=>(v+players[1].pos[i])/2);
    }
    const cam = this.camera;
    cam.update(w,h,center,distance,frame ? cameraShake(frame) : [0,0]);
    const g = this.ground, fx = this.effects;
    g.begin(cam.eye.position,frame?.t ?? 0);
    fx.begin(cam.eye.position,frame?.t ?? 0);
    this.light.intensity = 0;
    let lifts, configs;
    if (frame) {
      const [own,other] = players;
      for (const bush of frame.bushes ?? []) {
        const edge = circlePoints(bush.center,bush.radius,64);
        g.surface(edge,"#356f45",null,.58);
        g.stroke(edge,"#88bf6c",.85,3);
      }
      const aimed = attackAim && mode==="live";
      const concealed = mode==="live" && other.visible===false;
      const highlighted = aimed && !concealed && other.hp>0 && !(other.untargetable>0);
      const locked = highlighted && cursor && targetsEnemy(this.point(...cursor),other,true);
      if (aimed) {
        const {radius,baseRadius,bonus} = attackRangeDetails(own,other,own.champion ?? frame.champion);
        if (bonus>.01) g.stroke(circlePoints(own.pos,baseRadius,80),"#98cfff",.55,1.5,true,[1]);
        const edge = circlePoints(own.pos,radius,96);
        g.stroke(edge,"#52c4ff",.30,6.5);
        g.stroke(edge,"#c2f6ff",.95,2.2);
      }
      if (highlighted) {
        const pulse = .5+.5*Math.sin(now*.012);
        const red = circlePoints(other.pos,bodyRadius(other),64);
        g.stroke(red,"#f3142d",locked ? .58+.22*pulse : .44,locked ? 10 : 6);
        g.stroke(red,locked ? "#ff9575" : "#ff454c",.95,locked ? 3.2+pulse : 2.4);
      }
      this.canvas.dataset.target = highlighted ? (locked ? "locked" : "highlighted") : "";
      lifts = players.map(unit=>jumpHeight(unit,unit.timings?.cc ?? frame.timings?.cc));
      for (const [seat,unit] of players.entries()) {
        const lift = lifts[seat], body = bodyRadius(unit);
        const fighter = this.fighters[seat];
        fighter.update(unit,players[1-seat],frame,lift,highlighted && seat===1,locked);
        if (seat===1 && concealed) {
          fighter.anchor.visible = false;
          continue;
        }
        // Soft contact shadow + crisp LoL team circle + subtle facing chevron
        g.surface(circlePoints(unit.pos,body*(.92-lift*.003),32),"#070c12",null,.46-lift*.002);
        const boundary = circlePoints(unit.pos,body,56);
        g.stroke(boundary,TEAM[seat],.28,5);
        g.stroke(boundary,TEAM[seat],.85,2.1);
        const face = unit.face ?? [1,0];
        const fa = Math.atan2(face[1],face[0]);
        const tip = [unit.pos[0]+Math.cos(fa)*(body+13),unit.pos[1]+Math.sin(fa)*(body+13),2.2];
        const fl = [unit.pos[0]+Math.cos(fa-.22)*(body+1),unit.pos[1]+Math.sin(fa-.22)*(body+1),2.2];
        const fr = [unit.pos[0]+Math.cos(fa+.22)*(body+1),unit.pos[1]+Math.sin(fa+.22)*(body+1),2.2];
        g.surface([tip,fl,fr],TEAM[seat],null,.72);

        const style = fighter.config.vfx;
        if (fighter.config.id==="aatrox") {
          if (unit.q_zone) warning(g,unit.q_zone,clamp(1-unit.cast_left/(unit.cast_time || .6)),style);
          // Older replays may have the impact shape without a matching event.
          if (unit.impact && !frame.effects.some(e=>e.type==="q_impact" && e.seat===seat && e.impactShape))
            warning(g,unit.impact,1,style,true);
        }
        if (unit.w_aim && fighter.config.id==="aatrox") {
          const [dx,dy] = unit.w_aim;
          const px = -dy, py = dx, range = 825, halfW = 80;
          const end = [unit.pos[0]+dx*range,unit.pos[1]+dy*range,2.2];
          g.segment([unit.pos[0],unit.pos[1],2.2],end,"#eb908c",.72,3.2);
          for (const s of [-1,1]) {
            g.segment([unit.pos[0]+px*halfW*s,unit.pos[1]+py*halfW*s,2.2],
              [end[0]+px*halfW*s,end[1]+py*halfW*s,2.2],"#c8526e",.44,2);
          }
          g.stroke([[end[0]-dx*26+px*halfW,end[1]-dy*26+py*halfW,2.2],end,
            [end[0]-dx*26-px*halfW,end[1]-dy*26-py*halfW,2.2]],"#ffaca6",.80,3,false);
        }
        if (unit.r_left>0 && fighter.config.id==="aatrox") {
          g.stroke(circlePoints(unit.pos,body+38),style.blood,.66,8);
          g.stroke(circlePoints(unit.pos,body+44),style.warm,.58,2.5);
          for (let i=0;i<10;i++) {
            const a = i*Math.PI/5+frame.t*.94, r = body+43, [x,z] = unit.pos;
            const point = (radius,offset)=>[x+Math.cos(a+offset)*radius,z+Math.sin(a+offset)*radius,4];
            g.stroke([point(r,-.10),point(r+16,0),point(r,.10)],style.gold,.80,3,false);
          }
        }
      }
      if (ghost && mode==="live" && frame.delayed?.[0])
        g.stroke(circlePoints(frame.delayed[0],bodyRadius(own)),TEAM[0],.64,3,true,[5,6]);
      configs = this.fighters.map(fighter=>fighter.config);
      const styles = configs.map(config=>config.vfx);
      for (const chain of frame.tethers) {
        if (concealed && chain.seat===0) continue;
        drawTether(fx,chain,players[1-chain.seat].pos,styles[chain.seat]);
      }
      for (const missile of frame.missiles)
        if (!missile.kind || missile.kind==="aatrox_w") drawMissile(fx,missile,styles[missile.seat]);
      const concealedSeat = concealed ? 1 : null;
      drawEffects(fx,frame,styles,concealedSeat);
      drawChampionEffects(g,fx,frame,concealedSeat);
      configs.forEach((config,seat)=>config.drawEffects?.(fx,frame,seat));
      const burst = frame.effects.find(e=>e.age<.24 &&
        ["q_impact","r_cast","flash_cast","passive_hit","w_pull","skill_impact"].includes(e.type));
      if (burst) {
        const [x,z] = burst.to && burst.type==="flash_cast" ? burst.to : burst.pos;
        this.light.position.set(x,64,z);
        this.light.color.set(burst.type==="flash_cast" ? 0xffd57a : (styles[burst.seat]?.warm ?? 0xff6b47));
        this.light.intensity = 15500*(1-burst.age/.24)**2;
      }
    } else {
      this.canvas.dataset.target = "";
      for (const fighter of this.fighters) fighter.anchor.visible = false;
    }
    for (const p of this.arena.lanterns) {
      fx.dot(p,"#ffad4d",30,.40);
      fx.dot(p,"#fff0bd",12,.55);
    }
    if (marker) drawMarker(g,marker);
    g.finish();
    fx.finish();
    this.renderer.render(this.world,cam.eye);
    const heads = frame ? this.fighters.map(fighter=>fighter.headPosition()) : null;
    renderOverlay(this.overlay,frame,cam,configs,mode,heads);
  }
}
