import {
  BoxGeometry, Color, CylinderGeometry, DoubleSide, Group, IcosahedronGeometry, Mesh,
  MeshBasicMaterial, MeshStandardMaterial, OctahedronGeometry, Quaternion, SphereGeometry, Vector3,
} from "three";
import {clamp,mix,solid} from "../mesh.js";

const asset = name => `/static/champions/art/${name}.svg`;
const blade = (material,points) => solid(material,points,[0,2,1,0,3,2,0,1,4,1,2,4,2,3,4,3,0,4]);

function joint(parent,x=0,y=0,z=0) {
  const part = new Group();
  part.position.set(x,y,z);
  parent.add(part);
  return part;
}
function mesh(parent,geometry,material,x,y,z) {
  const part = new Mesh(geometry,material);
  part.position.set(x,y,z);
  part.castShadow = true;
  parent.add(part);
  return part;
}
function box(parent,material,x,y,z,w,h,d) {
  return mesh(parent,new BoxGeometry(w,h,d),material,x,y,z);
}
function plate(parent,material,x,y,z,w,h,d) {
  const part = mesh(parent,new IcosahedronGeometry(1,0),material,x,y,z);
  part.scale.set(w,h,d);
  return part;
}

function makeFighter(tint) {
  const root = new Group();
  const torso = joint(root,0,92);
  const steel = new MeshStandardMaterial({color:0x3f454d,metalness:.58,roughness:.37,flatShading:true});
  const slate = new MeshStandardMaterial({color:0x1d2630,metalness:.39,roughness:.63,flatShading:true});
  const copper = new MeshStandardMaterial({color:0x9d7050,metalness:.62,roughness:.41,flatShading:true});
  const enamel = new MeshStandardMaterial({color:tint,emissive:tint,emissiveIntensity:.42,metalness:.35,roughness:.48});
  const core = new MeshStandardMaterial({color:0x72afbb,emissive:0x2c8789,emissiveIntensity:.7});
  const wingInk = new MeshStandardMaterial({color:0x7f263a,emissive:0x602039,emissiveIntensity:.5,
    roughness:.52,side:DoubleSide,transparent:true,opacity:.79,depthWrite:false});
  const ember = new MeshBasicMaterial({color:0xffbf77});
  const belt = box(torso,copper,0,3,0,50,13,32);
  belt.rotation.y = .08;
  plate(torso,slate,0,25,-3,41,40,25);
  plate(torso,steel,0,45,3,43,37,23);
  plate(torso,copper,0,43,20,21,26,7);
  plate(torso,enamel,0,49,24,10,16,5);
  for (const side of [-1,1]) {
    for (let row=0;row<3;row++) {
      const scale = box(torso,row===0?copper:slate,side*(18+row*2),26-row*13,3,18,12,44-row*4);
      scale.rotation.z = side*(.25+row*.07);
    }
  }

  const head = joint(torso,0,72,1);
  mesh(head,new CylinderGeometry(14,18,31,6),steel,0,14,0);
  plate(head,slate,0,12,11,17,17,11);
  for (const side of [-1,1]) {
    const horn = mesh(head,new CylinderGeometry(1.5,8,30,5),copper,side*14,31,-1);
    horn.rotation.z = -side*.43;
    const visor = box(head,enamel,side*5,16,17,9,3,2);
    visor.rotation.z = side*.14;
  }

  const arms = [], legs = [], wings = [];
  for (const side of [-1,1]) {
    const hip = joint(root,side*17,93,0);
    const knee = joint(hip,0,-44,0);
    const foot = joint(knee,0,-41,0);
    legs.push({hip,knee,foot});
    plate(hip,slate,0,-19,0,15,26,16);
    plate(hip,steel,0,-19,6,13,22,13);
    plate(knee,copper,0,0,8,13,12,12);
    plate(knee,steel,0,-22,0,14,27,14);
    box(foot,slate,0,1,9,24,15,35);
    box(foot,copper,0,1,26,21,11,6);

    const shoulder = joint(torso,side*32,48,0);
    const elbow = joint(shoulder,0,-31,0);
    const hand = joint(elbow,0,-28,0);
    arms.push({shoulder,elbow,hand});
    const pauldron = plate(shoulder,steel,side*4,4,-1,22,22,25);
    pauldron.rotation.z = side*.4;
    plate(shoulder,copper,side*11,9,-1,13,14,22);
    plate(shoulder,enamel,side*14,7,5,9,4,17);
    plate(shoulder,slate,0,-20,0,12,20,13);
    plate(elbow,steel,0,-13,0,14,19,15);
    plate(hand,slate,0,0,0,10,11,11);

    const wing = joint(torso,side*17,55,-18);
    wing.visible = false;
    wings.push(wing);
    for (const [a,b,c] of [
      [[14,12,-6],[118,75,-42],[60,42,-20]],
      [[40,14,-14],[158,53,-80],[118,75,-42]],
      [[48,1,-14],[171,11,-104],[158,53,-80]],
      [[29,-13,-11],[119,-30,-94],[141,7,-77]],
    ]) {
      const vertices = [a,b,c].map(([x,y,z])=>[x*side,y,z]);
      wing.add(solid(wingInk,vertices,[0,1,2]));
      const edge = solid(copper,[vertices[0],vertices[1],[b[0]*side,b[1]-4,b[2]+2]],[0,1,2,2,1,0]);
      wing.add(edge);
    }
  }

  const grip = joint(arms[1].hand,0,0,5);
  box(grip,slate,0,0,-5,9,10,34);
  box(grip,copper,0,0,15,52,13,9).rotation.y = .18;
  mesh(grip,new OctahedronGeometry(9),enamel,0,0,-22);
  grip.add(blade(steel,[[-17,0,19],[19,0,19],[27,0,158],[0,0,189],[0,8,116]]));
  grip.add(blade(copper,[[-17,0,19],[0,0,189],[-20,0,158],[-10,0,45],[0,5,116]]));
  const rune = solid(core,[[0,9,29],[7,8,93],[0,5,170],[-5,6,111]],[0,1,3,1,2,3]);
  grip.add(rune);
  const sparks = Array.from({length:8},()=>mesh(grip,new SphereGeometry(1,5,4),ember,0,0,0));
  sparks.forEach(spark=>spark.castShadow=false);
  const fire = new Color(0xff5435), cold = new Color(0x2c8789);
  const contact = new Vector3(), handWorld = new Vector3(), directionToContact = new Vector3();
  const contactRotation = new Quaternion(), swordAxis = new Vector3(0,0,1);

  return {
    root, head, feet:legs.map(leg=>leg.foot),
    pose({unit,state,time,phase,sequence,charged,distance}) {
      const swing = state.startsWith("attack");
      const winding = swing && unit.aa_windup > 0;
      const running = state === "run";
      const q = state.startsWith("q");
      const airborne = state === "airborne";
      const stride = running ? Math.sin(time*13.9)*.62 : 0;
      const dash = state === "e";
      const dead = state === "death";
      const direction = sequence%2===0 ? 1 : -1;
      const aim = Math.atan2(-32,Math.max(100,distance-48));
      const inhale = .018*Math.sin(time*3.5);
      torso.rotation.set(dead ? -1.28 : airborne ? -.54*Math.sin(phase*Math.PI)-.22
        : dash ? .55 : swing ? (winding ? -.13*phase : .27*(1-phase)) : q ? -.2*Math.sin(phase*Math.PI) : inhale,
      swing ? direction*(winding ? -.47*phase : .32*(1-phase)) : q ? (phase-.5)*.32 : -stride*.14,
      airborne ? .24*Math.sin(phase*Math.PI) : stride*.06);
      torso.position.y = dead ? 41 : 92+(running ? 5*Math.abs(stride) : 0);
      head.rotation.x = q ? -.21 : airborne ? -.20 : .06;
      for (const [i,{hip,knee,foot}] of legs.entries()) {
        hip.rotation.x = (i ? stride : -stride) + (airborne ? -.57+i*.27 : dash ? -.24 : dead ? 1.04 : 0);
        knee.rotation.x = (running ? Math.max(0,(i ? -stride : stride))*.88 : 0)+(airborne?.36:dead?.55:.06);
        foot.rotation.x = -hip.rotation.x*.22;
      }
      for (const [i,{shoulder,elbow}] of arms.entries()) {
        shoulder.rotation.set((i ? -stride : stride)*.67-.12,0,(i ? 1 : -1)*.16);
        elbow.rotation.x = -.32;
      }
      const {shoulder,elbow,hand} = arms[1];
      shoulder.position.z = 0;
      shoulder.rotation.y = 0;
      grip.position.set(0,0,5);
      grip.rotation.set(state==="idle" ? -.17 : -.55,.54,-.30);
      hand.position.set(0,-28,0);
      if (swing) {
        const empowered = state==="attack_passive";
        if (winding) {
          shoulder.rotation.set(-.60-phase*(empowered?1.80:.90),direction*(-.77*phase),.23);
          elbow.rotation.x = -.32-phase*.69;
          grip.rotation.set(empowered ? -.9-.54*phase : -.4,aim,.13);
        } else {
          const follow = Math.min(1,phase*1.6);
          const scale = root.getWorldScale(contact).x;
          const reach = clamp(distance/scale-220,25,102);
          shoulder.position.z = (reach-35)*(1-follow)*.72;
          shoulder.rotation.set(-1.26+follow*.65,aim+follow*direction*(empowered?.26:1.55),.06);
          elbow.rotation.x = -.30+.26*follow;
          hand.position.z = (reach-35)*(1-follow)*.28;
          grip.rotation.set(empowered ? 1.73+follow*.39 : 1.46+follow*.23,aim,-follow*direction*.39);
          if (phase<.34) {
            const blend = 1-phase/.34;
            const reachLimit = unit.aa_edge_range ?? (empowered ? 225 : 175)+(unit.body ?? 65);
            root.localToWorld(contact.set(0,76,clamp(distance,45,reachLimit)/scale));
            hand.worldToLocal(contact);
            directionToContact.copy(contact).sub(grip.position);
            const correction = Math.max(-22,directionToContact.length()-189);
            directionToContact.normalize();
            handWorld.copy(grip.position).addScaledVector(directionToContact,correction);
            grip.position.lerp(handWorld,blend);
            contactRotation.setFromUnitVectors(swordAxis,directionToContact);
            grip.quaternion.slerp(contactRotation,blend);
          }
        }
      } else if (q) {
        const strike = phase > .73 ? (phase-.73)/.27 : 0;
        const twist = {q1:-.32,q2:-.86,q3:.51}[state];
        shoulder.rotation.set(-2.35+2*strike,twist*(1-strike),.28);
        elbow.rotation.x = -.68+.52*strike;
        grip.rotation.set(-.62+1.75*strike,-twist*strike,.06);
        arms[0].shoulder.rotation.x = -1.2+strike*.85;
      } else if (airborne) {
        shoulder.rotation.x = -1.54;
        arms[0].shoulder.rotation.z = -1.13;
      } else if (state === "w" || state === "r_cast") {
        arms[0].shoulder.rotation.x = -1.65*Math.sin(phase*Math.PI);
        if (state==="r_cast") shoulder.rotation.z = .6*Math.sin(phase*Math.PI);
      }
      const ultimate = unit.r_left > 0;
      for (const [i,wing] of wings.entries()) {
        wing.visible = ultimate;
        wing.rotation.y = (i ? 1 : -1)*(.22+.17*Math.sin(time*6));
        wing.rotation.z = (i ? -1 : 1)*(.11+.17*Math.cos(time*6));
      }
      core.emissive.copy(charged?fire:cold);
      core.color.copy(core.emissive);
      core.emissiveIntensity = charged ? 1.15+.25*Math.sin(time*22) : .5;
      for (const [i,spark] of sparks.entries()) {
        const t = (time*(1.05+i*.07)+i*.29)%1;
        spark.visible = charged;
        spark.position.set((i%2?1:-1)*(7+t*17),8+t*21,25+(i*43)%138+t*14);
        spark.scale.setScalar(mix(3.7,.2,t));
      }
    },
  };
}

export const aatrox = {
  id:"aatrox", name:"亚托克斯", nameEn:"Aatrox", level:6, attackSpeed:.71528625, targetHeight:172,
  createFallback:makeFighter,
  animations:{
    idle:["idle","idle1"],run:["run","run1"],attack_1:["attack_1","attack1"],
    attack_2:["attack_2","attack2"],attack_passive:["attack_passive","crit","critattack"],
    q1:["q1","spell1a","spell1"],q2:["q2","spell1b"],q3:["q3","spell1c"],
    w:["w","spell2"],e:["e","spell3"],r_cast:["r_cast","spell4"],
    airborne:["airborne","knockup"],death:["death","death1"],
  },
  portrait:asset("portrait"),
  abilities:{
    Q:{label:"暗裔利刃",icons:[asset("q1"),asset("q2"),asset("q3")],timing:"q",duration:10},
    W:{label:"恶火束链",icons:[asset("w")],field:"w_cd",timing:"w",duration:18},
    E:{label:"暗影冲决",icons:[asset("e")],field:"e_cd",timing:"e",duration:9},
    R:{label:"大灭",icons:[asset("r")],field:"r_cd",timing:"r",duration:120},
    F:{label:"闪现",icons:[asset("f")],field:"flash_cd",timing:"f",duration:300},
    P:{label:"赐死剑气",icons:[asset("p")],field:"passive_cd",timing:"p",duration:18.47},
  },
  vfx:{blood:"#b32c51",warm:"#ff734e",gold:"#ffca72",pale:"#fff1c3",lock:"#ff363d"},
};
