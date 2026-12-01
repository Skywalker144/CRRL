import {champion, column, gem, hoop, joint, plate} from "./rig.js";

export const renekton = champion({
  id:"renekton", name:"雷克顿", nameEn:"Renekton", emblem:"◉", palette:["#79502e","#3b534d","#ffb753"],
  hip:83, neck:64, shoulder:39, armHeight:34, legGap:23, targetHeight:162,
  hover:0, attackSpeed:.73, skills:["怒之领域","暴君狂击","冷酷捕猎","横冲直撞","终极统治","闪现"],
  durations:{Q:7,W:16,E:16,R:120},
  vfx:{blood:"#a1562c",warm:"#f8a644",gold:"#f4df85",pale:"#fff4cd",lock:"#ff603f"},
  build({torso,neck,arms,legs,skin}) {
    column(torso,skin.body,0,30,0,30,43,60,8);
    column(torso,skin.metal,0,13,0,45,44,17,8);
    column(neck,skin.dark,0,-3,21,24,20,20,7).rotation.x = Math.PI/2;
    hoop(neck,skin.metal,0,-3,32,18,4,8);
    gem(neck,skin.light,0,-3,32,13,1);
    for (const [i,arm] of arms.entries()) {
      column(torso,skin.dark,(i?1:-1)*29,50,-22,9,14,29,6);
      column(arm,skin.metal,0,-3,0,17,22,30,7);
      plate(arm,skin.body,0,-32,9,38,36,48);
      hoop(arm,skin.light,0,-32,31,15,4,7);
    }
    for (const leg of legs) {
      column(leg,skin.dark,0,-27,0,11,10,49);
      column(leg,skin.metal,0,-49,6,14,17,35);
      plate(leg,skin.metal,0,-69,13,31,20,54);
    }
    const flywheel = joint(torso,0,31,-30);
    hoop(flywheel,skin.light,0,0,-6,28,4,6);
    for (let i=0;i<4;i++) {
      plate(flywheel,skin.metal,0,0,-7,6,49,8).rotation.z = i*Math.PI/4;
    }
    return ({time,unit,state,action})=>{
      flywheel.rotation.z = time*(unit.r_left>0 ? 3.8 : 1.4);
      torso.scale.set(1+action*(state.startsWith("q") ? .12 : 0),1,1);
      skin.light.emissiveIntensity = unit.resource>=50 ? 1.65+.5*Math.sin(12*time) : .58;
    };
  },
});
