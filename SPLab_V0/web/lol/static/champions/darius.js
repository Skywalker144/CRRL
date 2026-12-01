import {blade, champion, column, joint, plate} from "./rig.js";

export const darius = champion({
  id:"darius", name:"德莱厄斯", nameEn:"Darius", emblem:"⚑", palette:["#661e42","#ad725b","#ff7d9b"],
  hip:97, neck:61, shoulder:35, armHeight:42, legGap:18, targetHeight:168,
  hover:0, attackSpeed:.73, skills:["出血","大杀四方","致残打击","无情铁手","诺克萨斯断头台","闪现"],
  durations:{Q:6.5,W:5,E:26,R:120},
  vfx:{blood:"#8d2445",warm:"#f4516b",gold:"#e8a870",pale:"#ffd9e9",lock:"#ff5272"},
  build({torso,neck,arms,legs,skin}) {
    column(torso,skin.body,0,24,0,35,24,51,5);
    plate(torso,skin.metal,0,32,24,32,37,11).rotation.z = -.23;
    column(neck,skin.dark,0,10,0,18,15,28,5);
    plate(neck,skin.light,0,9,15,25,3,4);
    for (const [i,arm] of arms.entries()) {
      blade(arm,skin.metal,0,2,0,i ? 21 : 15,22,23);
      column(arm,skin.body,0,-25,2,11,9,38);
    }
    for (const leg of legs) {
      column(leg,skin.dark,0,-29,0,13,11,55);
      plate(leg,skin.metal,0,-68,3,22,34,24);
      plate(leg,skin.body,0,-86,8,24,18,39);
    }
    const pennant = joint(torso,-21,26,-26);
    column(pennant,skin.metal,0,19,0,3,3,57);
    blade(pennant,skin.team,-13,23,0,19,19,4).rotation.z = -.62;
    const hook = joint(arms[1],0,-45,12);
    column(hook,skin.dark,0,22,0,5,5,112).rotation.x = .63;
    blade(hook,skin.metal,0,66,28,12,48,17).rotation.x = .8;
    blade(hook,skin.light,0,53,53,4,24,10).rotation.x = .76;
    return ({state,time,phase,unit})=>{
      pennant.rotation.z = .11*Math.sin(time*6);
      hook.rotation.set(state==="r_cast" ? -1.5*phase : .28,0,state.startsWith("q") ? 3.4*phase : 0);
      skin.light.emissiveIntensity = unit.buff_active ? 1.7+.3*Math.sin(12*time) : .5;
    };
  },
});
