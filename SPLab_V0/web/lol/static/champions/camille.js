import {blade, champion, column, gem, hoop, joint, plate} from "./rig.js";

export const camille = champion({
  id:"camille", name:"卡蜜尔", nameEn:"Camille", emblem:"◇", palette:["#292c70","#89b4cf","#73edff"],
  hip:106, neck:56, shoulder:23, armHeight:36, legGap:17, targetHeight:155,
  hover:6, attackSpeed:.77,
  skills:["适应性防御","精准礼仪","战术横扫","钩索","海克斯最后通牒","闪现"], durations:{Q:7,W:12,E:16,R:140},
  vfx:{blood:"#2865b3",warm:"#5bd7ff",gold:"#9df0ff",pale:"#f3fbff",lock:"#7d79ff"},
  build({torso,neck,arms,legs,skin}) {
    blade(torso,skin.body,0,23,0,25,38,19);
    plate(torso,skin.metal,0,23,10,9,30,13);
    gem(neck,skin.dark,0,15,3,16);
    hoop(neck,skin.light,0,15,6,17,2,5).rotation.y = .2;
    for (const arm of arms) {
      column(arm,skin.metal,0,-18,0,7,4,42,5);
      column(arm,skin.dark,0,-34,2,10,8,22);
      gem(arm,skin.light,0,-47,5,8);
    }
    for (const leg of legs) {
      column(leg,skin.metal,0,-25,0,10,7,49,5);
      blade(leg,skin.body,0,-62,5,9,31,9);
      blade(leg,skin.light,0,-83,17,4,17,25).rotation.x = -.25;
    }
    const wings = [-1,1].map(side=>{
      const panel = joint(torso,side*13,35,-14);
      blade(panel,skin.team,side*11,2,-8,11,37,4).rotation.z = side*-.43;
      return panel;
    });
    return ({time,state,unit,action})=>{
      wings.forEach((wing,i)=>wing.rotation.z = (i ? 1 : -1)*(.11*Math.sin(time*5)+.55*action));
      if (unit.wall_hang) for (const arm of arms) arm.rotation.x = -2.4;
      if (unit.untargetable) neck.rotation.x = -.31;
      if (state.startsWith("attack") && unit.q2_ready) legs[1].rotation.x = -1.2*action;
      skin.light.emissiveIntensity = unit.q2_ready ? 1.8+.3*Math.sin(time*14) : .65;
    };
  },
});
