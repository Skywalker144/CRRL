import {blade, champion, column, gem, hoop, joint, plate} from "./rig.js";

export const jayce = champion({
  id:"jayce", name:"杰斯", nameEn:"Jayce", emblem:"ϟ", palette:["#314362","#8c7483","#b0daff"],
  hip:87, neck:64, shoulder:34, armHeight:41, legGap:21, targetHeight:158,
  hover:0, attackSpeed:.74,
  skills:["海克斯电容","电能震荡","超能电荷","加速之门","墨丘利之锤","闪现"],
  altSkills:["海克斯电容","苍穹之跃","闪电领域","雷霆一击","墨丘利之炮","闪现"],
  durations:{Q:8,W:13,E:16,R:6}, altDurations:{Q:12,W:10,E:18},
  vfx:{blood:"#463ca0",warm:"#78a6ff",gold:"#bfa8f1",pale:"#eef6ff",lock:"#9d83fc"},
  build({torso,neck,arms,legs,skin}) {
    plate(torso,skin.body,0,29,0,55,61,37);
    plate(torso,skin.metal,-8,36,19,26,34,14).rotation.z = -.38;
    gem(torso,skin.light,12,36,24,12);
    column(neck,skin.dark,0,9,0,16,15,28,8);
    plate(neck,skin.light,0,10,13,26,5,6);
    for (const arm of arms) {
      blade(arm,skin.metal,0,3,0,17,25,22);
      plate(arm,skin.body,0,-18,1,18,32,19);
    }
    for (const leg of legs) {
      column(leg,skin.body,0,-23,0,13,10,49);
      plate(leg,skin.metal,0,-58,4,23,41,27);
      plate(leg,skin.dark,0,-77,13,25,13,49);
    }
    const launcher = joint(arms[1],0,-34,15);
    plate(launcher,skin.dark,0,0,23,27,27,68);
    for (const side of [-1,1]) {
      plate(launcher,skin.metal,side*15,0,42,8,35,91);
      plate(launcher,skin.light,side*15,5,87,7,4,13);
    }
    hoop(launcher,skin.light,0,0,68,13,2.5,7);
    const gauntlets = arms.map(arm=>{
      const guard = joint(arm,0,-32,4);
      plate(guard,skin.dark,0,-7,4,29,37,32);
      plate(guard,skin.metal,0,-10,18,36,37,12);
      blade(guard,skin.light,0,-11,25,10,13,4);
      return guard;
    });
    return ({state,unit,action,time})=>{
      const close = unit.form===1;
      launcher.visible = !close;
      gauntlets.forEach(part=>{ part.visible = close; });
      if (!close) arms[1].rotation.x = -.17-action*.44;
      if (close && state.startsWith("q")) for (const arm of arms) arm.rotation.x = -2.1*action;
      skin.light.emissiveIntensity = unit.w_charges>0 ? 1.38+.34*Math.sin(17*time) : .60;
    };
  },
});
