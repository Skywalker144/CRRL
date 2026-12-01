import {blade, champion, column, gem, hoop, joint, plate} from "./rig.js";

export const ahri = champion({
  id:"ahri", name:"阿狸", nameEn:"Ahri", emblem:"✺", palette:["#16485d","#83598d","#7de3d1"],
  hip:91, neck:67, shoulder:24, armHeight:43, legGap:15, targetHeight:145,
  hover:3, attackSpeed:.74,
  skills:["摄魂夺魄","欺诈宝珠","妖异狐火","魅惑妖术","灵魄突袭","闪现"], durations:{Q:7,W:9,E:12,R:140},
  vfx:{blood:"#47a9af",warm:"#5ff2dc",gold:"#db96f9",pale:"#f6ffea",lock:"#f489d7"},
  build({root,torso,neck,arms,legs,skin}) {
    column(torso,skin.body,0,23,0,22,31,48,6);
    column(torso,skin.metal,0,44,0,24,29,14,7);
    gem(neck,skin.metal,0,10,0,18,1);
    hoop(neck,skin.light,0,10,8,15,2.4,9);
    plate(neck,skin.dark,0,7,14,24,6,6);
    for (const arm of arms) column(arm,skin.metal,0,-20,0,9,6,45,6);
    for (const leg of legs) {
      column(leg,skin.dark,0,-31,0,10,8,61,6);
      plate(leg,skin.metal,0,-76,10,21,19,47);
    }
    const cloak = [-1,0,1].map(side=>{
      const jointed = joint(torso,side*17,40,-15);
      blade(jointed,side===0 ? skin.team : skin.body,0,-35,-14,13,50,7);
      return jointed;
    });
    const lantern = joint(root,44,132,33);
    gem(lantern,skin.light,0,0,0,18,1);
    hoop(lantern,skin.metal,0,0,0,23,2.5,5).rotation.y = .8;
    return ({time,unit,state,action})=>{
      cloak.forEach((panel,i)=>{
        panel.rotation.x = -.39+.13*Math.sin(time*5+i)+.45*(state==="e");
        panel.rotation.z = (i-1)*(.15+.08*Math.sin(time*5));
      });
      lantern.position.set(47+16*Math.cos(time*2.4),136+8*Math.sin(4*time)+36*action,37+15*Math.sin(time*2.4)+26*action);
      lantern.rotation.y = time*.89;
      skin.light.emissiveIntensity = unit.r_charges>0 ? .99 : .53;
    };
  },
});
