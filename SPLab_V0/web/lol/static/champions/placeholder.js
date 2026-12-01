import {champion,column,gem,plate} from "./rig.js";

export function placeholder(id,name,nameEn,skills,palette,{
  fast=false,range=125,height=154,width=22,hover=0,details,
}={}) {
  return champion({
    id,name,nameEn,skills:[...skills,"闪现"],palette,range,
    emblem:name[0],hip:78,neck:49,shoulder:width+3,armHeight:34,legGap:15,
    targetHeight:height,hover,attackSpeed:fast ? .76 : .70,durations:{},
    vfx:{blood:palette[0],warm:palette[2],gold:"#f1d198",pale:"#dcf1ff",lock:palette[2]},
    build(rig) {
      const {torso,neck,arms,legs,skin} = rig;
      column(torso,skin.body,0,25,0,width,width*.68,50,6);
      gem(torso,skin.light,0,34,18,6);
      column(neck,skin.dark,0,10,0,11,12,23,8);
      plate(neck,skin.team,0,11,10,18,4,5);
      for (const arm of arms) column(arm,skin.metal,0,-14,0,7,6,35);
      for (const leg of legs) {
        column(leg,skin.body,0,-27,0,8,7,53);
        plate(leg,skin.dark,0,-63,4,16,19,26);
      }
      details?.(rig);
      return ({unit})=>{
        skin.light.emissiveIntensity = unit.hwei_book || unit.channel ? 1.6 : .63;
      };
    },
  });
}
