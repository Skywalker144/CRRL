import {placeholder} from "./placeholder.js";
import {plate} from "./rig.js";

export const akali = placeholder("akali","阿卡丽","Akali",
  ["我流忍法！潜龙印","我流奥义！寒影","我流奥义！霞阵","我流奥义！隼舞","我流秘奥义！表里杀缭乱"],
  ["#243b42","#72836d","#87e7b2"],{height:146,width:18,
    details({arms,skin}) { plate(arms[0],skin.dark,-5,-3,0,19,23,13); },
  });
