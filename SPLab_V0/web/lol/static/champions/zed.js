import {placeholder} from "./placeholder.js";
import {blade} from "./rig.js";

export const zed = placeholder("zed","劫","Zed",
  ["影忍法！灭魂劫","影奥义！诸刃","影奥义！分身","影奥义！鬼斩","禁奥义！瞬狱影杀阵"],
  ["#3d2732","#695466","#efabb2"],{height:163,width:26,
    details({arms,skin}) {
      for (const [i,arm] of arms.entries()) blade(arm,skin.metal,i ? 8 : -8,-3,0,13,23,10);
    },
  });
