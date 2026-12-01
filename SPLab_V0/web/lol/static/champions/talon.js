import {placeholder} from "./placeholder.js";
import {plate} from "./rig.js";

export const talon = placeholder("talon","泰隆","Talon",
  ["刀锋之末","诺克萨斯式外交","斩草除根","刺客之道","暗影突袭"],["#242d48","#4f7582","#9ed8fa"],
  {height:161,width:23,details({torso,skin}) {
    plate(torso,skin.body,0,14,-26,49,61,6).rotation.x = .27;
  }});
