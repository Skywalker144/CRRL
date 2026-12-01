import {placeholder} from "./placeholder.js";
import {gem,plate} from "./rig.js";

export const ekko = placeholder("ekko","艾克","Ekko",
  ["Z型驱动共振","时间卷曲器","时光交错","相位俯冲","时空断裂"],["#33464d","#536b88","#9affef"],
  {fast:true,height:149,width:21,details({torso,skin}) {
    plate(torso,skin.dark,0,28,-21,28,34,16);
    gem(torso,skin.light,0,32,-31,8);
  }});
