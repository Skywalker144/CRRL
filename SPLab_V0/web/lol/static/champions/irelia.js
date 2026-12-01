import {placeholder} from "./placeholder.js";
import {blade} from "./rig.js";

export const irelia = placeholder("irelia","艾瑞莉娅","Irelia",
  ["艾欧尼亚热诚","利刃冲击","距破之舞","比翼双刃","先锋之刃"],["#3f354d","#596585","#f5bbcc"],
  {fast:true,range:200,height:156,width:19,details({torso,skin}) {
    for (const x of [-26,26]) blade(torso,skin.metal,x,28,-18,8,37,4).rotation.z = x/90;
  }});
