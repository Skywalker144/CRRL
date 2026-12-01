import {placeholder} from "./placeholder.js";
import {gem} from "./rig.js";

export const syndra = placeholder("syndra","辛德拉","Syndra",
  ["卓尔不凡","暗黑法球","驱使念力","弱者退散","能量倾泻"],["#372a56","#685295","#d3a4ff"],
  {range:550,hover:12,details({torso,skin}) {
    for (const x of [-41,41]) gem(torso,skin.light,x,50,-7,7);
  }});
