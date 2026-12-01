import {placeholder} from "./placeholder.js";
import {abilityIcon} from "./ability-icons.js";
import {column,gem} from "./rig.js";

export const hwei = placeholder("hwei","异画师","Hwei",
  ["落款","主题：灾","主题：靖","主题：悚","焚心绚华绘"],["#392744","#5b5678","#e6a2ef"],
  {range:550,height:160,width:20,details({arms,skin}) {
    column(arms[1],skin.dark,4,-22,16,3,4,76);
    gem(arms[1],skin.light,4,18,16,8);
  }});

export const subjectNames = [null,"主题：灾","主题：靖","主题：悚"];
const spellDefs = [
  [["没骨火","QQ"],["攒聚雷","QW"],["连皴山","QE"]],
  [["飞染","WQ"],["渲浓","WW"],["宿墨","WE"]],
  [["阴沉变意","EQ"],["滞涩幽瞳","EW"],["双钩血喉","EE"]],
];
export const subjects = [hwei.abilities,...spellDefs.map(([q,w,e])=>({
  ...hwei.abilities,
  Q:{...hwei.abilities.Q,label:q[0],icons:[abilityIcon("hwei",q[1]) ?? hwei.abilities.Q.icons[0]]},
  W:{...hwei.abilities.W,label:w[0],icons:[abilityIcon("hwei",w[1]) ?? hwei.abilities.W.icons[0]]},
  E:{...hwei.abilities.E,label:e[0],icons:[abilityIcon("hwei",e[1]) ?? hwei.abilities.E.icons[0]]},
  R:{...hwei.abilities.R,label:"笔洗",icons:[abilityIcon("hwei","WASH") ?? hwei.abilities.R.icons[0]]},
}))];
