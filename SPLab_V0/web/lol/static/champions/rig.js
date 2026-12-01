import {
  BoxGeometry, CylinderGeometry, Group, IcosahedronGeometry, Mesh, MeshStandardMaterial, OctahedronGeometry, TorusGeometry,
} from "three";
import {abilityIcon} from "./ability-icons.js";

export function joint(parent, x=0, y=0, z=0) {
  const node = new Group();
  node.position.set(x,y,z);
  parent.add(node);
  return node;
}

function shape(parent, geometry, material, x, y, z) {
  const object = new Mesh(geometry,material);
  object.position.set(x,y,z);
  object.castShadow = true;
  parent.add(object);
  return object;
}

export function plate(parent, material, x, y, z, width, height, depth) {
  return shape(parent,new BoxGeometry(width,height,depth),material,x,y,z);
}

export function column(parent, material, x, y, z, top, base, height, sides=6) {
  return shape(parent,new CylinderGeometry(top,base,height,sides),material,x,y,z);
}

export function gem(parent, material, x, y, z, size, detail=0) {
  return shape(parent,new IcosahedronGeometry(size,detail),material,x,y,z);
}

export function blade(parent, material, x, y, z, width, length, depth) {
  const object = shape(parent,new OctahedronGeometry(1),material,x,y,z);
  object.scale.set(width,length,depth);
  return object;
}

export function hoop(parent, material, x, y, z, radius, width, sides=12) {
  return shape(parent,new TorusGeometry(radius,width,5,sides),material,x,y,z);
}

function material(color, metalness=.15, emissiveIntensity=0) {
  return new MeshStandardMaterial({
    color, metalness, roughness: metalness>.4 ? .42 : .72,
    emissive: emissiveIntensity ? color : 0, emissiveIntensity, flatShading:true,
  });
}

const keys = [
  ["P","passive_cd","p",18],
  ["Q","q_cd","q",9],
  ["W","w_cd","w",11],
  ["E","e_cd","e",13],
  ["R","r_cd","r",90],
  ["F","flash_cd","f",300],
];

const importedAnimations = {
  idle:["idle","idle1"], run:["run","run1","move","walk"],
  attack_1:["attack_1","attack1","basicattack","attack"], attack_2:["attack_2","attack2"],
  attack_passive:["attack_passive","crit","critattack"],
  q1:["q1","spell1","spell1a"], q2:["q2","spell1b"], q3:["q3","spell1c"],
  w:["w","spell2"], e:["e","spell3"], r_cast:["r_cast","spell4"],
  airborne:["airborne","knockup"], death:["death","death1"],
};

function insignia(palette, key, emblem, form=0) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 116;
  const g = canvas.getContext("2d");
  const [base,metal,accent] = palette;
  const gradient = g.createLinearGradient(0,116,116,0);
  gradient.addColorStop(0,"#101320");
  gradient.addColorStop(.8,form ? metal : base);
  gradient.addColorStop(1,accent);
  g.fillStyle = gradient;
  g.fillRect(0,0,116,116);
  g.translate(58,58);
  g.rotate(form ? -.16 : .24);
  g.lineWidth = 2;
  g.strokeStyle = `${accent}94`;
  for (const half of [44,35]) g.strokeRect(-half,-half,2*half,2*half);
  g.rotate(form ? .16 : -.24);
  g.lineWidth = 3;
  g.beginPath();
  g.moveTo(-46,13);
  g.lineTo(-32,13);
  g.lineTo(-20,-29);
  g.lineTo(11,30);
  g.lineTo(28,-13);
  g.lineTo(47,-13);
  g.stroke();
  g.fillStyle = "#f4f9f4";
  g.font = "700 47px system-ui";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.shadowBlur = 16;
  g.shadowColor = accent;
  g.fillText(key ?? emblem,0,0);
  return canvas.toDataURL();
}

function constructRig(options, tint) {
  const root = new Group();
  const torso = joint(root,0,options.hip,0);
  const neck = joint(torso,0,options.neck,0);
  const [bodyColor,metalColor,emitterColor] = options.palette;
  const skin = {
    body:material(bodyColor), metal:material(metalColor,.62),
    light:material(emitterColor,.30,.63), dark:material(0x141626,.23),
    team:material(tint,.25,.13),
  };
  const [arms,legs] = [[],[]];
  for (const side of [-1,1]) {
    arms.push(joint(torso,side*options.shoulder,options.armHeight,0));
    legs.push(joint(root,side*options.legGap,options.hip,0));
  }
  const deform = options.build({root,torso,neck,arms,legs,skin});
  let ghost = false;
  return {
    root, head:neck, feet:legs,
    pose({state,time,phase,sequence,unit}) {
      const ghosted = unit.untargetable>0;
      if (ghost!==ghosted) {
        ghost = ghosted;
        for (const mat of Object.values(skin)) {
          mat.transparent = ghost;
          mat.opacity = ghost ? .42 : 1;
          mat.needsUpdate = true;
        }
        root.traverse(object=>{ if (object.isMesh) object.castShadow = !ghost; });
      }
      const stride = state==="run" ? Math.sin(11*time) : 0;
      const action = Math.sin(Math.PI*phase);
      const slash = (phase-.46)*2.35;
      const casting = state.startsWith("q") || state==="w" || state==="r_cast" || unit.cast===5;
      const hit = state.startsWith("attack");
      const floatHeight = options.hover >= 8 ? options.hover + Math.sin(time*2.2)*3 : options.hover;
      root.position.y = floatHeight;
      root.rotation.set(unit.wall_hang ? -.31 : state==="airborne" ? .32*action : 0,0,
        state==="death" ? 1.40*phase : (unit.pull ? -.13 : 0));
      torso.rotation.set(state==="e" ? .33 : state==="run" ? .11 : casting ? -.15*action : .012*Math.sin(time*2.1),
        hit ? slash*(sequence%2===0 ? -1 : 1) : casting ? -.24*action : 0,
        .05*stride);
      neck.rotation.set(-.02, 0, 0);
      arms.forEach((arm,i)=>{
        const side = i ? 1 : -1;
        arm.rotation.set(state==="e" ? .44 : hit ? -1.22*action*(i ? 1 : .4)
          : casting ? -1.05*action : .4*stride*side,0,side*(.07+.13*action));
      });
      legs.forEach((leg,i)=>leg.rotation.set(state==="e" ? (i ? .57 : -.36)
        : state==="airborne" || ghost ? (i ? -.48 : .33)*action : .62*stride*(i ? -1 : 1),0,0));
      deform?.({state,time,phase,unit,action});
    },
  };
}

export function champion(config) {
  const makeAbilities = (names, form=0)=>Object.fromEntries(keys.map(([key,field,timing,duration],i)=>[
    key,{field,timing,duration:(form ? config.altDurations?.[key] : null) ?? config.durations[key] ?? duration,label:names[i],
      icons:[abilityIcon(config.id,key,form) ?? insignia(config.palette,key,config.emblem,form)]},
  ]));
  return {
    ...config, level:6, animations:importedAnimations, vfx:config.vfx,
    portrait:insignia(config.palette,null,config.emblem),
    abilities:makeAbilities(config.skills),
    altAbilities:config.altSkills ? makeAbilities(config.altSkills,1) : null,
    createFallback: tint=>constructRig(config,tint),
  };
}
