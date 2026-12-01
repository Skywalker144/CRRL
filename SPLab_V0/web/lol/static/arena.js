import {
  BoxGeometry, CanvasTexture, CircleGeometry, Color, ConeGeometry, CylinderGeometry,
  DoubleSide, Group, InstancedMesh, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  Object3D, PlaneGeometry, RepeatWrapping, RingGeometry, SRGBColorSpace, TextureLoader,
  TorusGeometry,
} from "three";

const TAU = Math.PI*2;
const stone = new MeshStandardMaterial({color:0x424c55,roughness:.90,metalness:.06,flatShading:true});
const darkStone = new MeshStandardMaterial({color:0x232d37,roughness:.94,metalness:.04});
const trim = new MeshStandardMaterial({color:0x625a4e,roughness:.74,metalness:.18});
const goldTrim = new MeshStandardMaterial({color:0x9e7d3c,roughness:.52,metalness:.48});
const relief = new MeshStandardMaterial({color:0x323d46,roughness:.82,metalness:.12});
const turf = new MeshStandardMaterial({color:0x233b2b,roughness:.96,metalness:.02});
const ember = new MeshBasicMaterial({color:0xffb85c});
const brass = new MeshBasicMaterial({color:0xc89b3c,transparent:true,opacity:.54,depthWrite:false});
const etch = new MeshBasicMaterial({color:0xd8ccb4,transparent:true,opacity:.14,depthWrite:false});
const floorMaterial = new MeshStandardMaterial({color:0xffffff,roughness:.82,metalness:.04,bumpScale:1.9});
const abyss = new MeshStandardMaterial({color:new Color(0x0f1a24),roughness:1});
const tileSize = 344, floorMargin = 63;

function paving() {
  const size = 1024;
  const canvas = document.createElement("canvas");
  const height = document.createElement("canvas");
  canvas.width = canvas.height = height.width = height.height = size;
  const ctx = canvas.getContext("2d"), bump = height.getContext("2d");
  let seed = 78;
  const random = () => ((seed = Math.imul(seed,1664525)+1013904223>>>0)/4294967296);

  // Summoner's Rift mossy-earth grout base
  ctx.fillStyle = "#3a453c";
  ctx.fillRect(0,0,size,size);
  bump.fillStyle = "#343434";
  bump.fillRect(0,0,size,size);

  // Hand-painted flagstone courtyard slabs (warm sunlit slate/limestone for clean combat contrast)
  const rows = 8, columns = 4;
  for (let row=0;row<rows;row++) {
    for (let column=-1;column<=columns;column++) {
      const x = column*256+(row%2)*128, y = row*128;
      const w = 249, h = 121;
      const baseR = 72 + Math.floor(random()*18);
      const baseG = 78 + Math.floor(random()*16);
      const baseB = 79 + Math.floor(random()*15);
      const gradient = ctx.createLinearGradient(x,y,x+w,y+h);
      gradient.addColorStop(0,`rgb(${baseR+18},${baseG+19},${baseB+15})`);
      gradient.addColorStop(.45,`rgb(${baseR+4},${baseG+6},${baseB+4})`);
      gradient.addColorStop(1,`rgb(${baseR-14},${baseG-11},${baseB-9})`);

      const border = new Path2D();
      border.moveTo(x+14,y+3);
      border.lineTo(x+w-10,y+3);
      border.lineTo(x+w-1,y+14);
      border.lineTo(x+w-3,y+h-8);
      border.lineTo(x+w-18,y+h-1);
      border.lineTo(x+9,y+h-2);
      border.lineTo(x+2,y+h-16);
      border.lineTo(x+4,y+15);
      border.closePath();

      ctx.fillStyle = gradient;
      ctx.fill(border);

      // Sunlit bevel highlight + shadowed bottom edge
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = "rgba(222,216,192,0.22)";
      ctx.stroke(border);

      const bumpShade = Math.floor(148 + random()*36);
      bump.fillStyle = `rgb(${bumpShade},${bumpShade},${bumpShade})`;
      bump.fill(border);

      ctx.save();
      ctx.clip(border);
      // Painterly limestone brush dabs
      for (let k=0;k<85;k++) {
        const u=x+random()*w, v=y+random()*h;
        ctx.fillStyle = k%3===0 ? "rgba(230,224,196,0.08)" : k%3===1 ? "rgba(38,48,44,0.11)" : "rgba(92,118,86,0.07)";
        ctx.fillRect(u,v,4+random()*24,2+random()*5);
        bump.fillStyle = k%2 ? "rgba(255,255,255,0.07)" : "rgba(0,0,0,0.09)";
        bump.fillRect(u,v,2+random()*10,1+random()*4);
      }
      // Subtle weathered fissures
      if (random() < 0.72) {
        ctx.beginPath();
        ctx.moveTo(x+w*.74,y+h);
        ctx.lineTo(x+w*.60,y+h*.70);
        ctx.lineTo(x+w*.64,y+h*.54);
        ctx.lineTo(x+w*.56,y+h*.36);
        ctx.lineWidth = 1.4;
        ctx.strokeStyle = "rgba(32,38,34,0.34)";
        ctx.stroke();
      }
      // Occasional subtle Runeterran carved glyph
      if ((row+column+8)%4===0) {
        ctx.translate(x+w*.26,y+h*.42);
        ctx.strokeStyle = "rgba(200,168,104,0.16)";
        ctx.lineWidth = 1.8;
        ctx.stroke(new Path2D("M-12 10 L0 -12 L12 10 M-6 1 L6 1 M0 -12 L0 12"));
      }
      ctx.restore();

      // Subtle moss tufts tucked into stone corners
      if ((row*3+column+12)%3===0) {
        ctx.fillStyle = "rgba(67,104,64,0.38)";
        ctx.beginPath();
        ctx.arc(x+6,y+5,7+random()*6,0,TAU);
        ctx.fill();
      }
    }
  }

  // Soft painterly grain
  const grain = ctx.getImageData(0,0,size,size);
  for (let i=0;i<grain.data.length;i+=4) {
    const noise = (random()-.5)*9;
    for (let j=0;j<3;j++) grain.data[i+j] = Math.max(0,Math.min(255,grain.data[i+j]+noise));
  }
  ctx.putImageData(grain,0,0);
  return [new CanvasTexture(canvas),new CanvasTexture(height)];
}

function tile(texture,diameter,color=false) {
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.repeat.setScalar(diameter/tileSize);
  texture.anisotropy = 8;
  if (color) texture.colorSpace = SRGBColorSpace;
  return texture;
}

function disk(group,shape,material,y) {
  const mesh = new Mesh(shape,material);
  mesh.rotation.x = -Math.PI/2;
  mesh.position.y = y;
  group.add(mesh);
  return mesh;
}
function ring(group,r,width,material,y=.75) {
  return disk(group,new RingGeometry(r-width/2,r+width/2,128),material,y);
}

export class Arena {
  constructor(scene,invalidate) {
    this.scene = scene;
    this.material = floorMaterial.clone();
    [this.albedo,this.bump] = paving();
    fetch("/api/arena-assets").then(r=>r.json()).then(maps=>{
      const loader = new TextureLoader();
      for (const [key,target] of [["floor","map"],["floor_normal","normalMap"],["floor_roughness","roughnessMap"]]) {
        if (!maps[key]) continue;
        loader.load(maps[key],texture=>{
          this.material[target] = tile(texture,2*((this.radius ?? 1000)+floorMargin),key==="floor");
          if (key==="floor") this.material.bumpScale = 0;
          this.material.needsUpdate = true;
          invalidate();
        },undefined,()=>{});
      }
    }).catch(()=>{});
  }
  setRadius(radius) {
    if (this.radius === radius) return;
    if (this.group) {
      this.group.removeFromParent();
      const shapes = new Set();
      this.group.traverse(node=>{
        if (node.geometry) shapes.add(node.geometry);
        if (node.isInstancedMesh) node.dispose();
      });
      shapes.forEach(shape=>shape.dispose());
    }
    this.radius = radius;
    const group = this.group = new Group();
    this.scene.add(group);
    const diameter = 2*(radius+floorMargin);
    this.material.map = tile(this.material.map ?? this.albedo,diameter,true);
    this.material.bumpMap = tile(this.bump,diameter);
    for (const key of ["normalMap","roughnessMap"]) this.material[key]?.repeat.setScalar(diameter/tileSize);

    // Main sunlit colosseum dueling floor
    disk(group,new CircleGeometry(radius+floorMargin,128),this.material,0).receiveShadow = true;

    // Lush Summoner's Rift mossy grass apron + deep stone cliff skirt outside the wall
    disk(group,new RingGeometry(radius+58,radius+390,96),turf,-22).receiveShadow = true;
    disk(group,new RingGeometry(radius+385,radius+520,96),darkStone,-68);
    disk(group,new PlaneGeometry(17000,17000),abyss,-176);

    // Clean spatial combat distance rings (300u / 550u / 780u / boundary)
    for (const [fraction,width] of [[.30,1.8],[.55,2.2],[.78,1.8],[.96,3.2]]) ring(group,radius*fraction,width,etch);
    for (const [r,w] of [[radius-10,3.2],[radius-34,1.3],[198,3.6],[176,1.6],[84,2.8]]) ring(group,r,w,brass);

    // Center Runeterran compass medallion
    const crest = new Group();
    group.add(crest);
    const coreDisc = disk(crest,new CircleGeometry(52,32),new MeshBasicMaterial({
      color:0x1b2734,transparent:true,opacity:.44,depthWrite:false,
    }),.65);
    coreDisc.renderOrder = 0;
    for (let k=0;k<8;k++) {
      const pivot = new Group();
      pivot.rotation.y = TAU*k/8;
      crest.add(pivot);
      for (const [x,z,width,length,twist] of [[0,124,4.4,96,0],[-16,138,2.6,44,-.55],[16,138,2.6,44,.55],[0,64,6.4,24,.78]]) {
        const bar = disk(pivot,new PlaneGeometry(width,length),brass,1.05);
        bar.position.x = x;
        bar.position.z = z;
        bar.rotateZ(twist);
      }
    }
    this.buildWall(group,radius);
  }
  buildWall(group,r) {
    const count = 48, block = TAU*(r+22)/count;
    const wall = new InstancedMesh(new BoxGeometry(block*1.015,1,1),stone,count);
    const coping = new InstancedMesh(new BoxGeometry(block*.98,14,62),trim,count);
    const goldBand = new InstancedMesh(new BoxGeometry(block*.99,3.5,65),goldTrim,count);
    const plate = new InstancedMesh(new BoxGeometry(block*.68,10,9),relief,count);
    const column = new InstancedMesh(new CylinderGeometry(22,33,128,6),relief,16);
    const crown = new InstancedMesh(new TorusGeometry(19,3.5,6,12),goldTrim,16);
    const brazier = new InstancedMesh(new ConeGeometry(13,25,6),ember,16);
    const matrix = new Object3D();
    const set = (mesh,i,a,rad,h,sy=1,sz=1,rx=0)=>{
      matrix.position.set(Math.sin(a)*rad,h,Math.cos(a)*rad);
      matrix.rotation.set(rx,a,0);
      matrix.scale.set(1,sy,sz);
      matrix.updateMatrix();
      mesh.setMatrixAt(i,matrix.matrix);
    };
    this.lanterns = [];
    for (let i=0;i<count;i++) {
      const a = TAU*i/count, h = 60-28*Math.cos(a);
      set(wall,i,a,r+30,h*.5-32,h+64,62);
      set(coping,i,a,r+25,h+6);
      set(goldBand,i,a,r+25,h+14);
      set(plate,i,a,r+3,h-12);
      if (i%3===0) {
        const idx = i/3;
        set(column,idx,a,r+22,h-18,1);
        set(crown,idx,a,r+22,h+46,1,1,Math.PI/2);
        set(brazier,idx,a,r+22,h+55);
        this.lanterns.push([Math.sin(a)*(r+22),Math.cos(a)*(r+22),h+58]);
      }
    }
    for (const mesh of [wall,coping,goldBand,plate,column,crown,brazier]) {
      mesh.receiveShadow = true;
      mesh.castShadow = mesh===column || mesh===coping;
      group.add(mesh);
    }
  }
}
