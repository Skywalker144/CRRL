import {BufferGeometry, Float32BufferAttribute, Mesh, Vector3} from "three";

export function solid(material,vertices,indices) {
  const geometry = new BufferGeometry();
  geometry.setAttribute("position",new Float32BufferAttribute(vertices.flat(),3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return new Mesh(geometry,material);
}

export const clamp = (v,lo=0,hi=1) => Math.max(lo,Math.min(hi,v));
export const mix = (a,b,t) => a+(b-a)*t;
export const world = ([x,z,y=0]) => new Vector3(x,y,z);
