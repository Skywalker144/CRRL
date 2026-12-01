import {PerspectiveCamera, Plane, Raycaster, Vector2, Vector3} from "three";

export const MIN_DISTANCE = 1150, MAX_DISTANCE = 2320, DEFAULT_DISTANCE = 2250;
export const PITCH = 56, FOV = 40;
const angle = PITCH*Math.PI/180;
const tangent = Math.tan(FOV*Math.PI/360);
const floor = new Plane(new Vector3(0,1,0),0);

export function horizontalWidth(distance,aspect) {
  return 2*distance*tangent*aspect;
}

export class Camera {
  constructor() {
    this.eye = new PerspectiveCamera(FOV,1,18,9000);
    this.ray = new Raycaster();
    this.ndc = new Vector2();
    this.world = new Vector3();
  }
  update(width,height,center,distance,shake=[0,0]) {
    this.width = width;
    this.height = height;
    this.eye.aspect = width/height;
    this.eye.position.set(center[0],distance*Math.sin(angle),center[1]+distance*Math.cos(angle));
    this.eye.lookAt(center[0],0,center[1]);
    if (shake[0] || shake[1]) this.eye.setViewOffset(width,height,-shake[0],-shake[1],width,height);
    else this.eye.clearViewOffset();
    this.eye.updateMatrixWorld(true);
  }
  project([x,z,height=0]) {
    this.world.set(x,height,z).project(this.eye);
    if (this.world.z < -1 || this.world.z > 1) return null;
    return [(this.world.x+1)*this.width/2,(1-this.world.y)*this.height/2];
  }
  ground(x,y) {
    this.ndc.set(x/this.width*2-1,1-y/this.height*2);
    this.ray.setFromCamera(this.ndc,this.eye);
    if (!this.ray.ray.intersectPlane(floor,this.world)) return null;
    return [this.world.x,this.world.z];
  }
}
