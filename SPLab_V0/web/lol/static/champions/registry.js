import {LoadingManager} from "three";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {aatrox} from "./aatrox.js";
import {ahri} from "./ahri.js";
import {camille} from "./camille.js";
import {darius} from "./darius.js";
import {jayce} from "./jayce.js";
import {renekton} from "./renekton.js";
import {akali} from "./akali.js";
import {hwei} from "./hwei.js";
import {syndra} from "./syndra.js";
import {irelia} from "./irelia.js";
import {ekko} from "./ekko.js";
import {talon} from "./talon.js";
import {zed} from "./zed.js";

const champions = new Map([aatrox,darius,renekton,camille,ahri,jayce,akali,hwei,syndra,irelia,ekko,talon,zed]
  .map(config=>[config.id,config]));
const metadata = new Map();
const models = new Map();
const championId = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const isChampionId = value=>typeof value==="string" && championId.test(value);

export function championFor(unit,frame) {
  const value = unit?.champion ?? frame?.champion;
  const id = isChampionId(value) ? value : aatrox.id;
  return {id,config:champions.get(id) ?? aatrox};
}

function localAsset(url,id) {
  return url.origin===location.origin && !url.username && !url.password &&
    url.pathname.startsWith(`/assets/champions/${id}/`) && !/%(?:2f|5c)/i.test(url.pathname);
}

function readManifest(value,id) {
  if (!value || typeof value!=="object" || Array.isArray(value)) return {};
  const local = path=>{
    if (typeof path!=="string") return false;
    try { return localAsset(new URL(path,location.href),id); }
    catch { return false; }
  };
  const icons = value.icons && typeof value.icons==="object" && !Array.isArray(value.icons)
    ? Object.fromEntries(Object.entries(value.icons).filter(([,path])=>local(path))) : {};
  const model = local(value.model) ? value.model : null;
  return {...value,model,icons,available:Boolean(model || Object.keys(icons).length)};
}

export function championAssets(id) {
  if (!isChampionId(id)) return Promise.resolve({});
  if (!metadata.has(id)) metadata.set(id,fetch(`/api/champion-assets/${id}`,{redirect:"error"})
    .then(response=>{
      if (!response.ok) throw Error("Asset metadata unavailable");
      return response.json();
    }).then(value=>{
      const manifest = readManifest(value,id);
      if (!manifest.available) metadata.delete(id);
      return manifest;
    }).catch(()=>{
      metadata.delete(id);
      return {};
    }));
  return metadata.get(id);
}

export function championModel(id) {
  if (!isChampionId(id)) return Promise.resolve(null);
  if (!models.has(id)) models.set(id,championAssets(id).then(async manifest=>{
    if (!manifest.model) {
      models.delete(id);
      return null;
    }
    const manager = new LoadingManager();
    manager.setURLModifier(value=>{
      const url = new URL(value,location.href);
      if (url.protocol==="data:" || url.protocol==="blob:" && url.origin===location.origin) return value;
      if (localAsset(url,id)) return url.href;
      throw Error("Asset reference leaves its local champion directory");
    });
    const data = await new GLTFLoader(manager).loadAsync(manifest.model);
    return {data,manifest};
  }).catch(()=>{
    models.delete(id);
    return null;
  }));
  return models.get(id);
}
