import {Scene} from "./scene.js";
import {drawChart} from "./chart.js";
import {DEFAULT_DISTANCE,MAX_DISTANCE,MIN_DISTANCE,horizontalWidth} from "./camera.js";
import {attackRangeDetails,targetsEnemy} from "./controls.js";
import {championAssets,championFor} from "./champions/registry.js";
import {abilityIcon} from "./champions/ability-icons.js";
import {subjects,subjectNames} from "./champions/hwei.js";
import {clamp} from "./mesh.js";
import {sampleFrames} from "./animation.js";

const $ = (id) => document.getElementById(id);
let scene;
try {
  scene = new Scene($("arena"),$("arenaOverlay"),()=>drawArena());
} catch (error) {
  $("webglNotice").hidden = false;
}
const labels = ["空闲","移动","普攻","Q","W","E","R","闪现"];
const abilityTiles = [...document.querySelectorAll("[data-ability]")];
const battle = $("battle");
let mode = "live", camera = true, socket, pendingStart, state, replay, shown;
let starting = false;
let liveFrames = [], frameIndex = 0, playing = false, playTime = 0, prevTime = 0;
let cursor, marker, axes, cameraTime = 0;
let attackAim = false, spaceHeld = false;
let liveDistance = DEFAULT_DISTANCE, liveZoom = DEFAULT_DISTANCE;
let replayDistance = DEFAULT_DISTANCE, replayZoom = DEFAULT_DISTANCE;
let liveReceived = 0, liveTime = 0, liveSpeed = 1;
let hudId, hudAssets, hudConfig;
let championList = [], opponentList = [];
try { $("quickAttack").checked = localStorage.getItem("lolrl.quickAttack") === "true"; } catch {}
const pct = (value) => typeof value === "number" ? `${Math.round(100*value)}%` : "–";
const setNotice = (text) => { $("notice").textContent = text; };
const active = () => mode === "live" && state && !state.done && socket?.readyState === WebSocket.OPEN;
const full = () => document.fullscreenElement === battle || battle.classList.contains("immersive");

function fullscreenChanged() {
  $("fullscreen").textContent = full() ? "退出全屏" : "全屏";
  cursor = null;
  spaceHeld = false;
  cameraStatus();
  setAttackAim(false);
  draw();
}

async function requestFull() {
  if (full()) return;
  try {
    await battle.requestFullscreen();
  } catch {
    battle.classList.add("immersive");
    fullscreenChanged();
  }
}

function updateZoom(seconds) {
  function glide(current,target) {
    return Math.abs(current-target)<.4 ? target : current+(target-current)*(1-Math.exp(-12*seconds));
  }
  const previous = mode==="live" ? liveDistance : replayDistance;
  liveDistance = glide(liveDistance,liveZoom);
  replayDistance = glide(replayDistance,replayZoom);
  return previous!==(mode==="live" ? liveDistance : replayDistance);
}

function cameraStatus() {
  $("cameraStatus").textContent = spaceHeld ? "视角跟随中" : "自由视角";
}

function updateAttackHint() {
  const hint = $("attackHint");
  hint.classList.toggle("aiming",attackAim);
  const key = document.createElement("kbd");
  key.textContent = "A";
  hint.replaceChildren(key,attackAim ? " · 左键确认攻击移动"
    : $("quickAttack").checked ? " 在指针位置攻击移动" : " 后左键攻击移动");
}

function setAttackAim(on) {
  if (attackAim === on) return;
  attackAim = on;
  $("arena").classList.toggle("attack-aim",on);
  updateAttackHint();
  drawArena();
}

function options(select, entries, empty) {
  const existing = select.value;
  select.replaceChildren();
  if (!entries.length) select.add(new Option(empty, ""));
  for (const [value,name] of entries) select.add(new Option(name,value));
  if ([...select.options].some((o) => o.value === existing)) select.value = existing;
}

function updateStartButton() {
  $("start").disabled = !scene || starting || !$("opponent").value || !$("opponentChampion").value;
}

function fighterOptions(select, fighters) {
  options(select,fighters.map(({id,name})=>[id,name]),"暂无英雄");
  for (const option of select.options) {
    option.title = fighters.find(({id})=>id===option.value)?.description ?? "";
  }
}

function updateOpponentChampions() {
  const entry = opponentList.find(o=>o.id===$("opponent").value);
  const allowed = entry?.champions ?? championList.map(({id})=>id);
  fighterOptions($("playerChampion"),championList.filter(({id})=>!entry?.player_champions || entry.player_champions.includes(id)));
  const select = $("opponentChampion");
  fighterOptions(select,championList.filter(({id})=>allowed.includes(id)));
  select.disabled = allowed.length===1;
  updateStartButton();
}

async function catalogue() {
  const response = await fetch("/api/catalog");
  if (!response.ok) throw Error("对局列表加载失败");
  const data = await response.json();
  championList = data.champions;
  opponentList = data.opponents;
  const opponent = $("opponent");
  const previous = opponent.value;
  options(opponent,data.opponents.map(({id,name})=>[id,name]),"未找到训练权重");
  const selected = data.opponents.find(o=>o.id===previous) ?? data.opponents.find(o=>o.kind==="checkpoint");
  if (!selected && data.opponents.length) {
    const placeholder = new Option("未找到训练权重 · 可手选脚本对手","");
    placeholder.disabled = true;
    opponent.prepend(placeholder);
  }
  opponent.value = selected?.id ?? "";
  updateOpponentChampions();
  options($("replays"),data.replays.map((id)=>[id,id]),"暂无回放");
  $("load").disabled = !data.replays.length;
}
function send(data) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(data));
}
function connect() {
  if (socket && socket.readyState <= WebSocket.OPEN) return;
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.addEventListener("open", () => {
    $("connection").textContent = "已连接";
    $("light").classList.add("connected");
    if (pendingStart) { send(pendingStart); pendingStart = null; }
  });
  socket.addEventListener("close", () => {
    $("connection").textContent = "连接已断开";
    $("light").classList.remove("connected");
    starting = false;
    updateStartButton();
    $("save").disabled = true;
    setAttackAim(false);
  });
  socket.addEventListener("message", ({data}) => {
    const msg = JSON.parse(data);
    if (msg.type === "error") {
      setNotice(msg.message);
      starting = false;
      updateStartButton();
    } else if (msg.type === "start") {
      liveFrames = [msg.frame];
      liveTime = msg.frame.t;
      liveReceived = performance.now();
      $("delay").textContent = `${msg.delay_ms} ms 延迟`;
      starting = false;
      updateStartButton();
      $("start").textContent = "重新开局";
      $("save").disabled = Boolean(msg.frame.bushes);
      $("fullscreen").disabled = false;
      $("playerChampion").value = msg.frame.players[0].champion;
      $("opponentChampion").value = msg.frame.players[1].champion;
      marker = null;
      scene?.centerOn(msg.frame.players[0].pos);
      setAttackAim(false);
      if (mode === "live") updateFrame(msg.frame);
      $("arena").focus({preventScroll:true});
    } else if (msg.type === "frame") {
      liveFrames.push(msg.frame);
      if (msg.frame.done) $("save").disabled = false;
      liveReceived = performance.now();
      if (mode === "live") {
        updateFrame(msg.frame);
        if (msg.frame.done) drawArena();
      }
    } else if (msg.type === "saved") {
      setNotice(`回放已保存 · ${msg.id.split("/").at(-1)}`);
      catalogue().catch((e)=>setNotice(e.message));
    }
  });
}
function switchMode(next) {
  setAttackAim(false);
  spaceHeld = false;
  cursor = null;
  cameraStatus();
  mode = next;
  playing = false;
  $("play").textContent = "播放";
  const live = next === "live";
  for (const [id,show] of [["liveSetup",live],["liveCamera",live],["fullscreen",live],
                          ["replaySetup",!live],["timeline",!live],["replayCamera",!live]]) {
    $(id).hidden = !show;
  }
  $("heading").textContent = live ? "单挑对决" : "回放浏览";
  $("subtitle").textContent = live ? "右键走位，A 后左键攻击移动，Q W E R F 智能施法。" : "拖动时间轴查看逐帧状态与 AI 策略。";
  for (const [id,on] of [["liveTab",live],["replayTab",!live]]) {
    $(id).classList.toggle("active",on); $(id).setAttribute("aria-pressed",on);
  }
  setNotice("");
  if (live) updateFrame(liveFrames.at(-1));
  else { seek(frameIndex); catalogue().catch((e)=>setNotice(e.message)); }
  drawArena();
}

function setCamera(follow) {
  camera = follow;
  $("focus").classList.toggle("active",follow); $("focus").setAttribute("aria-pressed",follow);
  $("global").classList.toggle("active",!follow); $("global").setAttribute("aria-pressed",!follow);
  draw();
}
function drawArena(at = performance.now()) {
  if (!scene) return;
  const frames = mode === "live" ? liveFrames : replay?.frames ?? [];
  let time = playing ? playTime : state?.t ?? 0;
  if (mode === "live" && frames.length) {
    const last = frames.at(-1), previous = frames.at(-2);
    const step = previous ? last.t-previous.t : 1/30;
    const delayed = last.t-1.5*step+(at-liveReceived)/1000*liveSpeed;
    liveTime = last.done ? last.t : Math.max(liveTime,Math.min(last.t,delayed));
    time = liveTime;
  }
  shown = sampleFrames(frames,time);
  const distance = mode==="live" ? liveDistance : replayDistance;
  scene.draw(shown,mode,{
    follow: mode === "live" ? spaceHeld : camera, distance,
    ghost: $("ghost").checked, marker: mode === "live" ? marker : null, attackAim, cursor, now:at,
  });
  const width = horizontalWidth(distance,scene.camera.eye.aspect);
  const label = `视距 ${Math.round(distance)} · 横向 ${Math.round(width)} 码`;
  if ($("viewScale").textContent!==label) $("viewScale").textContent = label;
}
function draw() {
  drawArena();
  renderChart();
}
function renderChart() {
  if (mode === "live" && full()) return;
  axes = drawChart($("chart"),mode === "live" ? liveFrames : replay?.frames || [],
                   mode === "live" ? liveFrames.length-1 : frameIndex,mode);
}
function element(tag, cls, text="") {
  const node = document.createElement(tag); node.className = cls; node.textContent = text; return node;
}
function qCooldown(p) {
  return p.q_cd || Math.max(p.cast === 3 ? p.cast_left : 0,p.q_recast ?? 0);
}
function cooldownText(time) {
  if (!Number.isFinite(time)) return "用尽";
  if (time <= .01) return "就绪";
  return time >= 10 ? String(Math.ceil(time)) : (Math.ceil(time*10)/10).toFixed(1);
}
function setIcon(img,path,fallback) {
  img.onerror = ()=>{ img.onerror = null; img.src = fallback; };
  if (img.getAttribute("src")!==path) img.src = path;
}

const maxHp = (unit,frame) => unit?.hp_max ?? frame?.hp_max ?? 1;
const shields = [["shield_all","all"],["shield_phys","physical"],["shield_magic","magic"]];
const barMax = (unit,max) => Math.max(max,(unit?.hp ?? 0)+shields.reduce((sum,[key])=>sum+(unit?.[key] ?? 0),0));

function showShields(target,p,max,ratio) {
  target.replaceChildren();
  let left = ratio;
  for (const [key,kind] of shields) {
    const width = 100*clamp((p?.[key] ?? 0)/max,0,1-left/100);
    if (width<=0) continue;
    const segment = element("span",`shield shield-${kind}`);
    segment.style.cssText = `left:${left}%;width:${width}%`;
    target.append(segment);
    left += width;
  }
}

function showResource(target,unit) {
  const max = unit?.resource_max ?? 0;
  const fury = unit?.resource_type==="fury";
  const label = {fury:"怒气",mana:"法力",energy:"能量"}[unit?.resource_type];
  target.hidden = !(max>0 && label);
  if (target.hidden) return;
  const value = Math.floor(unit.resource);
  const ratio = 100*clamp(unit.resource/max);
  target.dataset.kind = unit.resource_type;
  target.classList.toggle("charged",fury && unit.resource>=50);
  target.style.setProperty("--resource",`${ratio}%`);
  target.setAttribute("aria-label",label);
  target.setAttribute("aria-valuemax",max);
  target.setAttribute("aria-valuenow",value);
  target.title = `${label} ${value} / ${Math.floor(max)}`;
  const display = target.querySelector(".resource-value");
  if (display) display.textContent = `${value} / ${Math.floor(max)}`;
}

function fighterStatus(unit,rival,abilities) {
  return [unit.charm && "魅惑",unit.stun && "眩晕",unit.knockback && "击退",unit.cc && "击飞",
    unit.in_bush && (unit.visible ? "草丛内可见" : "已隐蔽"),unit.fear && "恐惧",unit.root && "禁锢",unit.channel && "蓄力",unit.stealth && "隐匿",
    unit.slow && "减速",unit.pull && "拉回",unit.untargetable && "不可选取",unit.wall_hang && "挂墙",
    unit.q2_ready && "精准礼仪二段就绪",unit.cage && "海克斯最后通牒",rival?.cage && "海克斯最后通牒限制",
    unit.r_left && `${abilities.R.label} ${unit.r_left.toFixed(1)}s`].filter(Boolean);
}

function activeAbilities(config,unit) {
  if (config.id==="hwei") return subjects[unit?.hwei_book] ?? config.abilities;
  return unit?.form===1 ? config.altAbilities ?? config.abilities : config.abilities;
}

function updateHud(frame) {
  const p = frame?.players[0];
  const {id,config} = championFor(p,frame);
  if (id!==hudId) {
    hudId = id;
    hudAssets = null;
    championAssets(id).then(assets=>{
      if (hudId!==id) return;
      hudAssets = assets;
      updateHud(state);
    });
  }
  const hasNewConfig = config!==hudConfig;
  hudConfig = config;
  setIcon($("portrait"),hudAssets?.icons?.portrait ?? config.portrait,config.portrait);
  if (hasNewConfig) {
    $("portrait").alt = config.name;
    $("portrait").title = `${config.name} · ${config.nameEn}`;
    $("hudLevel").textContent = config.level;
  }
  const qStage = p?.q_stage ?? 1;
  const hammer = Boolean(config.altAbilities && p?.form===1);
  const abilities = activeAbilities(config,p);
  for (const tile of abilityTiles) {
    const key = tile.dataset.ability;
    const code = key.toLowerCase();
    const dualSkill = config.altAbilities && ["Q","W","E"].includes(key);
    const ability = abilities[key];
    const stage = key==="Q" ? qStage : 1;
    const cooldown = p?.hwei_book && ["Q","W","E","R"].includes(key) ? 0 : key==="Q" ? qCooldown(p ?? {})
      : key==="F" && p?.flash_used ? Infinity : (p?.[ability.field] ?? 0);
    const timing = key==="Q" && p?.q_cd<=0 ? "q_recast" : ability.timing;
    const total = Math.max(.01,(p?.timings ?? frame?.timings)?.[timing] ?? (timing==="q_recast" ? 1 : ability.duration));
    const ready = Boolean(p && cooldown<=.01);
    if (tile.classList.contains("cooling") && ready) {
      tile.classList.remove("refreshed");
      requestAnimationFrame(()=>tile.classList.add("refreshed"));
    } else if (!ready) tile.classList.remove("refreshed");
    tile.classList.toggle("ready",ready);
    tile.classList.toggle("cooling",Boolean(p && cooldown>.01));
    tile.classList.toggle("used",Boolean(p && key==="F" && p.flash_used));
    const cast = {Q:3,W:4,E:5,R:6}[key];
    tile.classList.toggle("active",Boolean(p && (p.cast===cast || key==="R" && p.r_left>0)));
    tile.style.setProperty("--cooldown-angle",`${p ? Math.min(360,cooldown/total*360) : 0}deg`);
    tile.querySelector(".ability-state").textContent = p ? cooldownText(cooldown) : "–";
    let fallback = ability.icons[stage-1] ?? ability.icons[0];
    const icons = hudAssets?.icons;
    const hweiBookKeys = [null,["qq","qw","qe"],["wq","ww","we"],["eq","ew","ee"]];
    const hweiIdx = {Q:0,W:1,E:2}[key];
    let icon = null;
    if (id==="hwei" && p?.hwei_book && hweiBookKeys[p.hwei_book]) {
      icon = key==="R" ? icons?.wash : hweiIdx!=null ? icons?.[hweiBookKeys[p.hwei_book][hweiIdx]] : icons?.[code];
    } else if (id==="akali" && key==="E" && p?.mark_kind==="akali_e") {
      icon = icons?.e2;
      fallback = abilityIcon("akali","E2") ?? fallback;
    } else if (id==="akali" && key==="R" && p?.r_charges>0) {
      icon = icons?.r2;
      fallback = abilityIcon("akali","R2") ?? fallback;
    } else if (hammer && (dualSkill || key==="R")) {
      icon = icons?.[`hammer_${code}`] ?? (key==="R" ? icons?.r : null);
    } else if (key==="Q") {
      icon = icons?.[`q${stage}`] ?? icons?.q ?? icons?.q1;
    } else {
      icon = icons?.[code];
    }
    setIcon(tile.querySelector("img"),icon ?? fallback,fallback);
    const small = tile.querySelector("small"), otherCd = p?.alt_cds?.[code];
    tile.title = ability.label;
    const caption = tile.nextElementSibling;
    if (caption.textContent!==ability.label) caption.textContent = ability.label;
    if (dualSkill && small) {
      const alternate = hammer ? config.abilities[key] : config.altAbilities[key];
      small.textContent = otherCd>0 ? cooldownText(otherCd) : "•";
      small.classList.add("alt-cd");
      small.setAttribute("aria-label",`副形态 ${cooldownText(otherCd ?? 0)}`);
      tile.title += ` · ${alternate.label} ${cooldownText(otherCd ?? 0)}`;
    } else if (small) {
      small.classList.remove("alt-cd");
      small.removeAttribute("aria-label");
      let badge = key==="Q" && qStage>1 ? String(qStage) : "";
      if (key==="R" && p?.r_charges>0 && id==="ahri") badge = `×${p.r_charges}`;
      else if (key==="R" && p?.r_charges>0 && id==="akali") badge = "2";
      else if (key==="E" && p?.e_recast>0 && ["camille","renekton","irelia"].includes(id)) badge = "2";
      else if (id==="zed" && ((key==="W" && p?.e_recast>0) || (key==="R" && p?.r_recast>0))) badge = "⇄";
      small.textContent = badge;
    }
  }
  $("abilityQ").dataset.stage = qStage;
  $("abilityQ").classList.toggle("charged-ability",Boolean(p?.q2_ready));
  const max = maxHp(p,frame), bar = barMax(p,max);
  const ratio = p ? 100*clamp(p.hp/bar) : 0;
  $("hudFill").style.width = `${ratio}%`;
  showShields($("hudShields"),p,bar,ratio);
  showResource($("hudResource"),p);
  $("hudHealth").style.setProperty("--minor-tick",`${10000/bar}%`);
  $("hudHealth").style.setProperty("--major-tick",`${100000/bar}%`);
  $("hudHealth").setAttribute("aria-valuenow",String(p ? Math.round(100*clamp(p.hp/max)) : 0));
  $("hudHp").textContent = p ? `${Math.ceil(p.hp)} / ${Math.ceil(max)}` : "–";
  const details = p ? fighterStatus(p,frame.players[1],abilities) : [];
  if (id==="jayce") {
    details.unshift(hammer ? "墨丘利之锤" : "墨丘利之炮");
    if (p?.w_charges) details.push(`超能电荷 ×${p.w_charges}`);
  }
  if (id==="darius" && p?.buff_left>0) details.push(`血怒 ${p.buff_left.toFixed(1)}s`);
  if (id==="hwei" && subjectNames[p?.hwei_book]) details.unshift(subjectNames[p.hwei_book]);
  $("hudBuff").textContent = details.join(" · ");
  $("hudBuff").hidden = !details.length;
  const range = p ? attackRangeDetails(p,frame.players[1],id) : null;
  const bonus = range ? Math.round(range.bonus) : 0;
  for (const [stat,value] of Object.entries({
    ad:p ? p.ad?.toFixed(1) : null, as:p ? (p.attack_speed ?? p.as ?? config.attackSpeed).toFixed(2) : null,
    ms:p ? Math.round(p.ms) : null, range:range ? `${Math.round(range.base)}${bonus ? ` (+${bonus})` : ""}` : null,
  })) $("stat-"+stat).textContent = value ?? "–";
}
function fighterPanel(p,i,frame) {
  if (mode === "live" && frame.bushes && !p.visible)
    return element("div","fighter","敌方已隐蔽");
  const max = maxHp(p,frame);
  const {config} = championFor(p,frame);
  const abilities = activeAbilities(config,p);
  const f = element("div","fighter");
  f.dataset.seat = i;
  const name = element("div","fighter-name");
  name.append(element("span","",config.name),element("span","",`${Math.ceil(p.hp)} / ${Math.ceil(max)}`));
  const hp = element("div","hp"), fill = element("span","hp-fill"), layer = element("div","shield-layer");
  const bar = barMax(p,max);
  fill.style.width = pct(p.hp/bar);
  showShields(layer,p,bar,100*clamp(p.hp/bar));
  hp.append(fill,layer);
  const resource = element("div","resource");
  resource.setAttribute("role","meter");
  resource.setAttribute("aria-valuemin","0");
  resource.append(element("span","resource-fill"));
  showResource(resource,p);
  const cds = element("div","spells");
  const spells = [["P",p.passive_cd],["Q",qCooldown(p)], ["W",p.w_cd],["E",p.e_cd],
    ["R",p.r_cd],["F",p.flash_used ? Infinity : p.flash_cd]];
  for (const [key,time] of spells) {
    const txt = cooldownText(time);
    const hotkey = key==="Q" && p.q_stage>1 ? `Q${p.q_stage}` : key;
    const badge = element("span",`spell ${time <= .01 ? "ready" : ""}`,`${hotkey} ${txt}`);
    badge.title = `${abilities[key].label} · ${txt}`;
    cds.append(badge);
  }
  f.append(name,hp,resource,cds,element("div","effect",fighterStatus(p,frame.players[1-i],abilities).join(" · ")));
  return f;
}
function updateFrame(frame) {
  state = frame;
  if (mode === "live") updateHud(frame);
  if (frame?.done) setAttackAim(false);
  const names = mode === "replay" ? replay?.participants : ["玩家",$("opponent").selectedOptions[0]?.text || "AI"];
  for (const i of [0,1]) {
    const name = names?.[i] || `席位 ${i+1}`;
    $(`seat${i}`).textContent = frame?.players[i]?.champion
      ? `${championFor(frame.players[i],frame).config.name} · ${name}` : name;
  }
  if (frame) {
    const second = Math.max(0,Math.ceil(frame.limit-frame.t));
    $("clock").textContent = `${String(Math.floor(second/60)).padStart(2,"0")}:${String(second%60).padStart(2,"0")}`;
    $("radius").textContent = frame.radius;
    const visible = mode === "live" ? [1] : [0,1];
    $("fighters").replaceChildren(...visible.map((i)=>fighterPanel(frame.players[i],i,frame)));
  } else {
    $("clock").textContent = "01:00";
    $("fighters").replaceChildren();
  }
  $("result").hidden = !frame?.done;
  if (frame?.done) {
    const winner = frame.score === .5 ? "平局" : `${names?.[frame.score === 1 ? 0 : 1]}获胜`;
    $("result").textContent = `${winner} · ${frame.kill ? "击杀结算" : "限时血量结算"}`;
  }
  const ai = frame?.policy?.[1] || frame?.policy?.[0];
  $("intentValue").textContent = ai ? labels[ai.action[0]] : "–";
  $("trendValue").textContent = frame?.policy ? frame.policy.map((p,i)=>`席位 ${i+1} ${pct(p?.win)}`).join(" · ") : "–";
  $("intentBars").replaceChildren();
  if (ai?.cmd) {
    ai.cmd.forEach((p,i) => {
      const row = element("div","prob");
      const meter = document.createElement("meter"); meter.min = 0; meter.max = 1; meter.value = p;
      row.append(element("span","",labels[i]),meter,element("span","",pct(p)));
      $("intentBars").append(row);
    });
  } else {
    $("intentBars").append(element("p","","对局开始后显示动作概率。"));
  }
  renderChart();
}
function issue(cmd, at) {
  if (!active()) return;
  const [x,y] = at ?? (cursor && scene?.point(...cursor)) ?? state.players[0].pos;
  send({type:"input",cmd,x,y});
}
battle.addEventListener("pointermove",(e) => { cursor = [e.clientX,e.clientY]; });
battle.addEventListener("pointerleave",() => { cursor = null; });
function orderAtPointer(attackMove) {
  const point = cursor && scene?.point(...cursor) || (shown ?? state).players[0].pos;
  const other = (shown ?? state).players[1];
  const hit = targetsEnemy(point,other,attackMove);
  const cmd = hit ? "attack" : attackMove ? "attack_move" : "move";
  issue(cmd,point);
  marker = {point:hit ? other.pos : point,kind:hit ? "target" : cmd,until:performance.now()+480};
  setAttackAim(false);
  drawArena();
}
function aimClick(e,attackMove) {
  $("arena").focus({preventScroll:true});
  cursor = [e.clientX,e.clientY];
  orderAtPointer(attackMove);
}
$("arena").addEventListener("contextmenu",(e) => {
  e.preventDefault();
  if (active()) aimClick(e,false);
});
$("arena").addEventListener("click",(e) => {
  if (e.button===0 && active() && attackAim) aimClick(e,true);
});
$("arena").addEventListener("wheel",(e) => {
  e.preventDefault();
  const multiplier = Math.exp(e.deltaY*(e.deltaMode===1 ? .021 : e.deltaMode===2 ? .45 : .001));
  if (mode==="live") liveZoom = clamp(liveZoom*multiplier,MIN_DISTANCE,MAX_DISTANCE);
  else replayZoom = clamp(replayZoom*multiplier,MIN_DISTANCE,MAX_DISTANCE);
},{passive:false});
document.addEventListener("keydown",(e) => {
  if (e.repeat) {
    if (e.code === "Space" && spaceHeld) e.preventDefault();
    return;
  }
  const focus = document.activeElement?.tagName;
  if (["INPUT","SELECT","TEXTAREA"].includes(focus)) return;
  if (focus === "BUTTON") return;
  if (mode === "live") {
    const key = e.key.toLowerCase();
    if (e.code === "Space" && active()) {
      e.preventDefault();
      spaceHeld = true;
      cameraStatus();
      drawArena();
    } else if (key === "a" && active()) {
      e.preventDefault();
      if ($("quickAttack").checked) orderAtPointer(true);
      else setAttackAim(true);
    } else if (e.key === "Escape") {
      setAttackAim(false);
      if (battle.classList.contains("immersive")) {
        battle.classList.remove("immersive");
        fullscreenChanged();
      }
    } else {
      const cmd = {q:"q",w:"w",e:"e",r:"r",f:"flash",s:"stop"}[key];
      if (cmd) { e.preventDefault(); setAttackAim(false); issue(cmd); }
    }
  } else if (replay) {
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    if (e.key === "ArrowLeft") { e.preventDefault(); seek(frameIndex-1); }
    if (e.key === "ArrowRight") { e.preventDefault(); seek(frameIndex+1); }
  }
});
document.addEventListener("keyup",(e) => {
  if (e.code === "Space" && spaceHeld) {
    e.preventDefault();
    spaceHeld = false;
    cameraStatus();
  }
});
window.addEventListener("blur",() => {
  cursor = null;
  spaceHeld = false;
  cameraStatus();
  setAttackAim(false);
});
document.addEventListener("fullscreenchange",fullscreenChanged);

function seek(index, fromPlayback = false) {
  frameIndex = Math.max(0,Math.min(replay ? replay.frames.length-1 : 0,index));
  $("scrub").value = frameIndex;
  $("frameTime").textContent = `${(replay?.frames[frameIndex]?.t || 0).toFixed(2)} s`;
  updateFrame(replay?.frames[frameIndex]);
  if (!fromPlayback) {
    playTime = state?.t ?? 0;
    prevTime = performance.now();
    drawArena();
  }
}
function togglePlay() {
  if (!replay) return;
  playing = !playing;
  if (playing && frameIndex === replay.frames.length-1) seek(0);
  prevTime = performance.now(); playTime = replay.frames[frameIndex].t;
  $("play").textContent = playing ? "暂停" : "播放";
}
function animate(t) {
  const seconds = Math.min(.05,(t-cameraTime)/1000);
  cameraTime = t;
  const zooming = updateZoom(seconds);
  if (active() && !spaceHeld && cursor && seconds)
    scene?.pan(cursor,$("arena").getBoundingClientRect(),seconds,state.radius,liveDistance);
  if (playing && replay && mode === "replay") {
    playTime += (t-prevTime)/1000 * Number($("replaySpeed").value);
    prevTime = t;
    const next = Math.min(replay.frames.length-1,Math.floor(playTime*replay.hz+1e-6));
    if (next !== frameIndex) seek(next,true);
    if (next === replay.frames.length-1) togglePlay();
  }
  if (marker && t >= marker.until) marker = null;
  if (zooming || (mode === "live" ? state && !state.done : playing)) drawArena(t);
  requestAnimationFrame(animate);
}
$("opponent").onchange = updateOpponentChampions;
$("start").onclick = () => {
  if ($("start").disabled) return;
  const message = {type:"start",opponent:$("opponent").value,temperature:Number($("temperature").value),
                   speed:Number($("speed").value),player_champion:$("playerChampion").value,
                   opponent_champion:$("opponentChampion").value};
  starting = true;
  updateStartButton();
  $("fullscreen").disabled = false;
  liveSpeed = message.speed;
  requestFull();
  setNotice("");
  if (socket?.readyState === WebSocket.OPEN) send(message);
  else { pendingStart = message; connect(); }
};
$("save").onclick = () => send({type:"save"});
$("liveTab").onclick = () => switchMode("live");
$("replayTab").onclick = () => switchMode("replay");
$("focus").onclick = () => setCamera(true);
$("global").onclick = () => setCamera(false);
$("fullscreen").onclick = () => {
  if (document.fullscreenElement === battle) document.exitFullscreen();
  else if (battle.classList.contains("immersive")) {
    battle.classList.remove("immersive");
    fullscreenChanged();
  } else {
    requestFull();
    $("arena").focus({preventScroll:true});
  }
};
$("quickAttack").onchange = () => {
  try { localStorage.setItem("lolrl.quickAttack",String($("quickAttack").checked)); } catch {}
  setAttackAim(false);
  updateAttackHint();
  $("arena").focus({preventScroll:true});
};
$("ghost").onchange = () => { $("arena").focus({preventScroll:true}); draw(); };
$("refresh").onclick = () => catalogue().catch((e)=>setNotice(e.message));
$("load").onclick = async () => {
  if (!$("replays").value) return;
  setNotice("");
  try {
    const response = await fetch(`/api/replay?id=${encodeURIComponent($("replays").value)}`);
    if (!response.ok) throw Error("回放加载失败");
    const file = await response.json();
    if (file.version !== 1 || !file.frames?.length) throw Error("回放格式无效");
    replay = file;
    $("scrub").max = replay.frames.length-1;
    if (playing) togglePlay();
    seek(0);
  } catch (e) { setNotice(e.message); }
};
$("scrub").oninput = () => { seek(Number($("scrub").value)); playTime = state?.t || 0; };
$("play").onclick = togglePlay;
$("back").onclick = () => { if (playing) togglePlay(); seek(frameIndex-1); };
$("next").onclick = () => { if (playing) togglePlay(); seek(frameIndex+1); };
$("chart").onclick = (e) => {
  if (mode !== "replay" || !replay || !axes) return;
  const x = e.clientX - $("chart").getBoundingClientRect().left;
  const t = Math.max(0,Math.min(1,(x-axes.left)/axes.width))*axes.duration;
  seek(Math.round(t*replay.hz));
  playTime = state.t;
};
new ResizeObserver(draw).observe($("arena"));
updateAttackHint();
updateHud();
draw();
catalogue().catch((e)=>setNotice(e.message));
connect();
requestAnimationFrame(animate);
