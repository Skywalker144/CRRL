"""Local HTTP catalogue and real-time WebSocket sessions."""
import argparse
import asyncio
from collections import OrderedDict, deque
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import re
import secrets
import time
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web
import torch

from splab.games.lol.arena import (CHAMPIONS, NUM_CMDS, Cmd, Duel, ROOT, SPEC, entity_limit, load_champion,
                            load_spec, spec_champions, trim_entities)
from splab.provenance import write_json
from splab.games.lol.bots import BOTS, actions
from splab.games.lol.replays import NOOP, Pilot, load_model
from splab.core.trainer import CHECKPOINT_VERSION

STATIC = Path(__file__).resolve().parent / "static"
LOCAL_ASSETS = STATIC.parent / "local_assets"
ASSET_TYPES = {".glb", ".json", ".png", ".jpg", ".jpeg", ".webp"}
CHAMPION_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
ICON_EXTENSIONS = (".png", ".webp", ".jpg", ".jpeg")
CHAMPION_ICONS = ("portrait", "p", "q", "q1", "q2", "q3", "w", "e", "e2", "r", "r2", "f",
                  "hammer_q", "hammer_w", "hammer_e", "hammer_r",
                  "qq", "qw", "qe", "wq", "ww", "we", "eq", "ew", "ee", "wash")
FIGHTERS = {
    "aatrox": ("亚托克斯", "Aatrox", "用三段斩击控制距离，配合位移命中剑锋。"),
    "darius": ("德莱厄斯", "Darius", "用拉拽与外圈挥斧控制间距，叠加出血后斩杀。"),
    "renekton": ("雷克顿", "Renekton", "以两段突进拉扯，积攒怒气强化技能。"),
    "camille": ("卡蜜尔", "Camille", "用钩索改变入场角度，蓄力打出真实伤害并限制对手走位。"),
    "ahri": ("阿狸", "Ahri", "用魅惑创造输出窗口，借突进调整宝珠回程路线。"),
    "jayce": ("杰斯", "Jayce", "用炮形态远程消耗，切换锤形态跃击和击退对手。"),
    "akali": ("阿卡丽", "Akali", "用霞阵掩护走位，穿过潜龙印边缘强化普攻。"),
    "hwei": ("异画师", "Hwei", "选择画册后组合按键，根据距离使用伤害、支援或控制。"),
    "syndra": ("辛德拉", "Syndra", "布置暗黑法球，用击退推动法球或集中火力。"),
    "irelia": ("艾瑞莉娅", "Irelia", "叠加热诚，并用标记刷新利刃冲击。"),
    "ekko": ("艾克", "Ekko", "以多段命中触发共振，用时空断裂回到先前位置。"),
    "talon": ("泰隆", "Talon", "用往返飞刀叠加伤口，借环形墙调整进场角度。"),
    "zed": ("劫", "Zed", "摆放影分身复刻攻击，并用死亡印记收尾。"),
}
HUMAN = {name: int(cmd) for name, cmd in {
    "move": Cmd.MOVE, "attack": Cmd.CHASE, "stop": Cmd.STOP, "q": Cmd.Q, "w": Cmd.W,
    "e": Cmd.E, "r": Cmd.R, "flash": Cmd.FLASH, "attack_move": Cmd.ATTACK_MOVE,
}.items()}
MOVEMENT = (Cmd.MOVE, Cmd.CHASE, Cmd.STOP, Cmd.ATTACK_MOVE)


async def revalidate_frontend(request, response):
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"


class Catalogue:
    def __init__(self, root, device, spec_path):
        self.spec_path = spec_path
        self.root = Path(root).resolve()
        self.device = torch.device(device)
        self.cache = OrderedDict()
        self.metadata = {}

    def files(self, pattern, replay=False):
        found = {}
        for path in self.root.rglob(pattern):
            rel = path.relative_to(self.root)
            if (path.is_file() and path.resolve().is_relative_to(self.root)
                    and not any(part.startswith(".") for part in rel.parts)
                    and (not replay or "replays" in rel.parts)):
                found[rel.as_posix()] = path
        return dict(sorted(found.items(), key=lambda row: row[1].stat().st_mtime_ns, reverse=True))

    def overview(self):
        opponents = [dict(id=f"bot/{name}", name=name, kind="script", champions=CHAMPIONS) for name in BOTS]
        previous = self.metadata
        metadata = {}
        for key, path in self.files("*.pt").items():
            try:
                token = self.cache_key(path)
                if token in previous:
                    champions, bushes = previous[token]
                else:
                    state = self.read_state(path)
                    champions = self.model_champions(state)
                    bushes = state["config"]["environment"].get("enable_bushes", False)
                metadata[token] = champions, bushes
                opponents.append(dict(id=key, name=key, kind="checkpoint", champions=champions,
                                      player_champions=champions if bushes else CHAMPIONS))
            except (ValueError, TypeError, KeyError, RuntimeError, OSError, EOFError, UnpicklingError):
                continue
        self.metadata = metadata
        champions = [dict(id=key, name=FIGHTERS[key][0], name_en=FIGHTERS[key][1], description=FIGHTERS[key][2])
                     for key in CHAMPIONS]
        return dict(champions=champions, opponents=opponents, replays=list(self.files("*.json", True)))

    @staticmethod
    def cache_key(path):
        stat = path.stat()
        return path, stat.st_mtime_ns, stat.st_size

    @staticmethod
    def read_state(path):
        try:
            return torch.load(path, map_location="cpu", weights_only=True, mmap=path.name != "latest.pt")
        except RuntimeError as err:
            if "mmap can only be used" not in str(err):
                raise
            return torch.load(path, map_location="cpu", weights_only=True)

    @staticmethod
    def model_champions(state):
        if (not isinstance(state, dict) or state.get("version") != CHECKPOINT_VERSION
                or state.get("kind") != "splab-policy" or state.get("identity", {}).get("game") != "lol"):
            raise ValueError("未找到可部署的策略权重")
        from_spec = list(dict.fromkeys(spec_champions(state["identity"]["spec"])))
        champions = list(state.get("champions", from_spec))
        if not champions or set(champions) != set(from_spec) or any(c not in CHAMPIONS for c in champions):
            raise ValueError("检查点英雄列表与竞技场规则不一致")
        return champions

    def read_model(self, path):
        state = self.read_state(path)
        return load_model(state, self.device), state["identity"]["spec"], state["config"]["train"]["bf16"], self.model_champions(state)

    async def rival(self, key):
        if key in {f"bot/{name}" for name in BOTS}:
            return key.split("/", 1)[1], load_spec(self.spec_path), False, CHAMPIONS
        path = self.files("*.pt").get(key)
        if path is None:
            raise ValueError("找不到该检查点")
        token = self.cache_key(path)
        if token not in self.cache:
            self.cache[token] = await asyncio.to_thread(self.read_model, path)
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
        return self.cache[token]

    def matchup(self, spec, allowed, own, enemy):
        config = spec if isinstance(spec, dict) else spec[0]
        if own is None:
            own = "aatrox"
        if enemy is None:
            enemy = "aatrox" if "aatrox" in allowed else allowed[0]
        if own not in CHAMPIONS or enemy not in CHAMPIONS:
            raise ValueError("未知的英雄")
        if enemy not in allowed:
            raise ValueError("所选检查点未训练此英雄")
        pool = [spec] if isinstance(spec, dict) else spec
        by_id = {item.get("champion", "aatrox"): item for item in pool}
        arena = config["arena"]

        def seat(champion):
            if champion in by_id:
                result = deepcopy(by_id[champion])
                result["arena"].update(arena)
                return result
            return load_champion(champion, **arena)

        result = seat(own)
        return result if own == enemy else (result, seat(enemy))


def number(value, low, high):
    v = float(value)
    if not math.isfinite(v) or v < low or v > high:
        raise ValueError("输入超出范围")
    return v


class Match:
    def __init__(self, spec, rival, device, seed, temperature, speed, bf16, label):
        self.spec = spec if isinstance(spec, dict) else spec[0]
        self.seed = seed
        self.speed = speed
        self.rival = rival
        self.label = label
        self.game = Duel(spec, seed)
        self.entity_count = entity_limit(spec)
        self.pilot = None if isinstance(rival, str) else Pilot(rival, device, seed+1, temperature, bf16)
        self.queue = deque(maxlen=24)
        self.frames = [self.game.snapshot()]
        self.policy = None

    def queue_input(self, data):
        cmd = HUMAN[data["cmd"]]
        radius = self.spec["arena"]["radius"]
        x, y = (number(data.get(key, 0), -4*radius, 4*radius) for key in ("x", "y"))
        if cmd in MOVEMENT:
            self.queue = deque((a for a in self.queue if a[0] not in MOVEMENT), maxlen=24)
        self.queue.append((cmd, x, y))

    def tick(self):
        arena = self.spec["arena"]
        tick = self.frames[-1]["tick"]
        decision = tick % arena["decision_ticks"] == 0
        enemy = NOOP
        if decision:
            obs = trim_entities(self.game.observe(1), self.entity_count)
            if self.pilot:
                enemy, self.policy = self.pilot.command(obs)
            else:
                enemy = actions(self.rival, obs, [self.seed], tick//arena["decision_ticks"],
                                arena["radius"])[0].tolist()
                self.policy = dict(action=enemy, win=None, cmd=[int(enemy[0] == j) for j in range(NUM_CMDS)],
                                   dir=None, dist=None)
        human = self.queue.popleft() if self.queue else None
        self.game.advance((human or NOOP, enemy), points=(True, False), ticks=1, apply=(human is not None, decision))
        frame = self.game.snapshot()
        frame["policy"] = [None, self.policy]
        self.frames.append(frame)
        return frame

    @staticmethod
    def live_frame(frame):
        if "bushes" not in frame:
            return frame
        # Independent full snapshots remain available to post-game replay.
        own, enemy = frame["players"]
        live = {**frame, "delayed": frame["delayed"][:1], "policy": None}
        if not enemy["visible"]:
            own = {k: v for k, v in own.items() if k not in ("aa_range", "aa_swing")}
            hidden = dict(champion=enemy["champion"], visible=False)
            live.update(players=[own, hidden], events=[], tethers=[], zones=[], objects=[],
                        missiles=[m for m in frame["missiles"] if m["seat"] == 0])
        return live

    def recording(self):
        if "bushes" in self.frames[-1] and not self.frames[-1]["done"]:
            raise ValueError("迷雾对局结束后可保存完整回放")
        return dict(version=1, mode="human", patch=self.spec.get("patch"), hz=self.spec["arena"]["hz"],
                    seed=self.seed, participants=["玩家", self.label],
                    champions=[player["champion"] for player in self.frames[0]["players"]], frames=list(self.frames))


def create_app(root, device, spec_path=SPEC, assets=LOCAL_ASSETS):
    catalog = Catalogue(root, device, spec_path)
    assets = Path(assets).resolve()

    def asset_file(relative):
        parts = Path(relative).parts
        if not parts or any(part.startswith(".") for part in parts):
            return None
        path = (assets / relative).resolve()
        if (path.is_relative_to(assets) and path.suffix.lower() in ASSET_TYPES and path.is_file()):
            return path

    async def index(request):
        return web.FileResponse(STATIC / "index.html")

    async def get_asset(request):
        path = asset_file(request.match_info["path"])
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})

    async def champion_assets(request):
        champion = request.match_info["id"]
        if not CHAMPION_ID.fullmatch(champion):
            return web.json_response({"available": False})
        base = f"champions/{champion}"
        path = asset_file(f"{base}/manifest.json")
        try:
            manifest = json.loads(path.read_text(encoding="utf-8")) if path else {}
        except (OSError, ValueError):
            manifest = {}
        if not isinstance(manifest, dict):
            manifest = {}
        icons = {}
        for key in CHAMPION_ICONS:
            for suffix in ICON_EXTENSIONS:
                relative = f"{base}/{key}{suffix}"
                if asset_file(relative):
                    icons[key] = f"/assets/{relative}"
                    break
        overrides = manifest.get("icons")
        if isinstance(overrides, dict):
            for key, name in overrides.items():
                if (isinstance(name, str) and re.fullmatch(r"[\w.-]+\.(png|jpe?g|webp)", name, re.ASCII)
                        and asset_file(f"{base}/{name}")):
                    icons[key] = f"/assets/{base}/{name}"
        model = f"/assets/{base}/model.glb" if asset_file(f"{base}/model.glb") else None
        return web.json_response({"available": bool(model or icons), "model": model, "icons": icons,
                                  "animations": manifest.get("animations"), "transform": manifest.get("transform"),
                                  "hiddenSubmeshes": manifest.get("hiddenSubmeshes")})

    async def arena_assets(request):
        maps = {}
        for name in ("floor", "floor_normal", "floor_roughness"):
            for extension in (".webp", ".png", ".jpg"):
                path = f"arena/{name}{extension}"
                if asset_file(path):
                    maps[name] = f"/assets/{path}"
                    break
        return web.json_response(maps)

    async def list_files(request):
        return web.json_response(await asyncio.to_thread(catalog.overview))

    async def get_replay(request):
        path = catalog.files("*.json", True).get(request.query.get("id"))
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def socket(request):
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4096)
        await ws.prepare(request)
        match = None
        waiting = False
        deadline = 0.
        while not ws.closed:
            live = bool(match and not waiting and not match.frames[-1]["done"])
            timeout = max(.0001, deadline-time.monotonic()) if live else None
            try:
                msg = await ws.receive(timeout=timeout)
            except asyncio.TimeoutError:
                frame = match.tick()
                now = time.monotonic()
                interval = 1/(match.spec["arena"]["hz"]*match.speed)
                deadline = max(deadline+interval, now-interval)
                await ws.send_json({"type": "frame", "frame": match.live_frame(frame)})
                continue
            if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                break
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                data = json.loads(msg.data)
                mode = data["type"]
                if mode == "start":
                    key = data.get("opponent", "bot/AggressiveQE")
                    model, spec, bf16, champions = await catalog.rival(key)
                    spec = catalog.matchup(spec, champions, data.get("player_champion"), data.get("opponent_champion"))
                    temperature = number(data.get("temperature", .7), 0, 2)
                    speed = number(data.get("speed", 1), .5, 1)
                    seed = int(data["seed"]) if "seed" in data else secrets.randbits(32)
                    if not 0 <= seed < 2**32:
                        raise ValueError("种子超出范围")
                    hold = bool(data.get("hold", False))
                    match = Match(spec, model, catalog.device, seed, temperature, speed, bf16, key)
                    arena = match.spec["arena"]
                    waiting = hold
                    deadline = 0. if waiting else time.monotonic() + 1/(speed*arena["hz"])
                    await ws.send_json({"type": "start", "frame": match.live_frame(match.frames[0]), "seed": seed,
                                        "delay_ms": round(1000*arena["delay_ticks"]/arena["hz"]), "waiting": waiting})
                elif mode == "begin" and match and not match.frames[-1]["done"]:
                    if waiting:
                        waiting = False
                        arena = match.spec["arena"]
                        deadline = time.monotonic() + 1/(match.speed*arena["hz"])
                        await ws.send_json({"type": "began"})
                elif mode == "input":
                    if live:
                        match.queue_input(data)
                    elif not (match and waiting):
                        raise ValueError("当前没有可操作的对局")
                elif mode == "save" and match:
                    name = f"human/replays/duel-{time.time_ns()}.json"
                    await asyncio.to_thread(write_json, catalog.root/name, match.recording())
                    await ws.send_json({"type": "saved", "id": name})
                else:
                    raise ValueError("当前没有可操作的对局")
            except (ValueError, TypeError, KeyError, RuntimeError, OSError, EOFError, UnpicklingError) as err:
                await ws.send_json({"type": "error", "message": str(err)})
        return ws

    app = web.Application()
    app.on_response_prepare.append(revalidate_frontend)
    app.router.add_get("/", index)
    app.router.add_get("/api/catalog", list_files)
    app.router.add_get("/api/replay", get_replay)
    app.router.add_get("/api/champion-assets/{id}", champion_assets)
    app.router.add_get("/api/arena-assets", arena_assets)
    app.router.add_get("/assets/{path:.+}", get_asset)
    app.router.add_get("/ws", socket)
    app.router.add_static("/static", STATIC)
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8765")))
    p.add_argument("--device", default=os.getenv("DEVICE", "cpu"))
    p.add_argument("--runs", default=os.getenv("RUNS_DIR", str(ROOT/"data")))
    p.add_argument("--spec", type=Path, default=Path(os.getenv("ARENA_SPEC", str(SPEC))))
    p.add_argument("--assets", type=Path, default=LOCAL_ASSETS)
    args = p.parse_args()
    torch.set_num_threads(1)
    web.run_app(create_app(args.runs,args.device,args.spec,args.assets), host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
