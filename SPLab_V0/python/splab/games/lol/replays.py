"""LoL live pilot and portable replay capture."""

import numpy as np
import torch

from ...config import Config
from ...core.trainer import verify_policy
from .adapter import Adapter
from .arena import Duel, NUM_CMDS, entity_limit, select_obs, trim_entities
from .bots import actions
from .policy import chosen, command_row, logs, tensor_obs

NOOP = (0, 0, 0)


def load_model(payload, device):
    adapter = Adapter(Config.from_dict(payload["config"]), device)
    verify_policy(payload, adapter)
    model = adapter.model().to(device)
    model.load_state_dict(payload["model"])
    return model.eval().requires_grad_(False)


def amp(device, bf16):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and bf16)


class Pilot:
    def __init__(self, model, device, seed, temperature=.7, bf16=True):
        self.device = torch.device(device)
        self.network = model
        self.hidden = model.initial(1, self.device)
        self.temperature = temperature
        self.bf16 = bf16
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    @torch.inference_mode()
    def command(self, obs):
        o = select_obs(tensor_obs(obs, self.device), (None, None))
        with amp(self.device, self.bf16):
            action, logits, value, self.hidden = self.network.act(o, self.hidden, self.gen, self.temperature)
        cmd = action[..., 0]
        dist = logs(logits if not self.temperature else type(logits)(*(x / self.temperature for x in logits)),
                    o["legal_cmd"])
        direction = command_row(dist.direction, cmd)
        a = action[0, 0].tolist()
        return a, dict(win=float(value[0, 0].sigmoid().item()), action=a, cmd=dist.cmd[0, 0].exp().tolist(),
                       dir=direction[0, 0].exp().tolist() if chosen(o["uses_dir"], cmd).item() else None,
                       dist=dist.distance[0, 0].exp().tolist() if chosen(o["uses_dist"], cmd).item() else None)


def replay(model, spec, *, seed, device, opponent=None, temperature=.7, bf16=True):
    roster = (spec,) if isinstance(spec, dict) else spec
    if len(roster) > 2:
        rng = np.random.default_rng(seed)
        picks = rng.integers(len(roster), size=2)
        roster = [roster[i] for i in picks]
    game = Duel(roster[0] if len(roster) == 1 else roster, seed)
    first = Pilot(model, device, seed, temperature, bf16)
    second = None if opponent else Pilot(model, device, seed+1, temperature, bf16)
    frames = [game.snapshot()]
    a = roster[0]["arena"]
    turn = 0
    entity_count = entity_limit(roster)
    while not frames[-1]["done"]:
        o = trim_entities(game.observe(0), entity_count)
        x, px = first.command(o)
        o = trim_entities(game.observe(1), entity_count)
        if opponent:
            y = actions(opponent, o, [seed], turn, a["radius"])[0].tolist()
            py = {"action": y, "cmd": [int(y[0] == i) for i in range(NUM_CMDS)], "dir": None, "dist": None, "win": None}
        else:
            y, py = second.command(o)
        game.advance((x,y), ticks=1)
        for j in range(a["decision_ticks"]):
            if j:
                game.continue_tick()
            frame = game.snapshot()
            frame["policy"] = [px, py]
            frames.append(frame)
            if frame["done"]:
                break
        turn += 1
    champions = [player.get("champion", "aatrox") for player in frames[0]["players"]]
    return dict(version=1, mode="evaluation" if opponent else "selfplay", patch=roster[0].get("patch"),
                seed=seed, hz=a["hz"], participants=["EMA", opponent or "EMA"], champions=champions, frames=frames)
