"""LoL 1v1 v6 observations, recurrent policy and native batch session."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ...config import Config
from ...core.action_space import categorical_entropy, chosen, row
from ...core.sm_search import SMRegretSearch
from ..base import Observation, PolicyOutput, Prediction, Transition, frame_rows
from .arena import (ACTION_FIELDS, ENCODER_FIELDS, FIELDS, METRICS, NUM_DISTS, Batch, Cmd, entity_limit,
                    load_champion, trim_entities)
from .bots import BOTS, actions
from .policy import Policy, PrefixOrder, PrivilegedCritic, logs, sample_terms, tensor_obs
from .tactics import summarize as summarize_tactics


class ArenaSession:
    def __init__(self, adapter, games, seed, training):
        self.adapter = adapter
        self.native = Batch(adapter.spec, games, seed, adapter.config.environment.threads, mirror=training)
        self.games = games
        self.seeds = [(seed + 0x61C8864680B583EB * i) % (1 << 64) for i in range(games)]
        self.turn = 0
        self.training = training
        self.capture_aux = training and adapter.config.train.auxiliary_weight > 0
        self._next = None

    def fields(self, observation, keys):
        return {k: np.ascontiguousarray(v).reshape(self.games * 2, *v.shape[2:])
                for k, v in trim_entities(observation, self.adapter.entities).items() if k in keys}

    def observe(self, *, training=False):
        native = self.native.observe() if self._next is None else self._next
        self._next = None
        public = self.fields(native, (*ENCODER_FIELDS, *ACTION_FIELDS))
        private = {}
        if self.training and training and (self.adapter.config.network.privileged_critic
                                           or self.adapter.config.train.auxiliary_weight):
            private = self.fields(self.native.observe_privileged(),
                                  (*ENCODER_FIELDS, "privileged_feat", "belief_target", "belief_cast"))
        return Observation(public, private)

    def step(self, orders, live_games=None):
        done, score, stats = self.native.advance(orders.astype(np.int32).reshape(self.games, 2, 3))
        if live_games is not None:
            done &= live_games
        self.turn += 1
        if self.capture_aux:
            self._next = self.native.observe()
            post = self._next["fighter_feat"][:, :, 0, FIELDS["fighter_feat"]["hp"]]
            hp = post[:, 0] - post[:, 1]
            hp[done] = stats[done, METRICS.index("hp_diff")]
            self.hp = np.column_stack((hp, -hp)).reshape(-1)
        metrics = {key: total for key, total in zip(METRICS, stats[done].sum(axis=0))} if done.any() else None
        env = self.adapter.config.environment
        terminal = None
        if self.training and (env.timeout_value >= 0 or env.kill_time_bonus > 0):
            s0 = score.astype(np.float32, copy=True)
            s1 = (1.0 - score).astype(np.float32)
            kills = stats[:, METRICS.index("kill")].astype(bool)
            if env.timeout_value >= 0:
                timeout = done & ~kills
                s0[timeout] = s1[timeout] = env.timeout_value
            if env.kill_time_bonus > 0:
                killed = done & kills
                duration = stats[killed, METRICS.index("duration")] / self.adapter.limit
                decay = 1.0 - env.kill_time_bonus * np.clip(duration, 0.0, 1.0)
                s0[killed] *= decay
                s1[killed] *= decay
            terminal = np.column_stack((s0, s1))
        return Transition(done, score, np.zeros(self.games * 2, dtype=np.float32), metrics, terminal=terminal)

    def bot(self, name, obs, seats):
        return actions(name, obs, np.asarray(self.seeds, dtype=np.uint64)[seats // 2], self.turn,
                       self.adapter.radius)

    def close(self):
        self.native = None


class Adapter:
    recurrent = True
    fixed_episode_batch = False
    prefix_public_fields = ENCODER_FIELDS
    prefix_private_fields = (*ENCODER_FIELDS, "privileged_feat")
    head_names = ("cmd", "dir", "dist")
    bots = BOTS

    def __init__(self, config: Config, device):
        self.config, self.device = config, torch.device(device)
        options = {} if config.environment.limit is None else {"limit": config.environment.limit}
        if config.environment.enable_bushes:
            options["enable_bushes"] = True
        specs = [load_champion(name, **options) for name in config.environment.champions]
        self.spec = specs[0] if len(specs) == 1 else specs
        self.entities = entity_limit(self.spec)
        self.radius = specs[0]["arena"]["radius"]
        arena = specs[0]["arena"]
        self.limit = float(arena["limit"])
        self.max_steps = math.ceil(arena["limit"] * arena["hz"] / arena["decision_ticks"]) + 2

    summarize_metrics = staticmethod(summarize_tactics)

    def identity(self):
        return {"game": "lol", "spec": self.spec}

    def model(self):
        n = self.config.network
        bias = 1.1 if self.config.selfplay.prior_mode == "game_default" else 0.0
        return Policy(n.width, n.layers, n.auxiliary, bias, n.entity_dim, bushes=self.config.environment.enable_bushes)

    def critic(self):
        n = self.config.network
        if n.privileged_critic:
            return PrivilegedCritic(n.width, n.layers, n.entity_dim,
                                    command_values=bool(self.config.selfplay.cf_regret_weight),
                                    bushes=self.config.environment.enable_bushes)
        return None

    def session(self, games, seed, *, training=False):
        return ArenaSession(self, games, seed, training)

    def amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16,
                              enabled=self.device.type == "cuda" and self.config.train.bf16)

    def initial(self, model, rows, device):
        return model.initial(rows, device)

    def act(self, model, obs, state, generator, temperature=1.0):
        public = {k: v[None] for k, v in tensor_obs(obs, self.device).items()}
        with self.amp():
            action, raw, value, state = model.act(public, state, generator, temperature)
        logp = sample_terms(logs(raw, public["legal_cmd"]), action, public)
        behavior = None
        if temperature != 1:
            if temperature <= torch.finfo(raw.cmd.dtype).tiny:
                behavior = torch.zeros_like(logp[0])
            else:
                masked = raw._replace(cmd=raw.cmd.masked_fill(~public["legal_cmd"], -torch.inf))
                scaled = type(raw)(*((x - x.amax(-1, keepdim=True)) / temperature for x in masked))
                behavior = sample_terms(logs(scaled, public["legal_cmd"]), action, public)[0]
        return PolicyOutput(action[0], logp[0], value[0].sigmoid(), state, behavior_logp=behavior)

    @torch.no_grad()
    def search(self, duel, models, hidden, simulations, rng):
        """Return search targets, original root value readouts and post-root LSTM states."""
        if self.config.environment.enable_bushes:
            raise ValueError("Full-state search cannot act under fog of war")
        cfg = self.config.selfplay
        root = None

        def evaluate(state, memory):
            nonlocal root
            obs = trim_entities(state.observe_pair(), self.entities)
            public = {k: v[None] for k, v in tensor_obs(obs, self.device).items()}
            groups = (slice(None),) if models[0] is models[1] else (slice(0, 1), slice(1, 2))
            policies, values, states = [], [], []
            for model, seats in zip(models, groups):
                pred = self.forward(model, {k: v[:, seats] for k, v in public.items()}, memory[:, :, seats])
                tree = pred.policy
                joint = tree.cmd[..., None, None] + tree.heads[0].logits[..., None] + tree.heads[1].logits
                policies.extend(joint[0].cpu().numpy())
                values.extend(pred.value[0].sigmoid().cpu().tolist())
                states.append(pred.state)
            next_memory = states[0] if len(states) == 1 else torch.cat(states, dim=2)
            if root is None:
                root = values, next_memory
            return policies, values[0] - values[1], next_memory

        search = SMRegretSearch(cfg.search_candidates, cfg.search_temperature, rng)
        result = search.run(duel, evaluate, simulations, hidden)
        return result, *root

    def forward(self, model, obs, state, *, auxiliary=False):
        with self.amp():
            trunk, value, aux, state = model(obs, state, auxiliary=auxiliary)
            policy = model.distribution(trunk, obs)
        return Prediction(policy, value, state, aux or ())

    def critic_value(self, model, obs, state):
        with self.amp():
            return model(obs, state)

    def training_critic(self, model, private, state, pred):
        with self.amp():
            value, _, q = model.evaluate(private, state, with_q=True)
            return value, q

    def prefix_order(self, lengths):
        return PrefixOrder(torch.from_numpy(lengths), self.device)

    def rehydrate(self, model, order, obs, hidden=None):
        with self.amp():
            return order.rehydrate(model, obs, hidden)

    @staticmethod
    def rollout_metrics(rollout):
        active = rollout.active
        if not active.any():
            return {}
        actions = rollout.actions[active]
        cmds = actions[:, 0]
        dists = actions[:, 2]
        total = float(len(cmds))
        counts = np.bincount(cmds, minlength=11)
        out = {
            "cmd_move_share": float(counts[int(Cmd.MOVE)] / total),
            "cmd_aa_share": float((counts[int(Cmd.ATTACK)] + counts[int(Cmd.ATTACK_MOVE)]) / total),
            "cmd_q_share": float(counts[int(Cmd.Q)] / total),
            "cmd_w_share": float(counts[int(Cmd.W)] / total),
            "cmd_e_share": float(counts[int(Cmd.E)] / total),
            "cmd_r_share": float(counts[int(Cmd.R)] / total),
            "cmd_flash_share": float(counts[int(Cmd.FLASH)] / total),
        }
        denom = max(1, NUM_DISTS - 1)
        e_mask = cmds == int(Cmd.E)
        if e_mask.any():
            out["e_dist_mean"] = float(dists[e_mask].mean() / denom)
        f_mask = cmds == int(Cmd.FLASH)
        if f_mask.any():
            out["flash_dist_mean"] = float(dists[f_mask].mean() / denom)
        return out

    rows = staticmethod(frame_rows)

    @staticmethod
    def idle(actions):
        return actions[..., 0] <= int(Cmd.MOVE)

    def extra_metrics(self, current, public, actions):
        direction, distance = current.heads
        weights = current.cmd.exp() * direction.active
        dir_entropy = categorical_entropy(direction.logits)
        move = weights[..., Cmd.MOVE]
        skill = weights.clone()
        skill[..., Cmd.MOVE] = 0
        cmd, direct = actions[..., 0], actions[..., 1]
        dist_active = chosen(distance.active, cmd)
        dist_entropy = categorical_entropy(row(row(distance.logits, cmd), direct))
        return dict(cond_entropy_cmd=categorical_entropy(current.cmd).mean(),
                    cond_entropy_move=(dir_entropy[..., Cmd.MOVE] * move).sum() / move.sum().clamp_min(1e-6),
                    cond_entropy_skill=(dir_entropy * skill).sum() / skill.sum().clamp_min(1e-6),
                    cond_entropy_dist=(dist_entropy * dist_active).sum() / dist_active.sum().clamp_min(1))

    def entropy_barrier(self, tree, alpha: float, *, actions=None):
        direction, distance = tree.heads
        dir_entropy = categorical_entropy(direction.logits)
        weights = tree.cmd.detach().exp() * direction.active
        move_weight = weights[..., Cmd.MOVE]
        skill_weights = weights.clone()
        skill_weights[..., Cmd.MOVE] = 0

        def hinge(entropy, share, target):
            return share * F.relu(target - entropy / share.clamp_min(1e-6)).square()

        move_share = move_weight.mean()
        skill_share = skill_weights.sum(-1).mean()
        cmd_loss = F.relu(0.22 - categorical_entropy(tree.cmd).mean()).square()
        move_loss = hinge((dir_entropy[..., Cmd.MOVE] * move_weight).mean(), move_share, 0.45)
        skill_loss = hinge((dir_entropy * skill_weights).sum(-1).mean(), skill_share, 0.15)
        # LOLRL measures distance at the sampled command and direction.
        if actions is not None:
            cmd, direct = actions[..., 0], actions[..., 1]
            dist_active = chosen(distance.active, cmd)
            dist_entropy = categorical_entropy(row(row(distance.logits, cmd), direct))
            dist_loss = hinge((dist_entropy * dist_active).mean(), dist_active.float().mean(), 0.15)
        else:
            entropy, shares = tree.entropy(detach_weights=True)
            dist_loss = hinge(entropy[-1].mean(), shares[-1].mean(), 0.15)
        return alpha * (cmd_loss + move_loss * (move_share > 1e-6)
                        + skill_loss * (skill_share > 1e-6) + dist_loss)

    def auxiliary(self, pred, private, targets, index, mask):
        hp, position, velocity, cast = pred.aux
        target = private["belief_target"][mask]
        p = F.smooth_l1_loss(position[mask], target[..., :2])
        v = F.smooth_l1_loss(velocity[mask], target[..., 2:])
        label = private["belief_cast"].reshape(cast.shape[:-1])[mask].long()
        belief = p + v + F.cross_entropy(cast[mask], label)
        hp_target, valid = (torch.as_tensor(v[index], device=self.device)[mask]
                            for v in (targets["hp"], targets["hp_valid"]))
        hp_loss = (hp[mask] - hp_target).square()
        hp_term = 0.5 * (hp_loss[:, 0].mean() + (hp_loss[:, 1] * valid).sum() / valid.sum().clamp_min(1))
        self.last_aux_metrics = dict(aux_belief_loss=belief.detach(), aux_hp_loss=hp_term.detach())
        return belief + hp_term

    def targets(self, done, hp_after):
        t = np.arange(len(done))[:, None]
        end = np.minimum.accumulate(np.where(done, t, len(done))[::-1], axis=0)[::-1]
        final = np.minimum(end, len(done) - 1)
        short = np.take_along_axis(hp_after, np.minimum(t + 12, final), 0)
        last = np.take_along_axis(hp_after, final, 0)
        return {"hp": np.stack((short, last), -1), "hp_valid": end < len(done)}
