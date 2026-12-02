"""Sampled simultaneous-move MCTS for a two-player zero-sum game."""

from dataclasses import dataclass

import numpy as np
import torch


def sample_candidates(log_policy, k, temperature, rng):
    """Sample unique joint actions from log π[cmd, ...], with one slot per legal command."""
    scores = np.asarray(log_policy, dtype=np.float64)
    legal = np.isfinite(scores)
    commands = np.flatnonzero(legal.reshape(len(scores), -1).any(axis=1))
    if not len(commands) or k < len(commands) or temperature <= 0:
        raise ValueError("Candidate budget must cover all legal commands and temperature must be positive")
    logits = (scores - scores[legal].max()).reshape(len(scores), -1) / temperature
    # Conditional Gumbel-max within each mandatory command, then weighted
    # sampling without replacement over the remaining joint support.
    conditional = logits[commands] + rng.gumbel(size=logits[commands].shape)
    mandatory = commands * logits.shape[1] + conditional.argmax(axis=1)
    remaining = legal.ravel().copy()
    remaining[mandatory] = False
    pool = np.flatnonzero(remaining)
    count = min(k - len(commands), len(pool))
    selected = mandatory
    if count:
        ranks = logits.ravel()[pool] + rng.gumbel(size=len(pool))
        selected = np.r_[mandatory, pool[np.argpartition(ranks, -count)[-count:]]]
    log_weights = logits.ravel()[selected]
    prior = np.exp(log_weights - log_weights.max())
    return np.column_stack(np.unravel_index(selected, scores.shape)), prior / prior.sum()


class _Player:
    def __init__(self, candidates, prior):
        self.actions, self.prior = candidates, prior
        self.regret = np.zeros_like(prior)
        self.strategy_sum = np.zeros_like(prior)
        self.count = np.zeros(len(prior), dtype=int)

    def strategy(self, visits):
        # Guarantee exploration even for a mandatory action with negligible prior.
        bonus = (self.prior + 1 / len(self.prior)) / (1 + self.count)
        bonus /= bonus.sum()
        total = self.regret.sum()
        if total == 0:
            return bonus
        explore = 1 / np.sqrt(1 + visits)
        return (1 - explore) * self.regret / total + explore * bonus


@dataclass
class _Edge:
    child: "_Node | None" = None
    count: int = 0
    value: float = 0.0


class _Node:
    def __init__(self, policies, value, memory, search):
        self.players = tuple(_Player(*sample_candidates(policy, search.k, search.temperature, search.rng))
                             for policy in policies)
        self.value, self.memory = value, memory
        self.edges: dict[tuple[int, int], _Edge] = {}
        self.visits = 0


@dataclass
class SearchResult:
    candidates: tuple
    policy: tuple
    value: float


class SMRegretSearch:
    """step(a,b) returns a terminal seat-zero payoff or None. evaluate consumes
    the current observation and parent recurrent memory, returning both joint
    log policies, a centered seat-zero leaf value, and post-observation memory.
    """
    def __init__(self, k, temperature, rng):
        self.k, self.temperature, self.rng = k, temperature, rng

    def run(self, state, evaluate, simulations, memory=None):
        if simulations < 1:
            raise ValueError("Search requires at least one simulation")
        root = _Node(*evaluate(state, memory), self)
        total = 0.0
        for _ in range(simulations):
            sim, node, path = state.clone(), root, []
            while True:
                strategies = tuple(p.strategy(node.visits) for p in node.players)
                a, b = (self.rng.choice(len(s), p=s) for s in strategies)
                edge = node.edges.setdefault((a, b), _Edge())
                path.append((node, strategies, a, b, edge))
                value = sim.step(node.players[0].actions[a], node.players[1].actions[b])
                if value is not None:
                    break
                if edge.child is None:
                    edge.child = _Node(*evaluate(sim, node.memory), self)
                    value = edge.child.value
                    break
                node = edge.child
            for node, strategies, a, b, edge in reversed(path):
                # Historical pair means are control variates. The sampled
                # residual / own sampling probability makes each deviation's
                # payoff estimate unbiased, conditional on the opponent draw.
                for seat, (player, sigma, choice) in enumerate(zip(node.players, strategies, (a, b))):
                    keys = ((i, b) if seat == 0 else (a, i) for i in range(len(sigma)))
                    pay = np.array([e.value if (e := node.edges.get(key)) and e.count else node.value
                                    for key in keys], dtype=np.float64)
                    pay[choice] += (value - pay[choice]) / sigma[choice]
                    if seat:
                        pay *= -1
                    player.regret = np.maximum(0, player.regret + (pay - sigma @ pay))
                    player.strategy_sum += sigma
                    player.count[choice] += 1
                edge.count += 1
                edge.value += (value - edge.value) / edge.count
                node.visits += 1
            total += value
        return SearchResult(tuple(p.actions for p in root.players),
                            tuple(p.strategy_sum / simulations for p in root.players), total / simulations)


def search_cross_entropy(tree, targets):
    """Forward cross-entropy on the original joint policy. Cheap rows contribute zero."""
    examples = [(i, *target) for i, target in enumerate(targets) if target is not None]
    if not examples:
        return tree.cmd.new_zeros(())
    rows = np.concatenate([np.full(len(weights), i) for i, _, weights in examples])
    choices = np.concatenate([actions for _, actions, _ in examples])
    weights = np.concatenate([weights for _, _, weights in examples])
    device = tree.cmd.device
    rows = torch.as_tensor(rows, device=device)
    cmd, direction, distance = torch.as_tensor(choices, device=device).T
    logp = (tree.cmd[rows, cmd] + tree.heads[0].logits[rows, cmd, direction]
            + tree.heads[1].logits[rows, cmd, direction, distance])
    return -(torch.as_tensor(weights, dtype=logp.dtype, device=device) * logp).sum() / len(targets)
