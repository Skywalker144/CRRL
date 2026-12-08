"""Normalized action trees with optional command and sub-action conditioning.

A head is [..., C, K] for a command-conditioned categorical, or
[..., C, P, K] when its rows also depend on an earlier head's choice.
Inactive heads are deterministic at index zero. All computations use FP32
(or FP64 for FP64 inputs), including under mixed precision.
"""

from dataclasses import dataclass, replace
import math

import torch
from torch import Tensor


def masked_logs(logits: Tensor, legal: Tensor) -> Tensor:
    # All-masked rows belong to unused conditionals. Give them a finite dummy
    # outcome so backward never passes through log_softmax([-inf, ...]).
    fallback = torch.arange(logits.shape[-1], device=logits.device) == 0
    legal = legal | (~legal.any(-1, keepdim=True) & fallback)
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    return logits.to(dtype).masked_fill(~legal, -torch.inf).log_softmax(-1)


def chosen(values: Tensor, index: Tensor) -> Tensor:
    return values.gather(-1, index.long().unsqueeze(-1)).squeeze(-1)


def row(values: Tensor, index: Tensor) -> Tensor:
    tail = values.shape[index.ndim + 1:]
    expanded = index.long().reshape(*index.shape, *((1,) * (1 + len(tail))))
    return values.gather(index.ndim, expanded.expand(*index.shape, 1, *tail)).squeeze(index.ndim)


def categorical_kl(source: Tensor, target: Tensor) -> Tensor:
    support = source.isfinite()
    common = support & target.isfinite()
    difference = source.masked_fill(~common, 0) - target.masked_fill(~common, 0)
    result = (source.exp() * difference).sum(-1)
    return result.masked_fill((support & ~common).any(-1), torch.inf)


def categorical_entropy(logp: Tensor) -> Tensor:
    return -(logp.exp() * logp.masked_fill(~logp.isfinite(), 0)).sum(-1)


def logsumexp(logp: Tensor, axis: int) -> Tensor:
    # The derivative on an impossible slice is zero.
    empty = logp.isneginf().all(axis, keepdim=True)
    return logp.masked_fill(empty, 0).logsumexp(axis).masked_fill(empty.squeeze(axis), -torch.inf)


def weighted(probability: Tensor, value: Tensor) -> Tensor:
    return probability * value.masked_fill(probability == 0, 0)


@dataclass(frozen=True)
class Head:
    logits: Tensor
    active: Tensor
    legal: Tensor | None = None
    parent: int | None = None
    # Leading command rows that are inactive for every observation.
    inactive_prefix: int = 0


@dataclass(frozen=True)
class ActionTree:
    cmd: Tensor
    legal: Tensor
    heads: tuple[Head, ...] = ()

    @classmethod
    def from_logits(cls, cmd: Tensor, legal: Tensor, *heads: Head) -> "ActionTree":
        normalized = []
        for i, head in enumerate(heads):
            if head.parent is not None and not 0 <= head.parent < i:
                raise ValueError("Conditional head parent must precede its child")
            active = head.active & legal
            rows = active.unsqueeze(-1) if head.parent is None else active[..., None, None]
            mask = torch.broadcast_tensors(rows, head.logits)[0] if head.legal is None else rows & head.legal
            normalized.append(replace(head, logits=masked_logs(head.logits, mask), active=active, legal=mask))
        return cls(masked_logs(cmd, legal), legal, tuple(normalized))

    def at(self, index) -> "ActionTree":
        return ActionTree(self.cmd[index], self.legal[index], tuple(
            replace(h, logits=h.logits[index], active=h.active[index],
                    legal=None if h.legal is None else h.legal[index])
            for h in self.heads
        ))

    def detach(self) -> "ActionTree":
        return ActionTree(self.cmd.detach(), self.legal, tuple(
            replace(h, logits=h.logits.detach()) for h in self.heads
        ))

    def uniforms(self) -> "ActionTree":
        return ActionTree.from_logits(torch.zeros_like(self.cmd), self.legal, *(
            replace(h, logits=torch.zeros_like(h.logits)) for h in self.heads
        ))

    def selected(self, action: Tensor, *, centered: bool = False) -> tuple[Tensor, Tensor]:
        choices = action.unbind(-1)

        def pick(logp, index):
            if centered:
                finite = logp.isfinite()
                logp = logp - logp.masked_fill(~finite, 0).sum(-1, keepdim=True) / finite.sum(-1, keepdim=True)
            return chosen(logp, index)

        values = [pick(self.cmd, choices[0])]
        masks = [torch.ones_like(choices[0], dtype=torch.bool)]
        for i, head in enumerate(self.heads):
            logits = row(head.logits, choices[0])
            if head.parent is not None:
                logits = row(logits, choices[1 + head.parent])
            active = chosen(head.active, choices[0])
            values.append(pick(logits, choices[i + 1]).masked_fill(~active, 0))
            masks.append(active)
        return torch.stack(values, -1), torch.stack(masks, -1)

    def sample(self, generator: torch.Generator | None = None, temperature: float = 1.0) -> Tensor:
        def pick(logp):
            if temperature <= torch.finfo(logp.dtype).tiny:
                return logp.argmax(-1)
            noise = torch.empty_like(logp).exponential_(generator=generator)
            return ((logp - logp.amax(-1, keepdim=True)) / temperature - noise.log()).argmax(-1)

        choices = [pick(self.cmd)]
        for head in self.heads:
            logits = row(head.logits, choices[0])
            if head.parent is not None:
                logits = row(logits, choices[1 + head.parent])
            choices.append(pick(logits))
        return torch.stack(choices, -1)

    def conditional_marginals(self, count: int | None = None) -> tuple[Tensor, ...]:
        marginals = []
        for head in self.heads[:count]:
            logp = head.logits
            if head.parent is not None:
                logp = logsumexp(logp + marginals[head.parent].unsqueeze(-1), -2)
            marginals.append(logp)
        return tuple(marginals)

    def expected_heads(self, values: tuple[Tensor, ...], *, detach_weights=False) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        prob = self.cmd.exp().detach() if detach_weights else self.cmd.exp()
        # Only parent probabilities weight child terms in the chain rule.
        count = max((h.parent + 1 for h in self.heads if h.parent is not None), default=0)
        marginals = self.conditional_marginals(count)
        expected, shares = [values[0]], [torch.ones_like(values[0])]
        for head, value in zip(self.heads, values[1:]):
            if head.parent is not None:
                prob_parent = marginals[head.parent].exp()
                value = weighted(prob_parent.detach() if detach_weights else prob_parent, value).sum(-1)
            weight = prob * head.active
            expected.append(weighted(weight, value).sum(-1))
            shares.append(weight.sum(-1))
        return tuple(expected), tuple(shares)

    def conditional_entropies(self) -> tuple[Tensor, ...]:
        return tuple(categorical_entropy(head.logits) for head in self.heads)

    def entropy(self, *, detach_weights=False, conditional=None) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        conditional = self.conditional_entropies() if conditional is None else conditional
        return self.expected_heads((categorical_entropy(self.cmd), *conditional), detach_weights=detach_weights)

    def conditional_joint(self) -> Tensor:
        """Enumerate only the sub-head dimensions, keeping command as an axis."""
        count = len(self.heads)
        joint = self.cmd.new_zeros((*self.cmd.shape, *((1,) * count)))
        for index, head in enumerate(self.heads):
            sizes = [1] * count
            sizes[index] = head.logits.shape[-1]
            if head.parent is not None:
                sizes[head.parent] = head.logits.shape[-2]
            joint = joint + head.logits.reshape(*self.cmd.shape, *sizes)
        return joint.flatten(self.cmd.ndim) if count else joint.unsqueeze(-1)


def chain_kl(source: ActionTree, target: ActionTree) -> tuple[Tensor, ...]:
    if tuple(h.parent for h in source.heads) != tuple(h.parent for h in target.heads):
        raise ValueError("KL operands have different conditional structures")
    return source.expected_heads((categorical_kl(source.cmd, target.cmd), *(
        categorical_kl(a.logits, b.logits) for a, b in zip(source.heads, target.heads)
    )))[0]


def mixture_kl(policy: ActionTree, references: tuple[ActionTree, ...],
               weights: tuple[float, ...] | None = None, *, joint: bool = True) -> Tensor:
    """Reverse KL to an arithmetic mixture; joint=False sums marginal KLs."""
    if not references:
        raise ValueError("An arithmetic mixture needs a reference")
    weights = (1.0,) * len(references) if weights is None else weights
    if len(weights) != len(references) or any(w < 0 or not math.isfinite(w) for w in weights) or not sum(weights):
        raise ValueError("Invalid mixture weights")
    component = torch.stack([ref.cmd + math.log(w / sum(weights))
                             if w else torch.full_like(ref.cmd, -torch.inf)
                             for ref, w in zip(references, weights)])
    cmd = logsumexp(component, 0)
    posterior = component - cmd.masked_fill(~cmd.isfinite(), 0)
    posterior = posterior.masked_fill(~cmd.isfinite().unsqueeze(0), -math.log(len(references)))
    marginal_kl = categorical_kl(policy.cmd, cmd)
    if not policy.heads:
        return marginal_kl
    if joint:
        conditional = logsumexp(
            posterior.unsqueeze(-1) + torch.stack([ref.conditional_joint() for ref in references]), 0)
        terms = categorical_kl(policy.conditional_joint(), conditional)
        return marginal_kl + weighted(policy.cmd.exp(), terms).sum(-1)
    marginals = zip(*(ref.conditional_marginals() for ref in references))
    for current, parts in zip(policy.conditional_marginals(), marginals):
        conditional = logsumexp(posterior.unsqueeze(-1) + torch.stack(parts), 0)
        marginal_kl = marginal_kl + weighted(policy.cmd.exp(), categorical_kl(current, conditional)).sum(-1)
    return marginal_kl
