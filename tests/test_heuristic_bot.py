"""Public-information and native action checks for the built-in heuristic opponent."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from crrl.evaluation import match
from crrl.games.cr.adapter import Adapter
from crrl.games.cr.heuristic_bot import HeuristicBot
from crrl.games.cr.parallel import OpeningPlan
from test_cr_architectures import config

pytestmark = pytest.mark.native_cr


def adapter_for(deck):
    base = config()
    return Adapter(replace(base, environment=replace(base.environment, deck=deck)), "cpu")


def test_every_audited_card_has_a_legal_play():
    adapter = adapter_for("random")
    names = adapter.catalog.names
    # Group the audited cards into legal decks and vary the shuffle until every
    # card has appeared in an actual starting hand on at least one side.
    decks = [names[i:i + 8] for i in range(0, len(names), 8)]
    seen = set()
    with closing(adapter.session(len(decks), 55)) as session:
        a = session.arena
        bot = HeuristicBot().bind(a.v)
        s = a.s
        for attempt in range(12):
            seeds = tuple(range(attempt * len(decks), (attempt + 1) * len(decks)))
            plan = OpeningPlan(seeds, tuple((deck, deck) for deck in decks))
            session.reset_episode(attempt, shaping=False, opening=plan)
            for _ in range(60):
                if a.get("elixir").min() >= 100000:
                    break
                session.step(np.zeros((a.b, 2), dtype=int))
            assert a.get("elixir").min() >= 100000
            for i, obs in enumerate(a.raw):
                mask = a.v.masks[divmod(i, 2)]
                for slot, card in enumerate(s.field(obs, "hand_card")):
                    name = a.v.vocabulary[card]
                    if name in seen:
                        continue
                    only = np.zeros_like(mask)
                    first = s.play(slot, 0, 0)
                    span = slice(first, first + s.rows * s.cols)
                    only[s.wait] = True
                    only[span] = mask[span]
                    action = bot(obs, only, None)
                    assert action and only[action], name
                    seen.add(name)
            if len(seen) == len(names):
                break
    assert seen == set(names)


def test_xbow_public_reaction_and_finish():
    adapter = adapter_for("xbow")
    with closing(adapter.session(8, 617)) as session:
        a = session.arena
        bot = HeuristicBot().bind(a.v)
        s = a.s
        for _ in range(48):
            session.step(np.zeros((a.b, 2), dtype=int))
        for seat in (0, 1):
            i = next(i for i in range(seat, a.b, 2) if a.v.card_id("Tesla") in a.get("hand_card")[i])
            mask = a.v.masks[divmod(i, 2)]
            obs = a.raw[i].copy()
            assert bot(obs, np.zeros_like(mask), None) == s.wait
            # Simulate a visible bridge X-Bow. No opponent hand or session data is passed.
            index = s.field(obs, "entity_count")
            obs[s.header["entity_count"][0]] += 1
            enemy = s.entities(obs)[index]
            for key, value in dict(kind=s.kinds["character"], flags=s.flags["alive"] | s.flags["building"],
                                   side=1, row=a.v.card_id("Xbow"), x=3500, y=18500, hp=1600).items():
                enemy[s.entity[key]] = value
            action = bot(obs, mask, None)
            slot, x, y = s.decode(action)
            assert mask[action] and a.get("hand_card")[i, slot] == a.v.card_id("Tesla")
            assert abs(x - 3) <= 1 and y == 13
            j = next(i for i in range(seat, a.b, 2) if a.v.card_id("Fireball") in a.get("hand_card")[i])
            lethal = a.raw[j].copy()
            lethal[s.header["enemy_left_hp"][0]] = 100
            slot, x, y = s.decode(bot(lethal, a.v.masks[divmod(j, 2)], None))
            assert a.get("hand_card")[j, slot] == a.v.card_id("Fireball") and (x, y) == (3, 25)
            assert bot(obs, mask, None) == action


def test_random_decks_play_to_completion_and_cache_both_orders(tmp_path):
    adapter = adapter_for("random")
    bots = "bot:HeuristicBot", "bot:ScriptedBot"
    result = match(adapter, *bots, pairs=2, seed=313, cache=tmp_path)
    assert result.games == 4
    assert match(adapter, *reversed(bots), pairs=2, seed=313, cache=tmp_path) == result.reversed()
    assert len(list(tmp_path.glob("*.json"))) == 1
