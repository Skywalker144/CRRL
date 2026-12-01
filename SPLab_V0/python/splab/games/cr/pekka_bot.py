"""A public-observation opponent for the fixed Pekka bridge-spam deck."""

import numpy as np
from crforge_env.scripted import ScriptedBot

from .catalog import CLASSIC_DECKS


class PekkaBot(ScriptedBot):
    def __init__(self):
        super().__init__(attack_elixir=95000, defend_row=5, support_elixir=45000)

    def bind(self, vector):
        super().bind(vector)
        s = self.schema
        self.cards = {name: vector.card_id(name) for name in CLASSIC_DECKS["pekka-bridge"]}
        self.units = {name: self.unit_facts[card].unit for name, card in self.cards.items()
                      if card in self.unit_facts}
        self.x, self.y, self.hp, self.row, self.kind, self.side, self.flags = (
            s.entity[name] for name in ("x", "y", "hp", "row", "kind", "side", "flags")
        )
        cells = np.arange(s.cols * s.rows)
        self.cy, self.cx = np.divmod(cells, s.cols)
        self.centers = np.column_stack((self.cx, self.cy)) * s.tile_units + s.tile_units // 2
        return self

    def __call__(self, observation, mask, rng):
        s = self.schema
        if s.field(observation, "pending_count") or not mask[1:2305].any():
            return s.wait
        baseline = super().__call__(observation, mask, rng)
        water = s.field(observation, "elixir") - s.field(observation, "elixir_reserved")
        enemy_water = s.field(observation, "enemy_elixir")
        hand = dict(zip(observation[self._hand_card], range(4)))

        def play(name, x, y):
            slot = hand.get(self.cards[name])
            if slot is not None:
                action = s.play(slot, x, y)
                if mask[action]:
                    return action
            return s.wait

        rows = s.entities(observation)
        chars = rows[(rows[:, self.kind] == s.kinds["character"]) &
                     ((rows[:, self.flags] & s.flags["alive"]) != 0)]
        enemy = chars[chars[:, self.side] == 1]
        own = chars[chars[:, self.side] == 0]
        danger = enemy[enemy[:, self.y] < 16500]
        if len(danger):
            unit = danger[danger[:, self.y].argmin()]
            x, y = self._tile(int(unit[self.x]), int(unit[self.y]))
            kind = unit[self.row]
            if 6 <= y <= 14 and (enemy_water + 15000 <= water or not baseline):
                if kind == self.units["BattleRam"]:
                    return play("ElectroWizard", x, max(4, y - 3)) or baseline
                if kind == self.units["Pekka"] and water >= 85000:
                    return play("Pekka", x, max(4, y - 3)) or baseline
            if not baseline and kind == self.units["BattleRam"] and y < 9:
                return play("Zap", x, y)
            return baseline

        left, right = (int(s.field(observation, f"enemy_{lane}_hp")) for lane in ("left", "right"))
        lane = int((right or 9999) < (left or 9999))
        if left == right and baseline:
            lane = int((baseline - 1) % s.cols >= s.cols // 2)
        x = self.lane_cols[lane]
        hp = (left, right)[lane]
        if water >= 97000 and not len(enemy) and not len(own) and self.cards["BattleRam"] not in hand:
            pekka = play("Pekka", x, 1)
            if pekka:
                return pekka
        if hp > 0 and (water >= 92000 or (not baseline and water >= 75000 and hp < 220)):
            poison = play("Poison", x, 25)
            if poison:
                return self.poison_aim(poison, x, enemy, mask)
        if not baseline and water >= 65000:
            push = own[(own[:, self.row] == self.units["Pekka"]) & (own[:, self.y] > 9000)]
            if len(push):
                front = push[push[:, self.y].argmax()]
                px, py = self._tile(int(front[self.x]), int(front[self.y]))
                support = play("EliteArcher", px, min(14, py - 3))
                if support:
                    return support
                if enemy_water <= 30000:
                    for name in ("BattleRam", "Assassin", "Ghost"):
                        pressure = play(name, self.lane_cols[int(px < 9)], 14)
                        if pressure:
                            return pressure
        return baseline

    def poison_aim(self, action, tower_x, enemy, mask):
        s = self.schema
        supports = enemy[np.isin(enemy[:, self.row],
                                 (self.units["EliteArcher"], self.units["ElectroWizard"]))]
        if not len(supports):
            return action
        tiles = s.rows * s.cols
        slot = (action - 1) // tiles
        first = 1 + tiles * slot
        radius = self.spell_facts[self.cards["Poison"]].radius
        tower = np.array([tower_x, 25]) * s.tile_units + s.tile_units // 2
        distance = ((self.centers - tower) ** 2).sum(1)
        candidates = np.flatnonzero(mask[first:first + tiles] & (distance <= radius**2))
        xy = supports[:, [self.x, self.y]]
        hits = (((self.centers[candidates, None] - xy) ** 2).sum(2) <= radius**2).sum(1)
        if not hits.any():
            return action
        pick = np.lexsort((distance[candidates], -hits))[0]
        return int(first + candidates[pick])
