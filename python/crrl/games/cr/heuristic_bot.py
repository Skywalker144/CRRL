"""A deterministic opponent for level-11 Ladder, using only one seat's public frame."""

from typing import NamedTuple

import numpy as np

from .catalog import CLASSIC_DECKS, Catalog


SIEGE = ("Xbow", "Mortar")
DIRECT = ("GoblinBarrel", "Miner", "GoblinDrill", "Graveyard")
HEAVY = ("Golem", "LavaHound", "Pekka")
RUSH = ("Balloon", "HogRider", "BattleRam", *DIRECT, "RoyalHogs", "Wallbreakers", "IceSpirits", "RageBarbarian")
SUPPORT = ("DarkWitch", "MegaMinion", "BabyDragon", "Musketeer", "Minions", "EliteArcher",
           "ElectroWizard", "GoblinGang", "Assassin", "Ghost")


class Unit(NamedTuple):
    name: str
    x: int
    y: int
    hp: int
    air: bool
    building: bool


def lane(x):
    return 3 if x < 9 else 14


class HeuristicBot:
    def bind(self, vector):
        self.schema = vector.schema
        self.names = vector.vocabulary
        self.cards = Catalog().cards
        self.spells = {self.names[i]: f for i, f in vector.spell_facts().items()}
        self.hunters = {self.names[f.unit] for f in vector.unit_facts().values() if f.buildings_only}
        self.xbow = frozenset(vector.card_id(name) for name in CLASSIC_DECKS["xbow"])
        return self

    def __call__(self, observation, mask, rng):
        s = self.schema
        if not mask[1:s.first_ability].any():
            return s.wait
        board = Board(self, observation, mask)
        return board.decide()


class Board:
    """One decision only. A bound bot can alternate between seats and unrelated games."""

    def __init__(self, bot, obs, mask):
        self.bot, self.mask = bot, mask
        s = bot.schema
        self.possible_mirror = (bot.xbow == frozenset(s.field(obs, "deck").tolist())
                                and all(i < 0 or i in bot.xbow for i in s.field(obs, "enemy_seen").tolist()))
        self.deep_defence = self.possible_mirror and self.defends_deep(obs)
        self.pending = {bot.names[i] for i in s.field(obs, "pending_card").tolist() if i >= 0}
        self.elixir = (s.field(obs, "elixir") - s.field(obs, "elixir_reserved")) / 10000
        self.enemy_elixir = s.field(obs, "enemy_elixir") / 10000
        legal = mask[1:s.first_ability].reshape(s.hand_slots, -1).any(axis=1)
        self.held = {bot.names[i]: slot for slot, i in enumerate(s.field(obs, "hand_card").tolist()) if i >= 0}
        self.hand = {name: slot for name, slot in self.held.items() if legal[slot]}

        left, right = s.field(obs, "enemy_left_hp"), s.field(obs, "enemy_right_hp")
        self.lane = 3 if left and (not right or left <= right) else 14
        self.hp = left if self.lane == 3 else right
        king = s.field(obs, "enemy_king_hp")
        self.tower = (self.lane, 25)
        if not self.hp or 0 < king < self.hp:
            self.tower, self.hp = (8, 29), king

        self.own, self.enemy = [], []
        e, f = s.entity, s.flags
        for row in s.entities(obs).tolist():
            flags = row[e["flags"]]
            if row[e["kind"]] != s.kinds["character"] or not flags & f["alive"]:
                continue
            if row[e["side"]] and flags & (f["hidden"] | f["underground"]):
                continue
            idx = row[e["row"]]
            name = bot.names[idx] if idx >= 0 else ""
            hp = row[e["hp"]]
            if hp == s.unknown:
                hp = row[e["max_hp"]]
            unit = Unit(name, row[e["x"]] // s.tile_units, row[e["y"]] // s.tile_units,
                        hp + max(0, row[e["shield"]]), bool(flags & f["air"]), bool(flags & f["building"]))
            (self.enemy if row[e["side"]] else self.own).append(unit)

    def defends_deep(self, obs):
        """Open with siege until the opponent starts deploying troops further forward."""
        s = self.bot.schema
        shown = s.play_flags["card_shown"] | s.play_flags["point_shown"]
        deep = forward = 0
        count = s.field(obs, "enemy_play_count")
        cards, ys, flags = (s.field(obs, "enemy_play_" + k)[:count].tolist() for k in ("card", "y", "flags"))
        for card, y, visible in zip(cards, ys, flags):
            if visible & shown != shown or card < 0 or not self.bot.cards[self.bot.names[card]]["troop"]:
                continue
            if y >= 25 * s.tile_units:
                deep += 1
            else:
                forward += 1
        return not forward or deep > forward

    def play(self, name, x, y):
        """Snap an obstructed deployment to the nearest open cell of the same slot."""
        slot = self.hand.get(name)
        if slot is None:
            return 0
        s = self.bot.schema
        if 0 <= x < s.cols and 0 <= y < s.rows:
            action = s.play(slot, x, y)
            if self.mask[action]:
                return action
        first = s.play(slot, 0, 0)
        cells = np.flatnonzero(self.mask[first:first + s.cols * s.rows])
        rows, cols = np.divmod(cells, s.cols)
        return int(first + cells[np.argmin((rows - y) ** 2 + (cols - x) ** 2)])

    def decide(self):
        # Finish before spending on defence. The two short-range spells cannot
        # reach a standing princess from the normal deployment half.
        for name in self.hand:
            spell = self.bot.spells.get(name)
            if spell and spell.tower_damage >= self.hp and name not in ("BarbLog", "RoyalDelivery"):
                if not spell.roll:
                    return self.play(name, *self.tower)
                if self.tower[1] == 25:
                    return self.play(name, self.lane, 14)

        # At the deeper of the two bridge rows, only a siege engine aligned
        # with the princess tower can acquire it across the river.
        threat = next((u for u in self.enemy if u.name in SIEGE and
                       (u.y <= 18 or u.y == 19 and abs(u.x - lane(u.x)) <= 1)), None)
        if self.possible_mirror:
            return self.xbow_cycle(threat)
        if self.pending:
            return 0
        if threat and threat.hp > 400:
            for name in ("Rocket", "Lightning", "Tesla", "InfernoTower", "Cannon", "Fireball"):
                if name in self.hand:
                    return self.play(name, threat.x, threat.y if name in self.bot.spells else 13)
        return self.defend() or self.push()

    def xbow_cycle(self, threat):
        # Against cheap ground counters, keep up bridge pressure and punish
        # a depleted opponent with a central X-Bow. Tesla can shoot during
        # the opposing X-Bow's deployment before it locks on to a tower.
        if self.hp <= self.bot.spells["Fireball"].tower_damage and "Fireball" in self.held:
            return 0
        if threat and threat.hp > 300 and "Tesla" in self.hand:
            return self.play("Tesla", threat.x, 13)
        if self.deep_defence:
            # Deep defenders need time to reach the river. Start the X-Bow
            # early, or cycle cheaply while keeping enough elixir to counter.
            if self.pending:
                return 0
            if threat and threat.hp > 250:
                if not any(u.name in ("Tesla", "Knight") for u in self.own):
                    return (self.play("Knight", 8, 10) or self.play("Archer", threat.x, 14)
                            or self.play("Skeletons", 8, 10) or self.play("IceSpirits", threat.x, 14))
                if threat.hp > 600 and "Fireball" in self.hand and not any(u.name == "Tesla" for u in self.own):
                    return self.play("Fireball", threat.x, threat.y)
                return 0
            action = self.defend()
            if action:
                return action
            if "Xbow" in self.hand:
                return self.play("Xbow", self.lane, 13)
            if self.elixir < 7:
                return 0
            return (self.play("IceSpirits", self.lane, 14) or self.play("Skeletons", self.lane, 14)
                    or self.play("Log", self.lane, 14) or self.play("Archer", self.lane, 10)
                    or self.play("Knight", self.lane, 10))
        if threat and threat.hp > 700 and "Fireball" in self.hand and "Tesla" not in self.pending:
            return self.play("Fireball", threat.x, threat.y)
        if not threat and self.enemy_elixir < 2 and "Xbow" in self.hand:
            return self.play("Xbow", 8 if self.lane == 3 else 9, 13)
        if self.elixir < 4 and not (threat or self.pending or self.own):
            return 0
        x = 4 if self.lane == 3 else 13
        for name in ("Knight", "Archer", "Skeletons", "IceSpirits", "Log"):
            if name in self.hand:
                return self.play(name, x, 14)
        return 0

    def defend(self):
        attackers = [u for u in self.enemy if u.y <= 16 and not u.building]
        if not attackers:
            return 0
        cards = self.bot.cards
        front = min(attackers, key=lambda u: u.y)
        group = [u for u in attackers if abs(u.x - front.x) < 6]
        air = any(u.air for u in group)
        mass = sum(u.hp for u in group)
        support = [u for u in self.own if abs(u.x - front.x) < 6 and u.y < 17]
        if len(group) >= 3 and mass >= 450:
            for name in ("Log", "BarbLog", "Arrows", "Zap", "Fireball", "Poison", "Tornado"):
                if name in self.hand and (not air or self.bot.spells[name].hits_air):
                    gap = 5 if self.bot.spells[name].roll else 2
                    return self.play(name, front.x, max(0, front.y - gap))

        # Pull building hunters inward while they can still change targets.
        center = 7 if front.x < 9 else 10
        buildings = [n for n in self.hand if cards[n]["building"] and n not in (*SIEGE, "GoblinDrill")]
        if buildings and front.y > 8 and not any(u.building for u in support):
            if any(u.name in self.bot.hunters for u in group):
                return self.play(buildings[0], center, 10)
        if mass > 200 and sum(u.hp for u in support) < mass:
            defenders = [n for n in self.hand if cards[n]["troop"]
                         and not cards[n].get("buildings_only") and (not air or cards[n]["air"])]
            if defenders:
                name = min(defenders, key=lambda n: cards[n]["cost"])
                if cards[name].get("range", 0) >= 3500:
                    return self.play(name, center, max(5, front.y - 6))
                return self.play(name, front.x, min(14, max(5, front.y - 3)))
            if buildings:
                return self.play(buildings[0], center, 10)
        return 0

    def push(self):
        push = [u for u in self.own if not u.building and u.hp > 550 and u.y >= 8]
        if push and self.elixir >= 5:
            lead = max(push, key=lambda u: u.y)
            x = lane(lead.x)
            if lead.y >= 12:
                for name in RUSH:
                    if name in self.hand:
                        return self.attack(name, x)
            if len(push) < 3:
                for name in SUPPORT:
                    if name in self.hand:
                        return self.play(name, x, min(14, lead.y - 2))
            if lead.y >= 16:
                for name in ("Rage", "Freeze", "Clone", "Poison"):
                    if name in self.hand:
                        return self.play(name, x, lead.y + 2)

        if self.elixir >= 9 and "Xbow" in self.hand:
            return self.play("Xbow", self.lane, 13)
        if self.elixir < 9.3 or not self.hand:
            return 0
        for name in (*HEAVY, "GoblinBarrel", "HogRider", "BattleRam", "Princess"):
            if name in self.hand:
                return self.attack(name, self.lane)

        def priority(name):
            card = self.bot.cards[name]
            if name in SIEGE or name in DIRECT or card.get("buildings_only"):
                return 3
            if card["troop"]:
                return 2
            return int(card["building"])

        return self.attack(max(self.hand, key=priority), self.lane)

    def attack(self, name, x):
        if name in DIRECT:
            return self.play(name, *self.tower)
        card = self.bot.cards[name]
        if card["building"]:
            if name in SIEGE:
                return self.play(name, x, 13)
            return self.play(name, 7 if x == 3 else 10, 10)
        if card["spell"]:
            if name in ("Log", "BarbLog", "RoyalDelivery", "Rage", "Clone"):
                return self.play(name, x, 14)
            return self.play(name, *self.tower)
        back = name in HEAVY or card["cost"] >= 7
        return self.play(name, x, 1 if back else 14)
