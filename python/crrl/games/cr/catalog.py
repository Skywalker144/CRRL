"""Pinned public card and entity descriptors for the 112-card base pool."""

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from .runtime import prepare_runtime

SCAN = Path(__file__).parent / "pools" / "audited.json"
EXTRA = {
    "Miner",
    "GoblinBarrel",
    "Log",
    "BarbLog",
    "RoyalDelivery",
    "RoyalHogs",
    "RoyalRecruits",
    "GoblinDrill",
}
FIELDS = (
    "cost",
    "troop",
    "building",
    "spell",
    "air",
    "ground",
    "buildings_only",
    "flies",
    "hp",
    "damage_per_hit",
    "dps",
    "range",
    "speed",
    "summon_count",
    "splash_radius",
    "spell_radius",
    "spell_damage_per_hit",
    "spell_damage_per_second",
    "effect_duration_ms",
    "target_known",
    "unit_known",
    "shield",
    "lifetime_ms",
)
SCALES = np.array(
    [
        10,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        4000,
        1000,
        600,
        10000,
        150,
        16,
        4000,
        5000,
        800,
        200,
        12000,
        1,
        1,
        1000,
        60000,
    ],
    np.float32,
)


def damage(row):
    value = row.get("Damage") or 0
    return (value.get("BaseDamage") or 0) if isinstance(value, dict) else value


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


FORBIDDEN = ("Clone", "GoblinMachine")


# Values are pinned engine IDs, in each deck's published order.
CLASSIC6 = ("hog-cycle", "log-bait", "xbow", "pekka-bridge", "golem-night-witch", "lava-balloon")

CLASSIC_DECKS = {
    "hog-cycle": (
        "HogRider",
        "IceGolemite",
        "IceSpirits",
        "Skeletons",
        "Musketeer",
        "Cannon",
        "Fireball",
        "Log",
    ),
    "log-bait": (
        "GoblinBarrel",
        "Princess",
        "GoblinGang",
        "Knight",
        "InfernoTower",
        "IceSpirits",
        "Rocket",
        "Log",
    ),
    "lava-balloon": (
        "LavaHound",
        "Balloon",
        "MegaMinion",
        "Minions",
        "Tombstone",
        "Barbarians",
        "Fireball",
        "Zap",
    ),
    "golem-night-witch": (
        "Golem",
        "DarkWitch",
        "BabyDragon",
        "MegaMinion",
        "RageBarbarian",
        "Tornado",
        "Lightning",
        "BarbLog",
    ),
    "pekka-bridge": (
        "Pekka",
        "BattleRam",
        "Assassin",
        "Ghost",
        "ElectroWizard",
        "EliteArcher",
        "Poison",
        "Zap",
    ),
    "xbow": ("Xbow", "Tesla", "Knight", "Archer", "Skeletons", "IceSpirits", "Fireball", "Log"),
    "miner-poison": (
        "Miner",
        "Poison",
        "Valkyrie",
        "ElectroWizard",
        "InfernoTower",
        "Skeletons",
        "IceSpirits",
        "Log",
    ),
    "ice-graveyard": (
        "Graveyard",
        "IceWizard",
        "BabyDragon",
        "Knight",
        "Tombstone",
        "Tornado",
        "Poison",
        "BarbLog",
    ),
    "royal-giant": (
        "RoyalGiant",
        "Fisherman",
        "Hunter",
        "Ghost",
        "ElectroSpirit",
        "Skeletons",
        "Fireball",
        "Log",
    ),
    "recruits-hogs": (
        "RoyalHogs",
        "RoyalRecruits",
        "Firecracker",
        "GoblinCage",
        "ZapMachine",
        "BarbLog",
        "Arrows",
        "Fireball",
    ),
    "giant-princes": (
        "Giant",
        "Prince",
        "DarkPrince",
        "MegaMinion",
        "ElectroWizard",
        "Miner",
        "Fireball",
        "Zap",
    ),
    "electro-giant": (
        "ElectroGiant",
        "Bowler",
        "BabyDragon",
        "InfernoDragon",
        "Tornado",
        "Lightning",
        "Bomber",
        "GoblinCage",
    ),
}


def pool_names(spec):
    if spec in (None, "full112"):
        return None
    if spec == "pekka-bridge":
        return list(CLASSIC_DECKS[spec])
    path = (
        (Path(__file__).parent / "pools" / "classic32.json") if spec == "classic32" else Path(spec)
    )
    names = json.loads(path.read_text())
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("pool must be a JSON list of engine card names")
    return names


def mirror_deck(names):
    """Keep the standard card order for known mirrors and older policy labels."""
    names = tuple(names)
    pool = set(names)
    return next((deck for deck in CLASSIC_DECKS.values() if set(deck) == pool), names)


class Catalog:
    def __init__(self, ban_pair=True, names=None):
        root = prepare_runtime().tables
        scan = json.loads(SCAN.read_text())
        types = {
            r["name"]: r["family"]
            for r in scan["cards"]
            if r["group"] == "A" or (r["group"] == "B" and r["name"] in EXTRA)
        }
        if len(types) != 112 or not EXTRA.issubset(types):
            raise ValueError("112-card pass list mismatch")
        full_types = types
        if names is not None:
            if not 8 <= len(names) == len(set(names)) or set(names) - types.keys():
                raise ValueError("pool requires at least eight distinct accepted cards")
            types = {name: types[name] for name in names}
        self.names = tuple(sorted(types))
        self.audited_names = tuple(sorted(full_types))
        self.forbidden = FORBIDDEN if ban_pair and set(FORBIDDEN) <= types.keys() else ()
        if len(types) == 8 and self.forbidden:
            raise ValueError("pool has no legal deck")
        self.forbidden_ids = tuple(self.names.index(n) for n in self.forbidden)
        tables = {}
        self.hashes = {}
        for t in (
            "spells_characters",
            "spells_buildings",
            "spells_other",
            "characters",
            "buildings",
            "projectiles",
            "area_effect_objects",
            "character_buffs",
            "game_object_filters",
            "actions",
        ):
            raw = (root / (t + ".json")).read_bytes()
            src = json.loads(raw)
            self.hashes[t] = hashlib.sha256(raw).hexdigest()
            if src["content_sha"] != scan["content_sha"] or (
                t in scan["sha256"] and scan["sha256"][t] != self.hashes[t]
            ):
                raise ValueError(f"table fingerprint mismatch: {t}")
            if t != "actions":
                tables[t] = {k: v["columns"] for k, v in src["rows"].items()}
        spells = {
            **tables["spells_characters"],
            **tables["spells_buildings"],
            **tables["spells_other"],
        }
        units = {**tables["characters"], **tables["buildings"]}
        shots = tables["projectiles"]
        self.family = types
        self.entities = {}
        for name, u in units.items():
            p = shots.get(u.get("Projectile"), {})
            hit = damage(u) or damage(p)
            speed = u.get("HitSpeed") or 0
            v = dict(
                air=bool(u.get("AttacksAir")),
                ground=bool(u.get("AttacksGround")),
                buildings_only=bool(u.get("TargetOnlyBuildings")),
                flies=bool(u.get("FlyingHeight")),
                hp=u.get("Hitpoints"),
                damage_per_hit=hit,
                dps=1000 * hit / speed if speed else 0,
                range=u.get("Range"),
                speed=u.get("Speed"),
                splash_radius=p.get("Radius") or u.get("AreaDamageRadius"),
                shield=u.get("ShieldHitpoints"),
                lifetime_ms=u.get("LifeTime"),
                target_known=bool(u.get("AttacksAir") or u.get("AttacksGround")),
                unit_known=1,
                building=bool(u.get("IsBuilding") or name in tables["buildings"]),
                troop=name in tables["characters"],
            )
            self.entities[name] = v
        self.cards = {}
        self.unit_elixir = {}
        self.public_unit_cost = {}
        self.boundary_snapped_cards = set()
        for name in self.audited_names:
            s = spells[name]
            a = tables["area_effect_objects"].get(s.get("AreaEffectObject"), {})
            proj = shots.get(s.get("Projectile") or a.get("Projectile"), {})
            chained = shots.get(proj.get("SpawnProjectile"), {})
            effect = tables["area_effect_objects"].get(proj.get("AreaEffectObject"), {})
            buff = tables["character_buffs"].get(a.get("Buff") or effect.get("Buff"), {})
            resolved = [
                (s.get("SummonCharacter"), s.get("SummonNumber") or 1),
                (s.get("SummonCharacterSecond"), s.get("SummonCharacterSecondCount") or 1),
            ]
            resolved.extend((u, 1) for u in s.get("SummonCharactersList") or [])
            placement = next((units[u] for u, _ in resolved if u in units), {})
            if placement.get("IsBuilding") and not s.get("SpellAsDeploy"):
                radius = placement.get("CollisionRadius") or 0
                footprint = placement.get("TileSizeOverride") or (radius + 499) // 500 + 1
                if footprint % 2 == 0:
                    self.boundary_snapped_cards.add(name)
            if not any(u for u, _ in resolved):
                for obj in (proj, chained, a):
                    if obj.get("SpawnCharacter"):
                        resolved.append(
                            (obj["SpawnCharacter"], obj.get("SpawnCharacterCount") or 1)
                        )
                        break
            group = [(self.entities[u], n) for u, n in resolved if u in self.entities]
            count = sum(n for _, n in group)
            vals = (
                {k: sum((v.get(k) or 0) * n for v, n in group) / count for k in FIELDS}
                if count
                else {}
            )
            for k in ("air", "ground", "flies", "target_known"):
                vals[k] = any(v[k] for v, _ in group)
            typ = full_types[name]
            vals.update(
                cost=s["ManaCost"],
                troop=typ == "Troop",
                building=typ == "Building",
                spell=typ == "Spell",
                summon_count=count,
            )
            if typ == "Spell":
                filt = tables["game_object_filters"].get(a.get("Filter"), {})
                tags = filt.get("Filters") or []
                vals.update(
                    air=bool(proj.get("AoeToAir") or (filt and "Flying" not in tags)),
                    ground=bool(proj.get("AoeToGround") or (filt and "Ground" not in tags)),
                    target_known=bool(filt or proj.get("AoeToGround") or proj.get("AoeToAir")),
                    spell_radius=s.get("Radius")
                    or a.get("Radius")
                    or proj.get("Radius")
                    or chained.get("Radius"),
                    spell_damage_per_hit=damage(proj)
                    or damage(chained)
                    or damage(a)
                    or damage(effect),
                    spell_damage_per_second=buff.get("DamagePerSecond"),
                    effect_duration_ms=a.get("LifeDuration"),
                )
            self.cards[name] = vals
            if count:
                for unit, _ in resolved:
                    if unit in self.entities:
                        cost = round(1000 * vals["cost"] / count)
                        self.public_unit_cost[unit] = max(cost, self.public_unit_cost.get(unit, 0))
            if count and name in self.family:
                for unit, _ in resolved:
                    if unit in self.entities:
                        self.unit_elixir[unit] = vals["cost"] / count
        if "BattleRam" in self.family:
            # Value the two surviving Barbarians at half the original four-elixir Ram.
            self.unit_elixir["Barbarian"] = self.cards["BattleRam"]["cost"] / 4
        self.descriptor_signature = digest(
            (self.audited_names, FIELDS, SCALES.tolist(), self.hashes, self.cards, self.entities)
        )
        self.signature = digest((self.descriptor_signature, self.names, self.forbidden))
        self.buffs = tables["character_buffs"]

    def buff_matrix(self, names):
        columns = ("SpeedMultiplier", "HitSpeedMultiplier", "SpawnSpeedMultiplier", "DamageMultiplier",
                   "DamagePerSecond", "HealPerSecond", "DamageReduction", "HitFrequency", "Invisible")
        scales = np.array([100, 100, 100, 100, 400, 400, 100, 1000, 1], np.float32)
        matrix = np.zeros((len(names) + 1, len(columns) + 1), np.float32)
        for index, name in enumerate(names, start=1):
            if name in self.buffs:
                row = self.buffs[name]
                matrix[index, :-1] = np.array([row.get(key) or 0 for key in columns]) / scales
                matrix[index, -1] = 1
        return matrix.clip(-4, 4)

    def matrix(self, names, *, entity=False, public_effects=False):
        lookup = self.entities if entity else self.cards
        if entity and public_effects and "Poison" in self.cards:
            lookup = {**lookup, "Poison": self.cards["Poison"]}
        values = np.asarray(
            [[lookup.get(n, {}).get(k) or 0 for k in FIELDS] for n in names], np.float32
        )
        return np.clip(values / SCALES, -4, 4)

    def manifest(self):
        return dict(
            names=self.names,
            forbidden_pair=self.forbidden,
            fields=FIELDS,
            scales=SCALES.tolist(),
            data="16.635.8",
            table_sha256=self.hashes,
            signature=self.signature,
            raw={name: [self.cards[name].get(k) or 0 for k in FIELDS] for name in self.names},
            family=self.family,
        )

    def draw_ids(self, rng):
        # Rejection from uniform subsets preserves equal probability for every legal deck.
        while True:
            deck = np.sort(rng.choice(len(self.names), 8, replace=False))
            if not self.forbidden_ids or not all(i in deck for i in self.forbidden_ids):
                return deck

    def draw_names(self, rng):
        return [self.names[k] for k in self.draw_ids(rng)]

    def decks(self, seed):
        if len(self.names) == 8:
            deck = mirror_deck(self.names)
            return deck, deck
        rng = np.random.default_rng([0xD3C, int(seed)])
        return self.draw_names(rng), self.draw_names(rng)

    def classic_decks(self, names=CLASSIC_DECKS):
        decks = tuple(CLASSIC_DECKS[name] for name in names)
        for deck in decks:
            if len(deck) != 8 or len(set(deck)) != 8 or set(deck) - self.family.keys():
                raise ValueError(f"classic deck not supported by current pool: {deck}")
            if self.forbidden and set(self.forbidden) <= set(deck):
                raise ValueError(f"forbidden pair in classic deck: {deck}")
        return decks

    def classic_plan(self, seeds, batch_seed, names=CLASSIC6):
        """Stratify over ordered matchups, including mirrors."""
        rng = np.random.default_rng([0xC6, batch_seed])
        pairs = tuple(product(self.classic_decks(names), repeat=2))
        if len(set(map(int, seeds))) != len(seeds):
            raise ValueError("Duplicate native seeds in deal plan")
        copies, extra = divmod(len(seeds), len(pairs))
        indices = np.concatenate((np.tile(np.arange(len(pairs)), copies), rng.permutation(len(pairs))[:extra]))
        rng.shuffle(indices)
        return {int(seed): pairs[i] for seed, i in zip(seeds, indices)}
