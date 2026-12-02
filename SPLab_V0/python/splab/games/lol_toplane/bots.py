"""A seat-local Aatrox lane bot. All coordinates use the friendly-forward frame."""

import math

import numpy as np

from . import Cmd, FIELDS, Item, Kind, N_DIR, N_DIST

G, F, U = (FIELDS[k] for k in ("global", "fighters", "entities"))


def _order(obs, row):
    own, enemy = obs["fighters"][row]
    units = obs["entities"][row, obs["entity_mask"][row]]
    legal, shop = obs["legal_cmd"][row], obs["legal_shop"][row]
    home = obs["global"][row, G["in_fountain"]]
    x, y = own[F["x"]], own[F["y"]]
    health = own[F["hp"]] / own[F["max_hp"]]
    slots = list(own[F["slot0"]:F["slot0"] + 6])

    def aim(cmd, tx, ty):
        angle = math.atan2(ty-y, tx-x)
        direction = round(angle*N_DIR/(2*math.pi)) % N_DIR
        distance = (min(N_DIST-1, max(0, round((math.hypot(tx-x, ty-y)-120)/220)))
                    if cmd == Cmd.MOVE else 0)
        return cmd, direction, distance, 0

    wait = (Cmd.WAIT, 0, 0, 0)
    if home and legal[Cmd.BUY]:
        if Item.DORANS_BLADE not in slots:
            wanted = [Item.DORANS_BLADE]
        else:
            wanted = [Item.SUNDERED_SKY, Item.PLATED_STEELCAPS, Item.CAULFIELDS_WARHAMMER,
                      Item.PICKAXE, Item.RUBY_CRYSTAL, Item.LONG_SWORD, Item.BOOTS, Item.HEALTH_POTION]
        for item in wanted:
            if shop[item] and (item not in slots or (item == Item.LONG_SWORD and slots.count(item) < 2)):
                return Cmd.BUY, 0, 0, item
    if own[F["aa_windup"]] or own[F["recall"]] or (home and health < .90):
        return wait
    if legal[Cmd.POTION] and health < .7:
        return Cmd.POTION, 0, 0, 0
    if not legal[Cmd.MOVE]:
        return wait
    ex, ey = enemy[F["x"]], enemy[F["y"]]
    visible = obs["fighter_mask"][row, 1]
    enemy_distance = math.hypot(ex-x, ey-y) if visible else math.inf
    enemy_tower = units[1]
    tx, ty = enemy_tower[U["x"]], enemy_tower[U["y"]]
    turret_distance = math.hypot(tx-x, ty-y)
    if health < .34 and not home:
        if enemy_distance < 1000 or turret_distance < 900:
            return aim(Cmd.MOVE, x-950, 80)
        return (Cmd.RECALL, 0, 0, 0) if legal[Cmd.RECALL] else wait

    wave = units[(units[:, U["kind"]] >= Kind.MELEE) & (units[:, U["kind"]] <= Kind.CANNON)]
    allies = wave[wave[:, U["side"]] == 1]
    foes = wave[wave[:, U["side"]] == -1]
    escorts = np.hypot(allies[:, U["x"]]-tx, allies[:, U["y"]]-ty) < 750
    if turret_distance < 860 and not escorts.any():
        return aim(Cmd.MOVE, tx-1000, 50)
    if len(foes):
        ranges = np.hypot(foes[:, U["x"]]-x, foes[:, U["y"]]-y)
        reach = 265 + 50*(own[F["passive_cd"]] == 0)
        nearby = foes[ranges <= reach]
        if legal[Cmd.LAST_HIT] and len(nearby) and nearby[:, U["hp"]].min() <= own[F["ad"]]*1.12:
            return Cmd.LAST_HIT, 0, 0, 0
    if visible and turret_distance > 825:
        if legal[Cmd.R] and enemy_distance < 650:
            return Cmd.R, 0, 0, 0
        if legal[Cmd.Q] and enemy_distance < (690, 510, 490)[int(own[F["q_stage"]])]:
            return aim(Cmd.Q, ex, ey)
        if legal[Cmd.W] and enemy_distance < 800:
            return aim(Cmd.W, ex, ey)
        if legal[Cmd.ATTACK]:
            return Cmd.ATTACK, 0, 0, 0
    if legal[Cmd.SIEGE] and escorts.any():
        return Cmd.SIEGE, 0, 0, 0
    if len(foes):
        near = foes[ranges < 635]
        if len(near) and legal[Cmd.Q]:
            target = near[near[:, U["hp"]].argmin()]
            return aim(Cmd.Q, target[U["x"]], target[U["y"]])
        if legal[Cmd.LAST_HIT]:
            return Cmd.LAST_HIT, 0, 0, 0
        target = foes[ranges.argmin()]
        if ranges.min() > 225:
            return aim(Cmd.MOVE, target[U["x"]], target[U["y"]])
        return wait
    return aim(Cmd.MOVE, tx if escorts.any() else tx-930, 50)


def actions(obs):
    return np.asarray([_order(obs, r) for r in range(len(obs["global"]))], dtype=np.int32)
