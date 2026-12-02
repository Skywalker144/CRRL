#include "observation.hpp"

namespace lane {
void observe(const Game& w, int seat, bool truth, Row o) {
    double sign = facing(seat);
    auto left = [&](double end){ return std::max(0.,end-w.now); };
    const auto& memory = w.seen[seat];
    auto relative_id = [&](int id){ return id<0 ? -1 : (id^seat); };
    auto g = o.g;
    g[global::time] = w.now; g[global::limit] = w.rules.max_time;
    g[global::wave] = w.wave; g[global::next_wave] = 5+w.wave*30-w.now;
    g[global::shop_enabled] = w.rules.enable_shop; g[global::in_fountain] = w.champ[seat].home(seat);
    if (memory.time >= 0) {
        g[global::seen_before] = 1; g[global::last_seen_x] = sign*memory.pos.x;
        g[global::last_seen_y] = memory.pos.y; g[global::time_since_seen] = w.now-memory.time;
    }
    for (int j = 0; j < 2; ++j) {
        int i = seat^j;
        if (!truth && j && !w.visible_id(seat,i)) continue;
        o.fighters[j] = true;
        const auto& c = w.champ[i];
        auto f = o.f+j*fighter::count;
        using namespace fighter;
        f[x] = sign*c.pos.x; f[y] = c.pos.y; f[hp] = c.hp; f[max_hp] = c.max_hp;
        f[level] = c.level; f[cs] = c.cs; f[ad] = c.ad(w.now); f[armor] = c.base.armor;
        f[attack_speed] = c.base.as; f[move_speed] = c.base.speed; f[haste] = c.base.haste; f[mr] = c.base.mr; f[omnivamp] = c.base.vamp;
        f[recall] = left(c.recall); f[cast] = c.cast; f[cast_left] = left(c.cast_end);
        f[q_stage] = c.stage; f[airborne] = left(c.airborne); f[ult] = left(c.r_end); f[slow] = left(c.slow_end);
        if (c.cast != Wait) { f[aim_x] = sign*c.cast_dir.x; f[aim_y] = c.cast_dir.y; }
        for (int k = 0; k < 6; ++k) f[slot0+k] = c.inventory[k];
        if (truth || j==0) {
            f[gold] = c.gold; f[xp] = c.xp;
            for (int k = 0; k < 5; ++k) f[q_cd+k] = left(c.ready[k]);
            f[aa_cd] = left(c.aa_ready); f[passive_cd] = left(c.passive);
            f[potion_left] = left(c.potion_end); f[reveal] = left(c.reveal);
            if (c.dash_speed) { f[dash_x] = sign*c.dash_to.x; f[dash_y] = c.dash_to.y; }
            f[dash_speed] = c.dash_speed;
            f[goal_x] = sign*c.destination.x; f[goal_y] = c.destination.y;
            f[aa_windup] = left(c.aa_impact); f[q_window] = left(c.q_window);
            f[shield_regen] = left(c.shield_end);
            // Target selection is public for the acting seat, but object IDs are privileged.
            if (truth && c.aa_impact) f[aa_target] = relative_id(c.aa_target);
            f[empowered] = c.aa_impact && c.aa_empowered;
            f[potion_rate] = c.potion_end>w.now ? c.potion_rate : 0;
            for (int k = 0; k < 6; ++k) f[charge0+k] = c.charges[k];
        }
    }
    int count = 0;
    auto append = [&](int kind, int team, Vec pos) {
        auto e = o.e+count*entity::count;
        o.entities[count++] = true;
        e[entity::kind] = kind; e[entity::side] = team<0 ? 0 : team==seat ? 1 : -1;
        e[entity::x] = sign*pos.x; e[entity::y] = pos.y; e[entity::visible] = 1;
        return e;
    };
    for (int j = 0; j < 2; ++j) {
        int i = seat^j;
        const auto& t = w.towers[i];
        auto e = append(Turret,i,t.pos);
        e[entity::radius] = tower_range; e[entity::max_hp] = t.max_hp;
        bool seen = !j || w.visible(seat,t.pos);
        e[entity::visible] = seen;
        if (truth || seen) e[entity::hp] = std::max(0.,t.hp);
        if (truth) {
            e[entity::target] = relative_id(t.target); e[entity::id] = relative_id(i+2);
            e[entity::ready] = left(t.ready); e[entity::streak] = t.streak;
            e[entity::aggro] = left(t.aggro); e[entity::backdoor] = w.protected_tower(i);
        }
    }
    for (int b = -1; b <= 1; ++b) {
        auto e = append(Brush,-1,{sign*b*bush_spacing,bush_y});
        e[entity::radius] = bush_rx; e[entity::radius_y] = bush_ry;
    }
    for (int j = 0; j < 2; ++j) {
        int i = seat^j;
        for (const auto& m : w.minions) if (m.team==i && (truth || !j || w.visible(seat,m.pos))) {
            auto e = append(m.kind,i,m.pos);
            e[entity::hp] = m.hp; e[entity::max_hp] = m.max_hp;
            e[entity::radius] = minion_stats[m.kind-Melee].reach; e[entity::airborne] = left(m.airborne);
            if (truth) {
                e[entity::id] = relative_id(m.id); e[entity::target] = relative_id(m.target);
                e[entity::ready] = left(m.ready); e[entity::aggro] = left(m.aggro); e[entity::lane_y] = m.row;
            }
        }
        for (const auto& s : w.shots) if (s.team==i && (truth || w.visible(seat,s.pos))) {
            auto e = append(s.kind,i,s.pos);
            e[entity::dir_x] = sign*s.dir.x; e[entity::dir_y] = s.dir.y;
            if (truth) {
                e[entity::remaining] = s.remaining; e[entity::damage] = s.damage;
                e[entity::target] = relative_id(s.target); e[entity::id] = relative_id(s.source);
            }
        }
        const auto& c = w.champ[i];
        if (c.tether_end && (truth || ((!j || w.visible_id(seat,i)) && w.visible(seat,c.anchor)))) {
            auto e = append(Tether,1-i,c.anchor);
            e[entity::dir_x] = sign*c.tether_dir.x; e[entity::dir_y] = c.tether_dir.y;
            e[entity::remaining] = left(c.tether_end);
        }
    }
    if (o.cmd) {
        auto mask = w.legal(seat); std::copy(mask.begin(),mask.end(),o.cmd);
        auto shop = w.shop_mask(seat); std::copy(shop.begin(),shop.end(),o.shop);
    }
}
} // namespace lane
