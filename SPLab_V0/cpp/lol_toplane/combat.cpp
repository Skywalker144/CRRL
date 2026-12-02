#include "lane.hpp"

namespace lane {
static Vec bearing(int seat, int index) {
    constexpr double tau = 6.2831853071795864769;
    double a = index*tau/directions;
    return {facing(seat)*std::cos(a),std::sin(a)};
}
static int q_rank(int level) { return std::min(5,1+(level>=4)+(level>=5)+(level>=7)+(level>=9)); }
static int e_rank(int level) { return 1+(level>=8)+(level>=10); }

void Game::command(int i, Order o, int target) {
    auto& c = champ[i];
    Vec aim = bearing(i,o.dir);
    if (o.cmd == Wait) return;
    if (o.cmd == Buy) {
        buy(c,o.shop,quote(c,o.shop));
        return;
    }
    if (o.cmd == Potion) {
        for (int k = 0; k < 6; ++k) if (c.charges[k]) {
            bool single = c.inventory[k] == HealthPotion;
            c.potion_rate = single ? 10 : 100./12;
            c.potion_end = now+12;
            --c.charges[k];
            if (single) c.inventory[k] = -1;
            break;
        }
        return;
    }
    c.recall = 0;
    if (c.aa_impact && !c.aa_empowered) { c.aa_impact = 0; c.aa_ready = now; }
    if (o.cmd != R) c.destination = c.pos;
    switch (o.cmd) {
    case Move: c.destination = terrain(c.pos+aim*(120.+o.dist*220),35,i); break;
    case Recall: c.recall = now+8; break;
    case Attack: case LastHit: case Siege:
        c.aa_target = target;
        c.aa_empowered = c.passive <= now+eps && (target<2 || target>=4);
        c.aa_impact = now+.19737/c.base.as;
        c.aa_ready = now+1/c.base.as;
        c.reveal = now+1;
        break;
    case Q: case W: case R:
        c.cast = o.cmd; c.cast_dir = aim;
        c.cast_end = now+(o.cmd == Q ? .6 : .25);
        c.reveal = now+1;
        if (o.cmd == Q) { c.ready[0] = now+1; c.q_window = now+4; }
        if (o.cmd == W) c.ready[1] = now+c.cooldown(18);
        if (o.cmd == R) c.ready[3] = now+c.cooldown(c.level==11 ? 100 : 120);
        break;
    case E:
        c.dash_to = terrain(c.pos+aim*(75+o.dist*56.25),35,i);
        c.dash_speed = 800; c.aa_ready = now;
        c.ready[2] = now+c.cooldown(10-e_rank(c.level));
        c.reveal = now+.6;
        break;
    case Flash:
        c.pos = c.destination = terrain(c.pos+aim*(80+o.dist*80),35,i);
        c.dash_speed = 0; c.ready[4] = now+300;
        break;
    }
}
void Game::step(const Order* orders) {
    if (result) return;
    Order accepted[2] = {orders[0],orders[1]};
    int targets[2] = {-1,-1};
    // Both decisions read the same pre-order world (including visibility).
    for (int i = 0; i < 2; ++i) {
        auto& o = accepted[i];
        if (o.cmd == Wait) continue;
        if (!legal(i)[o.cmd] || (o.cmd == Buy && !shop_mask(i)[o.shop])) {
            o.cmd = Wait;
            continue;
        }
        if (o.cmd >= Attack && o.cmd <= Siege) targets[i] = aa_target(i,o.cmd);
    }
    for (int i = 0; i < 2; ++i) command(i,accepted[i],targets[i]);
    for (int k = 0; k < decision_ticks && !result; ++k) {
        double previous = now;
        now = std::min(++tick/hz,rules.max_time);
        advance(now-previous);
    }
}
void Game::move_champion(int i, double dt) {
    auto& c = champ[i];
    if (c.dash_speed > 0) {
        Vec next = terrain(toward(c.pos,c.dash_to,c.dash_speed*dt),35,i);
        if (close(c.pos,next,eps) || close(next,c.dash_to,eps)) c.dash_speed = 0;
        c.pos = c.destination = next;
    } else if (!c.recall && (c.cast == Wait || c.cast == R) && c.airborne <= now+eps) {
        double speed = c.base.speed;
        if (c.r_end > now) {
            int elapsed = int(std::max(0.,now-(c.r_end-10))*4);
            speed *= 1+(c.level==11 ? .8 : .6)*std::pow(.9,elapsed);
        }
        if (c.slow_end > now) speed *= .75;
        if (speed > 490) speed = 475+(speed-490)*.5;
        else if (speed > 415) speed = 415+(speed-415)*.8;
        else if (speed < 220) speed = 110+speed*.5;
        c.pos = terrain(toward(c.pos,c.destination,speed*dt),35,i);
    }
}
void Game::resolve_cast(int i) {
    auto& c = champ[i];
    auto& foe = champ[1-i];
    if (c.tether_end > 0) {
        Vec d = c.pos-c.anchor;
        double x = d.dot(c.tether_dir), y = std::abs(d.x*c.tether_dir.y-d.y*c.tether_dir.x);
        double half = 110+(260-110)*(x+115)/821.5;
        if (x < -115 || x > 706.5 || y > half) c.tether_end = 0;
        else if (now+eps >= c.tether_end) {
            c.tether_end = 0; c.dash_to = c.anchor;
            c.dash_speed = 1340;
            c.airborne = now+std::max(.1,d.length()/1340);
            hits.push_back({1-i,i,30+.4*foe.ad(now)});
        }
    }
    if (c.aa_impact && c.aa_impact <= now+eps) {
        c.aa_impact = 0;
        int id = c.aa_target;
        auto b = body(id);
        bool empowered = c.aa_empowered;
        double reach = 175+body_radius(i)+body_radius(id)+300+(empowered ? 50 : 0);
        if (b && visible_id(i,id) && close(c.pos,b->pos,reach)) {
            double magic = empowered ? b->max_hp*(.04+.06*(c.level-1)/17) : 0;
            hits.push_back({i,id,c.ad(now),magic,true,empowered});
            c.reveal = now+1;
            if (empowered) c.passive = now+22.-12.*(c.level-1)/17;
        } else c.aa_ready = now;
    }
    if (c.cast != Wait && c.cast_end <= now+eps) {
        if (c.cast == R) c.r_end = now+10;
        if (c.cast == W)
            shots.push_back({ChainShot,i,i,-1,c.pos,c.cast_dir,825,30+.4*c.ad(now)});
        if (c.cast == Q) {
            int rank = q_rank(c.level);
            double base = (10+15*(rank-1)+(.6+.075*(rank-1))*c.ad(now))*(1+.25*c.stage);
            auto strike = [&](int id, Vec p) {
                Vec d = p-c.pos;
                int hit = q_hit(c.stage,{d.dot(c.cast_dir),c.cast_dir.x*d.y-c.cast_dir.y*d.x},body_radius(id));
                if (!hit) return;
                hits.push_back({i,id,base*(hit==2 ? 1.75 : 1),0,false,false,hit==2});
                if (hit == 2) {
                    if (id < 2) foe.airborne = now+.25;
                    else static_cast<Minion*>(body(id))->airborne = now+.25;
                }
            };
            strike(1-i,foe.pos);
            for (const auto& m : minions) if (m.team != i) strike(m.id,m.pos);
            if (++c.stage == 3) {
                c.stage = 0; c.q_window = 0; c.ready[0] = now+c.cooldown(16-2*rank);
            }
        }
        c.cast = Wait;
    }
    if (c.stage && c.cast != Q && now+eps >= c.q_window) {
        c.ready[0] = c.q_window+c.cooldown(16-2*q_rank(c.level));
        c.stage = 0; c.q_window = 0;
    }
}
void Game::tower_ai(int side) {
    auto& t = towers[side];
    int enemy = 1-side, target = -1, best = 100;
    double nearest = 1e20;
    bool champion = close(t.pos,champ[enemy].pos,tower_range) && visible_id(side,enemy);
    if (champion && t.aggro > now) target = enemy;
    else {
        for (const auto& m : minions) if (m.team == enemy) {
            double d = (m.pos-t.pos).norm2();
            int rank = m.kind==Cannon ? 0 : m.kind==Melee ? 1 : 2;
            if (d <= tower_range*tower_range && (rank < best || (rank == best && d < nearest))
                && visible_id(side,m.id)) {
                best = rank; nearest = d; target = m.id;
            }
        }
        if (target < 0 && champion) target = enemy;
    }
    if (target != t.target) t.streak = 0;
    t.target = target;
    if (target < 0 || t.ready > now+eps) return;
    shots.push_back({TowerShot,side,2+side,target,t.pos,{},2400,150});
    t.ready = now+1.2;
}
void Game::minion_ai(double dt) {
    for (auto& m : minions) {
        int enemy = 1-m.team, target = -1;
        double closest = 640.*640;
        if (m.aggro > now && close(m.pos,champ[enemy].pos,650) && visible_id(m.team,enemy))
            target = enemy;
        if (target < 0) {
            for (const auto& other : minions) if (other.team == enemy) {
                double d = (other.pos-m.pos).norm2();
                if (d < closest && (bush(other.pos)<0 || visible(m.team,other.pos))) {
                    closest = d; target = other.id;
                }
            }
        }
        if (target < 0 && close(m.pos,towers[enemy].pos,700)) target = enemy+2;
        if (target < 0 && close(m.pos,champ[enemy].pos,550) && visible_id(m.team,enemy)) target = enemy;
        m.target = target;
        m.next = m.pos;
        if (m.airborne > now) continue;
        const auto& s = minion_stats[m.kind-Melee];
        if (target >= 0) {
            Vec p = body(target)->pos;
            if (close(m.pos,p,s.reach+body_radius(target))) {
                if (m.ready > now+eps) continue;
                m.ready = now+s.cadence;
                if (m.kind == Melee) hits.push_back({m.id,target,s.damage,0,true});
                else shots.push_back({m.kind==Cannon ? CannonShot : CasterShot,m.team,m.id,
                                      target,m.pos,{},1800,s.damage});
                continue;
            }
            m.next = toward(m.pos,p,325*dt);
        } else {
            Vec waypoint{tower_position(enemy).x,m.row};
            // Pass the friendly tower on its lane-facing (upper) side.
            if ((m.pos.x-towers[m.team].pos.x)*facing(m.team) < 200 && std::abs(m.pos.x-towers[m.team].pos.x)<500)
                waypoint = {towers[m.team].pos.x+240*facing(m.team),70};
            m.next = toward(m.pos,waypoint,325*dt);
        }
        m.next = terrain(m.next,25,m.team);
    }
    for (auto& m : minions) std::swap(m.pos,m.next);
}
void Game::projectiles(double dt, const std::array<Vec,2>& previous) {
    for (auto& s : shots) {
        if (s.kind == ChainShot) {
            double step = std::min(s.remaining,1800*dt), first = 2;
            int victim = -1;
            // Earliest time of impact in the relative sweep of two moving bodies.
            auto collide = [&](int id, Vec before, Vec after) {
                Vec delta = before-s.pos, motion = s.dir*step-(after-before);
                double radius = 80+body_radius(id), outside = delta.norm2()-radius*radius;
                double entry = 0;
                if (outside > 0) {
                    double speed2 = motion.norm2(), projection = delta.dot(motion);
                    double disc = projection*projection-speed2*outside;
                    if (speed2 < eps || projection <= 0 || disc < 0) return;
                    entry = (projection-std::sqrt(disc))/speed2;
                }
                if (entry <= 1 && entry < first) { first = entry; victim = id; }
            };
            collide(1-s.team,previous[1-s.team],champ[1-s.team].pos);
            for (const auto& m : minions) if (m.team != s.team) collide(m.id,m.next,m.pos);
            if (victim >= 0) {
                hits.push_back({s.source,victim,s.damage});
                if (victim < 2) {
                    auto& c = champ[victim];
                    c.anchor = c.pos; c.tether_dir = s.dir; c.tether_end = c.slow_end = now+1.5;
                }
                s.remaining = 0;
            } else { s.pos = s.pos+s.dir*step; s.remaining -= step; }
        } else {
            auto b = body(s.target);
            if (!b) { s.remaining = 0; continue; }
            double step = (s.kind==TowerShot ? 1200 : 900)*dt;
            if (close(s.pos,b->pos,step)) {
                double damage = s.damage;
                if (s.kind==TowerShot && s.target<2) {
                    auto& t = towers[s.team];
                    damage *= 1+.4*t.streak;
                    if (t.target == s.target) t.streak = std::min(3,t.streak+1);
                }
                hits.push_back({s.source,s.target,damage,0,true});
                s.remaining = 0;
            } else {
                s.dir = (b->pos-s.pos)*(1/(b->pos-s.pos).length());
                s.pos = s.pos+s.dir*step; s.remaining -= step;
            }
        }
    }
    shots.erase(std::remove_if(shots.begin(),shots.end(),[](const Shot& s){return s.remaining<=eps;}),shots.end());
}
void Game::damage() {
    if (hits.empty()) return;
    std::array<double,2> heals{};
    // Every attack in this tick sees the same minion cover.
    const bool backdoor[] = {protected_tower(0),protected_tower(1)};
    for (const auto& h : hits) {
        Body* b = body(h.target);
        if (!b) continue;
        bool alive = b->hp > 0;
        double armor = 0, mr = 0, physical = h.physical;
        if (h.target < 2) {
            auto& victim = champ[h.target];
            armor = victim.base.armor; mr = victim.base.mr;
            if (victim.base.steel && h.attack && (h.source<2 || h.source>=4)) physical *= .9;
            if (h.source < 4) victim.recall = 0;
            if (victim.base.shield) victim.shield_end = now+8;
            if (h.source < 2) {
                auto& t = towers[h.target];
                if (close(t.pos,victim.pos,tower_range)) t.aggro = now+2.5;
                for (auto& m : minions)
                    if (m.team == h.target && close(m.pos,champ[h.source].pos,650)) m.aggro = now+2.5;
            }
        } else if (h.target < 4) {
            armor = 40;
            if (backdoor[h.target-2]) physical *= .2;
        }
        double magic = h.magic*100/(100+mr);
        double amount = physical*100/(100+armor)+magic;
        b->hp -= amount;
        if (h.source < 2) {
            auto& c = champ[h.source];
            if (h.target<2 || h.target>=4) {
                double vamp = c.base.vamp+(h.target<2 && c.level>=2 ? .16 : 0);
                heals[h.source] += amount*vamp+(h.empowered ? magic*(h.target<2 ? 1 : .25) : 0);
            }
            if (h.target<2) c.passive = std::max(now,c.passive-(h.sweet ? 4 : 2));
            if (h.target>=4 && alive && b->hp<=0) {
                const auto& m = *static_cast<Minion*>(b);
                ++c.cs; c.gold += minion_stats[m.kind-Melee].gold;
            }
        }
    }
    hits.clear();
    for (const auto& m : minions) if (m.hp<=0) {
        auto& c = champ[1-m.team];
        if (close(c.pos,m.pos,1400)) c.xp += minion_stats[m.kind-Melee].xp;
    }
    minions.erase(std::remove_if(minions.begin(),minions.end(),[](const Minion& m){return m.hp<=0;}),minions.end());
    for (int i = 0; i < 2; ++i) {
        auto& c = champ[i];
        if (c.hp<=0) { c.hp = 0; continue; }
        c.hp = std::min(c.max_hp,c.hp+heals[i]*(c.r_end>now ? (c.level==11 ? 1.75 : 1.5) : 1));
        while (c.level<11 && c.xp >= xp_floor[c.level]) { ++c.level; c.refresh(); }
    }
}
void Game::finish_tick() {
    bool win[2]{};
    for (int i = 0; i < 2; ++i)
        win[i] = champ[1-i].hp<=0 || towers[1-i].hp<=0 || champ[i].cs>=100;
    if (win[0] || win[1]) {
        score = win[0]==win[1] ? .5 : win[0] ? 1 : 0;
        result = champ[0].hp<=0 || champ[1].hp<=0 ? FirstBlood :
                 towers[0].hp<=0 || towers[1].hp<=0 ? FirstTower : HundredCS;
    } else if (now+eps >= rules.max_time) result = Timeout;
}
void Game::advance(double dt) {
    if (now+eps >= 5+wave*30) spawn_wave();
    const std::array<Vec,2> previous{champ[0].pos,champ[1].pos};
    for (int i = 0; i < 2; ++i) move_champion(i,dt);
    // Separate overlapping champions symmetrically, including at exact coincidence.
    Vec d = champ[1].pos-champ[0].pos;
    double n = d.length();
    if (n < 70 && champ[0].r_end<=now && champ[1].r_end<=now) {
        Vec shift = (n > eps ? d*(1/n) : Vec{1,0})*((70-n)*.5);
        champ[0].pos = terrain(champ[0].pos-shift,35,0);
        champ[1].pos = terrain(champ[1].pos+shift,35,1);
    }
    minion_ai(dt);
    for (int i = 0; i < 2; ++i) tower_ai(i);
    projectiles(dt,previous);
    for (int i = 0; i < 2; ++i) resolve_cast(i);
    damage();
    finish_tick();
    for (int i = 0; i < 2; ++i) {
        auto& c = champ[i];
        c.gold += 2*dt;
        if (c.hp <= 0) continue;
        if (c.recall && c.recall <= now+eps) {
            c.recall = 0; c.pos = c.destination = fountain(i);
        }
        double regen = c.base.regen;
        if (c.potion_end >= now-eps) regen += c.potion_rate;
        if (c.base.shield && c.shield_end > now) regen += 5*(1-c.hp/c.max_hp);
        if (c.home(i)) {
            regen += .10*c.max_hp;
            for (int k = 0; k < 6; ++k) if (c.inventory[k]==Refillable) c.charges[k] = 2;
        }
        c.hp = std::min(c.max_hp,c.hp+dt*regen);
    }
    remember();
}
} // namespace lane
