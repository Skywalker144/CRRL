// This implementation fragment is included after Game::Combat in arena.cpp.

namespace {
void assassin_speed(Fighter& p, double t, double bonus, double duration, bool decay = false) {
    p.speed_start = t;
    p.speed_end = t+duration;
    p.speed_bonus = bonus;
    p.speed_decay = decay;
}
int wall_sector(Vec position) {
    return (int(std::floor((std::atan2(position.y,position.x)+tau)*8/tau))%8);
}
bool in_circle(Vec a, Vec b, double radius) { return (a-b).norm2() <= radius*radius+eps; }
bool zed_shadow_ready(const WorldObject& shadow,double t) {
    return (shadow.kind == ObjectKind::ZedShadowW || shadow.kind == ObjectKind::ZedShadowR)
        && shadow.end > t && ready(shadow.at,t);
}
}

bool Game::assassin_legal(int i, int command, const Fighter& enemy, double t, double enemy_time) const {
    const auto& p = current.p[i];
    const auto& kit = config(i);
    const auto& spell = kit.abilities[command-Q];
    std::array<double,4> cooldown{p.q_ready,p.w_ready,p.e_ready,p.r_ready};
    bool ready_to_cast = ready(cooldown[command-Q],t) && p.resource+eps >= spell.cost;
    const auto& live_enemy = current.p[1-i];
    bool can_target = visible(1-i,enemy,enemy_time) && visible(1-i,live_enemy,t)
        && ready(enemy.untargetable,enemy_time) && ready(live_enemy.untargetable,t);
    bool rooted = p.root > t;
    auto lock = [&](double range) { return can_target && in_circle(p.pos,enemy.pos,range); };
    switch (kit.champion) {
    case ChampionId::Akali:
        if (command == E) {
            if (p.mark_kind == MarkKind::AkaliE && p.mark_end > t) return !rooted && !p.dash && can_target;
            return ready_to_cast && !rooted && !p.dash;
        }
        if (command == R) {
            if (p.recast_r > t) return !rooted && !p.dash && ready(p.r_next,t);
            return ready_to_cast && !rooted && !p.dash && lock(spell.range);
        }
        break;
    case ChampionId::Irelia:
        if (command == Q) return ready_to_cast && !rooted && !p.dash && lock(spell.range);
        if (command == E) {
            auto* blade = find_object(i,ObjectKind::IreliaBlade,t);
            if (blade && blade->stage == 1) return ready(blade->at,t);
        }
        break;
    case ChampionId::Talon:
        if (command == Q) return ready_to_cast && !p.dash && lock(rooted ? spell.inner+body(i,p,t)+body(1-i,live_enemy,t) : spell.range);
        if (command == E) return !rooted && !p.dash && ready_to_cast
            && c.radius-kit.body-p.pos.norm() <= 260 && ready(p.wall_ready[wall_sector(p.pos)],t);
        if (command == R && p.recast_r > t) return ready(p.r_next,t);
        break;
    case ChampionId::Zed:
        if (command == W) {
            auto* shadow = find_object(i,ObjectKind::ZedShadowW,t);
            if (shadow && !shadow->used) return !rooted && zed_shadow_ready(*shadow,t);
        }
        if (command == R) {
            auto* shadow = find_object(i,ObjectKind::ZedShadowR,t);
            if (shadow && !shadow->used) return !rooted && ready(p.r_next,t);
            return ready_to_cast && !rooted && lock(spell.range);
        }
        break;
    default: break;
    }
    return ready_to_cast;
}

void Game::cast_assassin(int i, const Action& a, double t) {
    auto& p = current.p[i];
    auto& enemy = current.p[1-i];
    const auto& kit = config(i);
    const auto& spell = kit.abilities[a.cmd-Q];
    auto start = [&](double cast, int variant = 1) {
        if (a.dir_index >= 0 && (a.cmd != W || kit.champion != ChampionId::Talon)) p.face = a.dir;
        p.motion = NOOP;
        p.cast = a.cmd;
        p.cast_start = t;
        p.cast_end = t+cast;
        p.cast_dir = a.dir;
        p.cast_target = p.pos+a.dir*std::min(a.distance,spell.range);
        p.cast_variant = variant;
    };
    auto spend = [&] {
        std::array<double*,4> cooldown{&p.q_ready,&p.w_ready,&p.e_ready,&p.r_ready};
        *cooldown[a.cmd-Q] = t+spell.cooldown;
        p.resource = std::max(0.,p.resource-spell.cost);
        if (a.cmd == Q) count_combat(i,Q1_CAST,SEAT_Q_CAST);
        if (a.cmd == W) count_combat(i,W_CAST,SEAT_W_CAST);
        if (a.cmd == R) { count_combat(i,R_CAST,SEAT_R_CAST); stats[R_TIME] += t; stats[R_HP] += p.hp/kit.hp; }
    };
    auto dash_to_enemy = [&](int variant, bool tracking) {
        Vec direction = (enemy.pos-p.pos).unit();
        double separation = kit.champion == ChampionId::Irelia ? -100.
            : tracking ? kit.pathing+config(1-i).pathing
            : (body(i,p,t)+body(1-i,enemy,t))*.7;
        double dash_speed = kit.champion == ChampionId::Irelia ? 1400.+ms(i,p,t)
            : spell.move_speed > 0 && tracking ? spell.move_speed : spell.speed;
        Vec goal = enemy.pos-direction*separation;
        start(tracking ? 0. : (goal-p.pos).norm()/dash_speed,variant);
        p.face = p.cast_dir = direction;
        apply_dash(i,goal,dash_speed,tracking ? TargetedDash : OrdinaryDash,t);
    };
    switch (kit.champion) {
    case ChampionId::Akali:
        if (a.cmd != W) p.reveal_end = t+1.;
        if (a.cmd == W) {
            spend();
            p.resource = std::min(kit.resource_max,p.resource+spell.damage);
            double distance = a.point ? std::min(a.distance,spell.range) : a.distance;
            Vec center = clamp(i,p.pos+a.dir*distance);
            // Use a filled circle for the spreading smoke in the arena.
            place(i,{ObjectKind::AkaliSmoke,center,a.dir,{},spell.radius,0,t+spell.duration});
            assassin_speed(p,t,spell.fraction,2,true);
            conceal(i,t);
        } else if (a.cmd == E && p.mark_kind == MarkKind::AkaliE && p.mark_end > t) {
            p.mark_kind = MarkKind::None;
            p.mark_end = p.e_window = 0;
            start(.1,4);
        } else if (a.cmd == E) {
            spend();
            start(spell.cast);
        } else if (a.cmd == R && p.recast_r > t) {
            p.recast_r = p.r_end = 0;
            p.r_charges = 0;
            start(0,2);
            apply_dash(i,p.pos+p.cast_dir*800.,spell.return_speed > 0 ? spell.return_speed : 3000.,AkaliUltimateDash,t);
        } else {
            spend();
            start(spell.cast);
            if (a.cmd == R) p.face = p.cast_dir = (enemy.pos-p.pos).unit();
        }
        return;
    case ChampionId::Irelia:
        if (a.cmd == W && p.channel > t) {
            p.cast_dir = a.dir;
            p.extra_damage = t-p.cast_start;
            p.channel = 0;
            p.cast_end = t+.25;
            return;
        }
        if (a.cmd == E) {
            Vec point = clamp(i,p.pos+a.dir*std::min(a.distance,spell.range));
            if (auto* blade = find_object(i,ObjectKind::IreliaBlade,t); blade && blade->stage == 1) {
                blade->to = point;
                blade->stage = 2;
                blade->at = t+spell.delay;
                blade->end = std::max(blade->end,blade->at+.24);
            } else {
                spend();
                p.e_window = t+spell.duration;
                place(i,{ObjectKind::IreliaBlade,point,a.dir,point,spell.radius,0,p.e_window,t+.15,0,0,0,1});
            }
            return;
        }
        spend();
        if (a.cmd == W) {
            start(spell.duration);
            p.extra_damage = 0;
            p.channel = p.cast_end;
            p.dash = false;
        } else if (a.cmd == Q) dash_to_enemy(1,true);
        else start(spell.cast);
        return;
    case ChampionId::Talon: {
        auto* blades = find_object(i,ObjectKind::TalonBlades,t);
        if (a.cmd == R && p.recast_r > t && blades) {
            blades->stage = 2;
            return;
        }
        spend();
        if (a.cmd == E) {
            int sector = wall_sector(p.pos);
            Vec radial = p.pos.unit();
            Vec direction = a.dir-radial*std::max(0.,a.dir.dot(radial));
            if (direction.norm2() <= eps) direction = radial.left();
            p.wall_ready[sector] = t+spell.duration;
            apply_dash(i,p.pos+direction.unit()*spell.range,ms(i,p,t),OrdinaryDash,t);
        } else if (a.cmd == Q) {
            if (blades && p.recast_r > t) blades->stage = 3;
            if (in_circle(p.pos,enemy.pos,spell.inner+body(i,p,t)+body(1-i,enemy,t)))
                start(kit.windup/attack_speed(i,p,t),2);
            else dash_to_enemy(1,true);
        } else start(spell.cast);
        return;
    }
    case ChampionId::Zed: {
        if (a.cmd == W || a.cmd == R) {
            auto kind = a.cmd == W ? ObjectKind::ZedShadowW : ObjectKind::ZedShadowR;
            if (auto* shadow = find_object(i,kind,t); shadow && !shadow->used) {
                Vec former = p.pos;
                p.pos = clamp(i,shadow->pos);
                p.dash = false;
                shadow->pos = former;
                shadow->used = true;
                shadow->stage = 2;
                if (a.cmd == W) p.e_window = 0;
                else { p.recast_r = 0; p.r_charges = 0; }
                emit({Effect::SkillImpact,i,p.pos,former,0,0,0,2,true,false,0,"zed_swap"});
                return;
            }
        }
        spend();
        if (a.cmd == W) {
            Vec target = clamp(i,p.pos+a.dir*std::clamp(a.distance,325.,spell.range));
            p.e_window = t+spell.duration;
            Vec delta = target-p.pos;
            double flight = spell.speed > 0 ? delta.norm()/spell.speed : 0;
            place(i,{ObjectKind::ZedShadowW,flight > 0 ? p.pos : target,delta.unit(),target,0,0,p.e_window,
                t+flight,0,0,spell.speed});
        } else {
            start(spell.cast);
            if (a.cmd == Q && !a.point) {
                Vec known = known_position(1-i,delayed().p[1-i],history_now());
                p.cast_target = p.pos+a.dir*std::min((known-p.pos).norm(),spell.range);
            }
            if (a.cmd == R) {
                p.untargetable = p.cast_end;
                p.dash = false;
                p.r_end = p.recast_r = t+spell.duration;
                p.r_charges = 1;
                place(i,{ObjectKind::ZedShadowR,p.pos,a.dir,{},0,0,t+9.,t});
            }
        }
        return;
    }
    default: return;
    }
}

void Game::assassin_mark(int i, double t) {
    auto& p = current.p[i];
    const auto& b = current.p[1-i];
    switch (config(i).champion) {
    case ChampionId::Akali:
        if (p.aa_boost_end <= t) {
            const auto& kit = config(i);
            Vec center = clamp(i,b.pos+(p.pos-b.pos).unit()*120.);
            if (auto* ring = find_object(i,ObjectKind::AkaliRing,t)) {
                ring->pos = ring->to = center;
                ring->end = t+4;
            } else {
                place(i,{ObjectKind::AkaliRing,center,{},center,kit.p_range,0,t+4});
            }
            assassin_speed(p,t,kit.p_speed,2,true);
        }
        break;
    case ChampionId::Irelia:
        p.stacks = p.stacks_end > t ? std::min(4,p.stacks+1) : 1;
        p.stacks_end = t+6;
        break;
    case ChampionId::Talon:
        if (p.extra_end <= t) {
            p.stacks = p.stacks_end > t ? std::min(3,p.stacks+1) : 1;
            p.stacks_end = t+6;
        }
        break;
    default: break;
    }
}

void Game::assassin_basic(int i, Combat& combat, int boost, double& magic) {
    auto& p = current.p[i];
    const auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t;
    switch (kit.champion) {
    case ChampionId::Akali:
        if (boost == AkaliStrike) {
            magic += kit.p_damage+kit.p_ad*bonus_ad(i,p,t);
            count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
        }
        break;
    case ChampionId::Irelia:
        if (p.stacks_end > t) {
            p.stacks_end = t+6;
            if (p.stacks == 4) {
                magic += kit.p_damage+kit.p_ad*bonus_ad(i,p,t);
                count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
            }
        }
        break;
    case ChampionId::Talon:
        if (auto* blades = find_object(i,ObjectKind::TalonBlades,t); blades && p.recast_r > t) blades->stage = 3;
        if (p.stacks_end > t && p.stacks) {
            p.stacks_end = t+6;
            if (p.stacks == 3) {
                p.stacks = 0;
                p.extra_damage = kit.p_damage+kit.p_ad*bonus_ad(i,p,t);
                p.extra_tick = t+.5;
                p.extra_end = t+2;
                count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
            }
        }
        break;
    case ChampionId::Zed:
        if (ready(p.p_ready,t) && b.hp < .5*hp_max(1-i,b,t)) {
            magic += kit.p_damage*hp_max(1-i,b,t);
            p.p_ready = t+kit.p_cd;
            count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
        }
        break;
    default: break;
    }
}

void Game::resolve_assassin(int i, Combat& combat) {
    auto& p = current.p[i];
    auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t;
    bool targetable = combat.targetable(1-i);
    double target_body = body(1-i,b,t);
    if (p.stacks && p.stacks_end <= t) p.stacks = 0;
    if (p.mark_kind == MarkKind::ZedR && ready(p.mark_end,t)) {
        double raw = ad(i,p,t)+kit.abilities[3].fraction*p.mark_damage;
        p.mark_kind = MarkKind::None;
        p.mark_end = p.mark_damage = 0;
        combat.hit(i,raw,0);
        emit({Effect::SkillImpact,i,b.pos,p.pos,0,0,0,2,targetable,false,raw,"zed_r_burst"});
    } else if (ready(p.mark_end,t)) {
        p.mark_kind = MarkKind::None;
        p.mark_end = p.mark_damage = 0;
    }
    if (kit.champion == ChampionId::Akali) {
        if (find_object(i,ObjectKind::AkaliSmoke,t))
            p.w_ready = std::max(p.w_ready,t+kit.abilities[1].cooldown);
        if (auto* ring = find_object(i,ObjectKind::AkaliRing,t); ring && !in_circle(p.pos,ring->pos,ring->radius)) {
            ring->end = t;
            p.aa_boost = AkaliStrike;
            p.aa_boost_end = t+4;
            assassin_speed(p,t,kit.p_speed,2,true);
        }
    }
    if (kit.champion == ChampionId::Irelia) {
        for (auto& blade : current.objects[i]) {
            if (blade.kind == ObjectKind::IreliaBlade && blade.stage == 1 && ready(blade.end,t+c.dt())) {
                const auto& e = kit.abilities[2];
                blade.to = p.pos;
                blade.stage = 2;
                blade.at = t+e.delay;
                blade.end = blade.at+.24;
            }
        }
        if (auto* blade = find_object(i,ObjectKind::IreliaBlade,t);
            blade && blade->stage == 2 && !blade->used && ready(blade->at,t)) {
            const auto& e = kit.abilities[2];
            double radius = e.radius+target_body;
            bool hit = targetable && segment_dist2(b.pos,blade->pos,blade->to) <= radius*radius;
            blade->end = t+.24;
            blade->used = true;
            p.e_window = 0;
            if (hit) {
                combat.hit(i,0,e.damage);
                combat.control(i,Effect::Stun,.75);
                p.mark_kind = MarkKind::Irelia;
                p.mark_end = t+5;
                assassin_mark(i,t);
            }
            emit({Effect::SkillImpact,i,hit ? b.pos : blade->to,blade->pos,0,0,0,2,hit,false,0,"irelia_e"});
        }
        if (auto* wall = find_object(i,ObjectKind::IreliaWall,t); wall && !wall->used && targetable && t > wall->at) {
            // The published radius and the frontend's circular boundary use the same center test.
            bool before = in_circle(combat.old[1-i],wall->pos,wall->radius);
            if (before != in_circle(b.pos,wall->pos,wall->radius)) {
                combat.hit(i,0,wall->damage);
                combat.slow(1-i,.90,1.5);
                wall->used = true;
            }
        }
    }
    if (kit.champion == ChampionId::Zed) {
        if (auto* shadow = find_object(i,ObjectKind::ZedShadowW,t); shadow && shadow->stage == 0 && shadow->speed > 0) {
            if (ready(shadow->at,t)) {
                shadow->pos = shadow->to;
                shadow->stage = 1;
            } else shadow->pos = shadow->pos+shadow->dir*(shadow->speed*c.dt());
        }
    }
    if (kit.champion == ChampionId::Talon) {
        if (p.extra_end > 0 && t <= p.extra_end+eps && ready(p.extra_tick,t)) {
            combat.hit(i,p.extra_damage/4,0);
            p.extra_tick += .5;
        }
        const auto& r = kit.abilities[3];
        for (auto& blades : current.objects[i]) {
            if (blades.kind != ObjectKind::TalonBlades || t > blades.end+c.dt()+eps) continue;
            if (!blades.speed) {
                p.r_ready = std::max(p.r_ready,t+r.cooldown);
                if (blades.used || (t < blades.end && blades.stage < 2 && p.aa_windup == 0)) continue;
                blades.stage = blades.stage == 3 || p.aa_windup > 0 ? 3 : 2;
                blades.to = blades.stage == 3 ? b.pos : p.pos;
                blades.at = t;
                blades.speed = r.return_speed > 0 ? r.return_speed : 4000;
                blades.end = t+(blades.radius+(blades.to-blades.pos).norm())/blades.speed;
                p.recast_r = p.r_end = p.stealth = p.speed_end = 0;
                p.r_charges = 0;
                continue;
            }

            Vec destination = blades.stage == 3 ? b.pos : p.pos;
            double elapsed = (t-blades.at)*blades.speed;
            double previous = std::max(0.,elapsed-c.dt()*blades.speed);
            double radius = r.line_width+target_body;
            bool hit = false;
            bool converged = true;
            auto travel = [](Vec from,Vec to,double distance) {
                Vec delta = to-from;
                return from+delta.unit()*std::min(distance,delta.norm());
            };
            for (int blade = 0; blade < 12; ++blade) {
                Vec angle = bearing(tau*blade/12);
                Vec start = blades.pos+(blades.dir*angle.x+blades.dir.left()*angle.y)*blades.radius;
                Vec former = travel(start,blades.to,previous);
                Vec next = travel(start,destination,elapsed);
                converged &= (next-destination).norm2() <= eps;
                hit |= !blades.used && targetable
                    && segment_dist2({},former-combat.old[1-i],next-b.pos) <= radius*radius;
            }
            blades.to = destination;
            if (hit) {
                combat.hit(i,blades.damage,0);
                assassin_mark(i,t);
                blades.used = true;
            }
            if (hit || (converged && !blades.used))
                emit({Effect::SkillImpact,i,hit ? b.pos : destination,blades.pos,0,0,0,2,hit,false,
                    blades.radius,"talon_r_return"});
            if (converged) blades = {};
            else blades.end = t+2*c.dt();
        }
    }
    if (p.cast == NOOP || !ready(p.cast_end,t)) return;
    if (p.dash && p.dash_skill == TargetedDash) return;
    int cmd = p.cast;
    const auto& spell = kit.abilities[cmd-Q];
    double total_ad = ad(i,p,t);
    double raw = spell.damage+spell.ad*total_ad+spell.bonus_ad*bonus_ad(i,p,t);
    Vec delta = b.pos-p.pos;
    auto strike = [&](const char* kind, bool hit, int stage = 1) {
        if (hit) assassin_mark(i,t);
        if (hit && cmd == Q) ++stats[Q1_HIT];
        VisualEvent event{Effect::SkillImpact,i,hit ? b.pos : p.pos,p.pos,0,0,0,stage,hit,false,0,kind};
        if (kit.champion == ChampionId::Akali && cmd == Q)
            event.cast_zone = {ZoneKind::AkaliQ,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*spell.range,
                spell.range,0,spell.inner,spell.angle};
        if (kit.champion == ChampionId::Irelia && cmd == W)
            event.cast_zone = {ZoneKind::IreliaW,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*spell.range,spell.radius};
        emit(event);
    };
    auto projectile = [&](MissileKind kind,Vec origin,Vec heading,double damage) {
        return launch(i,{kind,origin,heading,origin,origin+heading*spell.range,spell.range,spell.speed,spell.radius,damage});
    };
    if (kit.champion == ChampionId::Akali && cmd == E && p.cast_variant == 4) {
        if (p.root > t) { p.cast = NOOP; return; }
        p.cast_variant = 2;
        Vec direction = delta.unit();
        Vec goal = b.pos-direction*(kit.pathing+config(1-i).pathing);
        double dash_speed = spell.move_speed > 0 ? spell.move_speed : 1500.;
        apply_dash(i,goal,dash_speed,TargetedDash,t);
        return;
    }
    if (kit.champion == ChampionId::Akali && cmd == R) {
        if (p.cast_variant == 1) {
            if (locked(p,t) || p.root > t) { p.cast = NOOP; return; }
            Vec direction = visible(1-i,b,t) ? delta.unit() : p.cast_dir;
            p.cast_variant = 3;
            p.r_next = t+spell.delay;
            p.recast_r = p.r_end = p.cast_start+spell.duration;
            p.r_charges = 1;
            double dash_dist = visible(1-i,b,t) && delta.dot(direction) > 0
                ? std::clamp(delta.norm()+150.,750.,900.) : 750.;
            apply_dash(i,p.pos+direction*dash_dist,spell.speed,AkaliUltimateDash,t);
            return;
        }
        if (p.dash_skill != AkaliUltimateDash) { p.cast = NOOP; return; }
        int stage = p.cast_variant == 2 ? 2 : 1;
        double radius = spell.radius+target_body;
        bool hit = !p.dash_hit && targetable
            && segment_dist2({},combat.old[i]-combat.old[1-i],p.pos-b.pos) <= radius*radius;
        if (hit) {
            double missing = 1-b.hp/hp_max(1-i,b,t);
            double multiplier = 1+2*std::clamp(missing/(1-spell.fraction),0.,1.);
            combat.hit(i,0,stage == 2 ? spell.empowered_damage*multiplier : raw);
            p.dash_hit = true;
            strike("akali_r",true,stage);
        }
        if (!p.dash) {
            if (!p.dash_hit) strike("akali_r",false,stage);
            p.cast = NOOP;
            p.dash_skill = OrdinaryDash;
        }
        return;
    }
    if (kit.champion == ChampionId::Irelia && cmd == W && p.channel > t) {
        p.extra_damage = spell.duration;
        p.channel = 0;
        p.cast_end = t+.25;
        return;
    }
    p.cast = NOOP;
    bool arrived = p.dash_skill == TargetedDash && p.dash_hit;
    if (p.dash_skill == TargetedDash) p.dash_skill = OrdinaryDash;
    switch (kit.champion) {
    case ChampionId::Akali:
        if (cmd == Q) {
            bool hit = targetable && in_cone(delta,p.cast_dir,spell,target_body);
            if (hit) {
                combat.hit(i,0,raw);
                if (delta.norm()+target_body >= spell.inner) combat.slow(1-i,.50,.5);
            }
            strike("akali_q",hit);
        } else if (cmd == E && p.cast_variant == 1) {
            projectile(MissileKind::AkaliE,p.pos,p.cast_dir,raw*spell.fraction);
            apply_dash(i,p.pos-p.cast_dir*spell.inner,spell.move_speed > 0 ? spell.move_speed : 1500.,OrdinaryDash,t);
        } else if (cmd == E) {
            bool hit = targetable && arrived;
            if (hit) combat.hit(i,0,raw*(1-spell.fraction));
            strike("akali_e",hit,2);
        }
        break;
    case ChampionId::Irelia:
        if (cmd == Q) {
            bool hit = targetable && arrived;
            if (hit) {
                double onhit = p.stacks_end > t && p.stacks == 4 ? kit.p_damage+kit.p_ad*bonus_ad(i,p,t) : 0.;
                if (onhit > 0) count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
                combat.hit(i,raw,onhit,0,total_ad*spell.fraction);
                if (p.mark_kind == MarkKind::Irelia && p.mark_end > t) {
                    p.mark_kind = MarkKind::None;
                    p.mark_end = 0;
                    p.q_ready = std::min(p.q_ready,t+.2);
                }
            }
            strike("irelia_q",hit);
        } else if (cmd == W) {
            double held = p.extra_damage > 0 ? p.extra_damage : p.cast_end-p.cast_start;
            double charge = std::clamp(held/spell.charge_time,0.,1.);
            double charged_damage = spell.empowered_damage+spell.empowered_ad*total_ad;
            p.channel = p.extra_damage = 0;
            double radius = spell.radius+target_body;
            bool hit = targetable && segment_dist2(b.pos,p.pos,p.pos+p.cast_dir*spell.range)
                <= radius*radius;
            if (hit) combat.hit(i,raw+(charged_damage-raw)*charge,0);
            strike("irelia_w",hit);
        } else if (cmd == R) projectile(MissileKind::IreliaR,p.pos,p.cast_dir,raw);
        break;
    case ChampionId::Talon:
        if (cmd == Q) {
            bool melee = p.cast_variant == 2;
            bool hit = targetable && (melee
                ? visible(1-i,b,t) && in_circle(p.pos,b.pos,spell.inner+body(i,p,t)+target_body)
                : arrived);
            if (hit) combat.hit(i,raw*(melee ? 1.5 : 1.),0);
            p.aa_ready = t;
            strike("talon_q",hit,p.cast_variant);
        } else if (cmd == W) {
            p.q_hits = 0;
            for (int blade = -1; blade <= 1; ++blade) {
                Vec rotation = bearing(spell.angle*.5*blade);
                Vec heading = p.cast_dir*rotation.x+p.cast_dir.left()*rotation.y;
                double dist = blade == 0 ? spell.range : spell.range-50.;
                double speed = blade == 0 ? spell.speed : 2429.;
                launch(i,{MissileKind::TalonW,p.pos,heading,p.pos,p.pos+heading*dist,dist,speed,spell.radius,raw});
            }
        } else if (cmd == R) {
            bool hit = targetable && in_circle(p.pos,b.pos,spell.range+target_body);
            if (hit) combat.hit(i,raw,0);
            p.stealth = p.r_end = p.recast_r = t+spell.duration;
            p.r_next = t+1.;
            p.r_charges = 1;
            assassin_speed(p,t,spell.fraction,spell.duration);
            place(i,{ObjectKind::TalonBlades,p.pos,p.face,p.pos,spell.range,0,p.recast_r,t,0,raw,0,1});
            strike("talon_r",hit);
        }
        break;
    case ChampionId::Zed:
        if (cmd == Q) {
            p.q_hits = 0;
            projectile(MissileKind::ZedQ,p.pos,p.cast_dir,raw);
            for (const auto& shadow : current.objects[i]) {
                if (zed_shadow_ready(shadow,t))
                    projectile(MissileKind::ZedQ,shadow.pos,(p.cast_target-shadow.pos).unit(),raw);
            }
        } else if (cmd == E) {
            bool self = in_circle(p.pos,b.pos,spell.radius+target_body);
            int copies = 0;
            for (const auto& shadow : current.objects[i]) {
                if (zed_shadow_ready(shadow,t))
                    copies += in_circle(shadow.pos,b.pos,spell.inner+target_body);
            }
            if (targetable && (self || copies)) {
                bool doubled = int(self)+copies >= 2;
                combat.hit(i,raw,0);
                if (self) p.w_ready = std::max(t,p.w_ready-3);
                if (copies) combat.slow(1-i,spell.fraction*(doubled ? 1.5 : 1),spell.duration);
                if (doubled) p.resource = std::min(kit.resource_max,p.resource+30);
            }
            strike("zed_e",targetable && (self || copies));
        } else if (cmd == R) {
            p.r_next = t+spell.delay;
            if (targetable && visible(1-i,b,t)) {
                Vec from = p.pos;
                p.pos = clamp(i,b.pos+delta.unit()*125.);
                p.mark_kind = MarkKind::ZedR;
                p.mark_end = t+3;
                p.mark_damage = 0;
                emit({Effect::SkillImpact,i,b.pos,from,0,0,0,1,true,false,0,"zed_r"});
            }
        }
        break;
    default: break;
    }
}

void Game::resolve_assassin_projectiles(int i, Combat& combat) {
    auto& p = current.p[i];
    auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t;
    for (auto& shot : current.projectiles[i]) {
        MissileKind kind = shot.kind;
        if (kind != MissileKind::AkaliE && kind != MissileKind::IreliaR && kind != MissileKind::TalonW && kind != MissileKind::ZedQ)
            continue;
        if (kind == MissileKind::TalonW && shot.left <= eps && !shot.returning) {
            const auto& w = kit.abilities[1];
            if (shot.activate == 0) shot.activate = t+w.delay;
            if (!ready(shot.activate,t)) continue;
            shot.returning = true;
            shot.left = 3*c.radius;
            shot.speed = w.return_speed;
            shot.damage = w.return_damage+w.return_bonus_ad*bonus_ad(i,p,t);
            shot.hit = false;
        }
        if (shot.returning) {
            shot.to = p.pos;
            shot.dir = (p.pos-shot.pos).unit();
        }
        double step = std::min(shot.speed*c.dt(),shot.left);
        if (shot.returning) step = std::min(step,(shot.to-shot.pos).norm());
        Vec next = shot.pos+shot.dir*step;
        double radius = shot.radius+body(1-i,b,t);
        bool hit = !shot.hit && combat.targetable(1-i)
            && segment_dist2({},shot.pos-combat.old[1-i],next-b.pos) <= radius*radius;
        shot.pos = next;
        shot.left -= step;
        if (kind == MissileKind::TalonW && !shot.returning && shot.left <= eps)
            shot.activate = t+kit.abilities[1].delay;
        if (hit) {
            shot.hit = true;
            if (kind == MissileKind::AkaliE) {
                combat.hit(i,0,shot.damage);
                p.mark_kind = MarkKind::AkaliE;
                p.mark_end = p.e_window = t+3;
                assassin_mark(i,t);
            } else if (kind == MissileKind::IreliaR) {
                combat.hit(i,0,shot.damage);
                p.mark_kind = MarkKind::Irelia;
                p.mark_end = t+5;
                assassin_mark(i,t);
                const auto& r = kit.abilities[3];
                place(i,{ObjectKind::IreliaWall,b.pos,shot.dir,b.pos,r.inner,0,t+r.duration,t,0,r.damage});
            } else if (kind == MissileKind::ZedQ) {
                int former = p.q_hits++;
                combat.hit(i,shot.damage,0);
                if (former == 1) p.resource = std::min(kit.resource_max,p.resource+30);
                ++stats[Q1_HIT];
            } else {
                int pass = shot.returning ? 2 : 1;
                if (!(p.q_hits&pass)) {
                    p.q_hits |= pass;
                    combat.hit(i,shot.damage,0);
                    if (shot.returning) combat.slow(1-i,.4,1);
                    assassin_mark(i,t);
                }
            }
            emit({Effect::ProjectileImpact,i,b.pos,shot.from,0,0,0,shot.returning ? 2 : 1,true,false,shot.radius,
                missile_names[int(kind)]});
            if (kind != MissileKind::TalonW) { shot = {}; continue; }
        }
        if (kind != MissileKind::TalonW && shot.left <= eps) shot = {};
        else if (shot.returning && (in_circle(shot.pos,p.pos,10) || shot.left <= eps)) shot = {};
    }
}
