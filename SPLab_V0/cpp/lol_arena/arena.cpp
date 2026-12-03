#include "arena.hpp"
#include <tuple>
#include <utility>

namespace arena {
namespace {
double segment_dist2(Vec p, Vec a, Vec b) {
    Vec d = b-a;
    double f = d.norm2() > eps ? std::clamp((p-a).dot(d)/d.norm2(), 0., 1.) : 0.;
    return (p-(a+d*f)).norm2();
}
bool intersects(Vec p, const std::array<Vec,4>& poly, double radius) {
    bool inside = true;
    for (int i = 0; i < 4; ++i) {
        Vec a = poly[i], b = poly[(i+1)%4];
        inside &= (b-a).cross(p-a) >= -eps;
        if (radius > 0 && segment_dist2(p,a,b) <= radius*radius+eps) return true;
    }
    return inside;
}
std::array<Vec,4> trapezoid(double back, double front, double near_half, double far_half) {
    return {Vec{back,-near_half}, Vec{front,-far_half}, Vec{front,far_half}, Vec{back,near_half}};
}
double rem(double until, double now) { return std::max(0., until-now); }
bool ready(double until, double now) { return until <= now+eps; }
bool locked(const Fighter& p, double t) {
    return !ready(p.cc,t) || p.pull || !ready(p.pull_lock,t) || !ready(p.charm,t) ||
        !ready(p.stun,t) || !ready(p.knockback,t) || !ready(p.fear,t);
}
enum Boost { Plain, HeavyStrike, FuryStrike, ChargedFuryStrike, BladeFirst, BladeSecond, BladeTrue, HammerHit, CannonSunder, AkaliStrike };
enum DashSkill { OrdinaryDash, Hook, WallJump, FirstSlice, SecondSlice, FurySlice, HammerLeap,
    SpiritRush, TargetedDash, AkaliUltimateDash };
bool uncancellable_windup(const Fighter& p) {
    return p.aa_boost == HeavyStrike || p.aa_boost == FuryStrike || p.aa_boost == ChargedFuryStrike
        || p.aa_boost == BladeFirst || p.aa_boost == BladeSecond || p.aa_boost == BladeTrue
        || p.aa_boost == AkaliStrike;
}
bool new_kit(const Config& c) { return c.champion != ChampionId::Aatrox; }
bool mage_kit(ChampionId id) { return id == ChampionId::Hwei || id == ChampionId::Syndra || id == ChampionId::Ekko; }
bool assassin_kit(ChampionId id) {
    return id == ChampionId::Akali || id == ChampionId::Irelia || id == ChampionId::Talon || id == ChampionId::Zed;
}
bool mobile_cast(const Config& c, const Fighter& p) {
    return (c.champion == ChampionId::Darius && p.cast == Q) ||
        (c.champion == ChampionId::Renekton && p.cast == Q) ||
        (c.champion == ChampionId::Camille && p.cast == W) ||
        (c.champion == ChampionId::Syndra && p.cast == Q);
}
bool in_cone(Vec delta, Vec direction, const Ability& spell, double enemy_body) {
    double distance = delta.norm();
    if (distance > spell.range+enemy_body+eps) return false;
    Vec edge = bearing(spell.angle/2);
    if (distance < eps || delta.dot(direction) >= distance*edge.x-eps) return true;
    // Outside the angular span, the nearest points are on the finite radial edges.
    Vec along = direction*(spell.range*edge.x);
    Vec side = direction.left()*(spell.range*edge.y);
    double reach2 = enemy_body*enemy_body+eps;
    return segment_dist2(delta,{},along+side) <= reach2 || segment_dist2(delta,{},along-side) <= reach2;
}
double renekton_q_radius(const Config& kit, const Fighter& p, double t) {
    const auto& q = kit.abilities[0];
    return q.range*(p.r_end > t ? q.range_multiplier : 1.);
}
double fox_fire_range(const Ability& spell, const Fighter& p, double t) {
    return p.extra_end > t ? std::max(spell.range,spell.bonus_range) : spell.range;
}
// Intersect a swept segment with the finite gate, whose normal is the cast direction.
bool crosses_gate(Vec from, Vec to, Vec center, Vec normal, double half_width) {
    Vec ray = to-from;
    double denominator = ray.dot(normal);
    if (std::abs(denominator) < eps) return false;
    double fraction = (center-from).dot(normal)/denominator;
    return fraction >= 0. && fraction <= 1. && std::abs((from+ray*fraction-center).cross(normal)) <= half_width;
}
bool fury_ready(const Config& c, const Fighter& p) {
    return c.resource_type == Resource::Fury && p.resource >= 50;
}
double hex_projection(Vec radial) {
    double projection = 0;
    for (int k = 0; k < 6; ++k) projection = std::max(projection,radial.dot(bearing(tau*(k+.5)/6)));
    return projection;
}
}

Shape q_shape(const Config& c, int stage) {
    Shape s;
    if (stage == 0) {
        s.poly = trapezoid(0,c.q1_length,c.q1_width/2,c.q1_width/2);
        s.sweet_poly = trapezoid(c.q1_length-c.q1_sweet,c.q1_length,c.q1_width/2,c.q1_width/2);
    } else if (stage == 1) {
        double h0 = c.q2_back_width/2, h1 = c.q2_front_width/2;
        s.poly = trapezoid(-c.q2_back,c.q2_front,h0,h1);
        s.sweet_poly = trapezoid(c.q2_front-c.q2_sweet,c.q2_front,
                                 h1-(h1-h0)*c.q2_sweet/(c.q2_front+c.q2_back),h1);
    } else {
        s.circular = true;
        s.center = {c.q3_offset,0};
        s.radius = c.q3_radius;
        s.sweet_radius = c.q3_sweet;
    }
    return s;
}

int q_hit(const Config& c, int stage, Vec local, double radius) {
    Shape s = q_shape(c,stage);
    double sweet_extent = c.q_circle_all ? radius : 0;
    if (s.circular) {
        double distance = (local-s.center).norm();
        if (distance > s.radius+sweet_extent+eps) return 0;
        return distance <= s.sweet_radius+sweet_extent+eps ? 2 : 1;
    }
    if (!intersects(local,s.poly,radius)) return 0;
    return intersects(local,s.sweet_poly,sweet_extent) ? 2 : 1;
}

std::array<Vec,4> tether_shape(const Config& c) {
    return trapezoid(-c.w_back,c.w_front,c.w_near,c.w_far);
}

Game::Game(const Config& config, std::uint64_t seed, bool render)
    : Game(config,config,seed,render) {}
Game::Game(const Config& first, const Config& second, std::uint64_t seed, bool render)
    : c(first), history(c.delay_ticks+1), distances(c.tail_ticks()), seats{&first,&second},
      visual(render ? std::optional<Visuals>(std::in_place) : std::nullopt) { reset(seed); }

double Game::random() {
    std::uint64_t z = (clock.rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return double((z ^ (z >> 31)) >> 11) * 0x1p-53;
}
Vec Game::clamp(int i, Vec pos) const {
    const auto& p = current.p[i];
    const auto& other = current.p[1-i];
    double t = now(), limit = c.radius-config(i).body;
    if (config(i).champion == ChampionId::Renekton) limit = c.radius-body(i,p,t);
    if (pos.norm2() > limit*limit) pos = pos.unit()*limit;
    if (other.cage_end > t) {
        Vec radial = pos-other.cage_center;
        double radius = config(1-i).abilities[3].radius;
        double projection = hex_projection(radial);
        double apothem = radius*std::cos(tau/12);
        if (projection > apothem) pos = other.cage_center+radial*(apothem/projection);
    }
    return pos;
}
void Game::reset(std::uint64_t seed) {
    clock = {};
    clock.rng = seed;
    double angle = tau*random(), d = c.spawn_min + random()*(c.spawn_max-c.spawn_min);
    Vec p = bearing(angle)*(d/2);
    scenario({p*-1,p},{config(0).hp,config(1).hp});
}
void Game::scenario(std::array<Vec,2> positions, std::array<double,2> hp) {
    auto rng = clock.rng;
    clock = {};
    clock.rng = rng;
    current = {};
    stats = {};
    seat_stats = {};
    if (visual) {
        visual->events.clear();
        visual->swings = {};
    }
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        const auto& kit = config(i);
        p.pos = p.seen_pos = clamp(i,positions[i]);
        p.face = (positions[1-i]-positions[i]).unit();
        p.hp = std::clamp(hp[i],0.,kit.hp);
        if (kit.resource_type == Resource::Mana || kit.resource_type == Resource::Energy) p.resource = kit.resource_max;
        recent_trail[i].fill({p.pos,p.hp,0});
        if (kit.champion == ChampionId::Ekko) p.echo_pos = p.pos;
    }
    if (c.enable_bushes) {
        last_seen_tick.fill(-1);
        for (int i = 0; i < 2; ++i) {
            if (!is_enemy_visible(i,current,0)) {
                // Never aim a newly spawned observer at a concealed opponent.
                auto& p = current.p[i];
                p.face = p.pos.norm2() > eps ? (p.pos*-1).unit() : Vec{i ? -1. : 1.,0};
                current.p[1-i].seen_pos = {};
            }
        }
    }
    std::fill(history.begin(),history.end(),current);
    if (c.enable_bushes) update_bush_memory();
    std::fill(distances.begin(),distances.end(),0.);
}
double Game::ad(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    if (kit.champion == ChampionId::Aatrox) return kit.ad*(1+(p.r_end > t ? kit.r_ad : 0));
    return kit.ad+(kit.champion == ChampionId::Darius && p.buff_end > t ? 55 : 0);
}
double Game::bonus_ad(int i, const Fighter& p, double t) const {
    return ad(i,p,t)-config(i).ad;
}
double Game::hp_max(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    return kit.hp+(kit.champion == ChampionId::Renekton && p.r_end > t ? 300. : 0.);
}
double Game::body(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    return kit.body*(p.r_end > t ? kit.r_size : 1.);
}
double Game::attack_speed(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    if (kit.champion == ChampionId::Jayce && !p.form && p.w_charges && p.boost_end > t) return 2.5;
    if (kit.champion == ChampionId::Camille && p.boost_end > t) return kit.as+.40*kit.as_ratio;
    if (kit.champion == ChampionId::Irelia && p.stacks_end > t) return kit.as+kit.as_ratio*kit.p_fraction*p.stacks;
    return kit.as;
}
double Game::ms_bonus(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    double stance = kit.champion == ChampionId::Aatrox && p.r_end > t
        ? kit.r_speed*std::pow(kit.r_decay,std::floor((t-p.r_start+eps)/kit.r_interval)) : 0.;
    if (p.speed_end > t) stance += p.speed_bonus*(p.speed_decay ? (p.speed_end-t)/(p.speed_end-p.speed_start) : 1.);
    return stance;
}
double Game::ms(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    double slow = 0.;
    if (p.slow > t) slow = p.slow_start > 0. ? p.slow_amount*(p.slow-t)/(p.slow-p.slow_start) : p.slow_amount;
    double v = kit.speed*(1+ms_bonus(i,p,t))*(1-slow);
    if (v > 490) return 230 + .5*v;
    if (v > 415) return 83 + .8*v;
    return v < 220 ? 110 + .5*v : v;
}
double Game::attack_range(int i, const Fighter& p, double t) const {
    const auto& kit = config(i);
    double base = kit.champion == ChampionId::Jayce && p.form ? kit.followup_range : kit.aa_range;
    if (kit.champion == ChampionId::Aatrox && ready(p.p_ready,t)) return base+kit.p_range;
    if (kit.champion == ChampionId::Renekton && p.r_end > t) base += 25;
    if (p.aa_boost_end > t) {
        if (p.aa_boost == HeavyStrike || p.aa_boost == FuryStrike || p.aa_boost == ChargedFuryStrike)
            base += kit.abilities[1].range;
        if (p.aa_boost == BladeFirst || p.aa_boost == BladeSecond || p.aa_boost == BladeTrue)
            base += kit.abilities[0].range;
        if (p.aa_boost == AkaliStrike
            || (kit.champion == ChampionId::Ekko && p.aa_boost != Plain && ready(p.root,t)))
            base = kit.followup_range;
    }
    return base;
}
double Game::range(int i, const Fighter& a, const Fighter& b, double t, double enemy_time) const {
    const auto& ka = config(i);
    const auto& kb = config(1-i);
    double bodies = ka.body == kb.body ? ka.body*((a.r_end > t ? ka.r_size : 1.)+(b.r_end > enemy_time ? kb.r_size : 1.))
        : body(i,a,t)+body(1-i,b,enemy_time);
    return attack_range(i,a,t)+bodies;
}
const Ability& Game::ability(int i, const Fighter& p, int command) const {
    int slot = command-Q+(p.form && command != R ? 4 : 0);
    return config(i).abilities[slot];
}
int Game::bush_at(Vec pos) const {
    const auto bushes = lane_bushes(c.radius);
    for (int b = 0; b < int(bushes.size()); ++b) {
        if ((pos-bushes[b].center).norm2() <= bushes[b].radius*bushes[b].radius) return b;
    }
    return -1;
}

bool Game::is_enemy_visible(int observer, const Frame& frame, double t) const {
    const auto& enemy = frame.p[1-observer];
    if (enemy.reveal_end > t) return true;
    if (!ready(enemy.stealth,t)) return false;
    if (!c.enable_bushes) return true;
    int bush = bush_at(enemy.pos);
    const auto& own = frame.p[observer];
    double facecheck_radius = config(observer).body + config(1-observer).body;
    return bush < 0 || bush_at(own.pos) == bush || (enemy.pos-own.pos).norm2() <= facecheck_radius*facecheck_radius;
}

void Game::reveal_bush_cast(int seat, double t) {
    if (c.enable_bushes && bush_at(current.p[seat].pos) >= 0)
        current.p[seat].reveal_end = t + 1.5;
}

void Game::update_bush_memory() {
    for (int i = 0; i < 2; ++i) {
        if (is_enemy_visible(i,current,now()) && is_enemy_visible(i,delayed(),history_now())) {
            current.p[1-i].seen_pos = delayed().p[1-i].pos;
            last_seen_tick[i] = std::max(0,clock.tick-c.delay_ticks);
        }
    }
}

Vec Game::known_position(int target) const {
    if (c.enable_bushes)
        return last_seen_tick[1-target] < 0 ? current.p[1-target].pos : current.p[target].seen_pos;
    const auto& historical = delayed().p[target];
    return is_enemy_visible(1-target,delayed(),history_now()) ? historical.pos : historical.seen_pos;
}

TrailPoint Game::four_seconds_ago(int seat) const {
    return recent_trail[seat][std::max(0,clock.tick-rewind_ticks)%(rewind_ticks+1)];
}

const WorldObject* Game::find_object(int seat, ObjectKind kind, double t) const {
    const auto& slots = current.objects[seat];
    auto found = std::find_if(slots.begin(),slots.end(),[&](const auto& o) { return o.kind == kind && o.end > t; });
    return found == slots.end() ? nullptr : &*found;
}

WorldObject* Game::find_object(int seat, ObjectKind kind, double t) {
    return const_cast<WorldObject*>(std::as_const(*this).find_object(seat,kind,t));
}

WorldObject* Game::place(int seat, WorldObject object) {
    auto& slots = current.objects[seat];
    auto slot = std::find_if(slots.begin(),slots.end(),[&](const auto& o) {
        return o.kind == ObjectKind::None || ready(o.end,now());
    });
    if (slot == slots.end()) slot = std::min_element(slots.begin(),slots.end(),[](const auto& a,const auto& b) {
        return a.end < b.end;
    });
    *slot = object;
    return &*slot;
}

void Game::conceal(int seat, double t) {
    auto& p = current.p[seat];
    if (config(seat).champion != ChampionId::Akali) return;
    const auto* smoke = find_object(seat,ObjectKind::AkaliSmoke,t);
    p.stealth = !p.dash && smoke && (p.pos-smoke->pos).norm2() <= smoke->radius*smoke->radius ? smoke->end : 0.;
}

void Game::mask(int i, const Frame& frame, bool* out, double enemy_time) const {
    const auto& other = frame.p[1-i];
    std::fill_n(out,num_cmds,false);
    out[NOOP] = true;
    const auto& p = current.p[i];
    const auto& kit = config(i);
    double t = now();
    if (clock.done) return;
    if (p.channel > t) { out[W] = kit.champion == ChampionId::Irelia; return; }
    if (locked(p,t)) return;
    if (p.aa_self_lock > t) {
        out[R] = kit.champion == ChampionId::Renekton && ready(p.r_ready,t);
        return;
    }
    if (p.aa_windup > t && (p.aa_boost == FuryStrike || p.aa_boost == ChargedFuryStrike)) return;
    const auto& live_enemy = current.p[1-i];
    ChampionId opposing_kit = config(1-i).champion;
    bool immediate_phase = opposing_kit == ChampionId::Ekko || opposing_kit == ChampionId::Zed;
    bool targetable = ready(other.untargetable,enemy_time) && is_enemy_visible(i,frame,enemy_time)
        && is_enemy_visible(i,current,t) && (!immediate_phase || ready(live_enemy.untargetable,t));
    bool rooted = p.root > t;
    double r = range(i,p,other,t,enemy_time), delta = (p.pos-other.pos).norm2();
    if (new_kit(kit)) {
        if (p.cast != NOOP) {
            out[MOVE] = !rooted && mobile_cast(kit,p);
            out[FLASH] = !rooted && kit.champion == ChampionId::Darius && p.cast == Q && !p.flash_used && ready(p.flash_ready,t);
            return;
        }
        out[MOVE] = !rooted && p.wall_hang <= t;
        out[FLASH] = out[MOVE] && !p.flash_used && ready(p.flash_ready,t);
        out[ATTACK] = targetable && !p.dash && p.wall_hang <= t && p.aa_windup == 0 && ready(p.aa_ready,t) && delta <= r*r;
        if (mage_kit(kit.champion) || assassin_kit(kit.champion)) {
            for (int cmd = Q; cmd <= R; ++cmd) {
                out[cmd] = mage_kit(kit.champion) ? mage_legal(i,cmd,frame,t) : assassin_legal(i,cmd,other,t,targetable);
                if (rooted && kit.champion == ChampionId::Ekko && (cmd == E || cmd == R)) out[cmd] = false;
            }
            if (kit.champion == ChampionId::Syndra) out[R] &= targetable;
            return;
        }
        const std::array<double,4> cooldowns{p.q_ready,p.w_ready,p.e_ready,p.r_ready};
        for (int cmd = Q; cmd <= R; ++cmd) {
            const auto& spell = ability(i,p,cmd);
            bool recast = (cmd == Q && kit.champion == ChampionId::Camille && p.q_stage && ready(p.q2_lock,t) && p.q_window > t)
                || (cmd == E && p.e_window > t && !p.dash)
                || (cmd == R && p.r_charges && ready(p.r_next,t) && p.r_end > t);
            bool uses_mana = kit.resource_type == Resource::Mana && !(cmd == R && p.r_charges) &&
                !(cmd == E && kit.champion == ChampionId::Camille && recast) &&
                !(cmd == Q && kit.champion == ChampionId::Camille && recast);
            out[cmd] = (recast || ready(cooldowns[cmd-Q],t)) && (!uses_mana || p.resource+eps >= spell.cost);
            if (p.wall_hang > t && cmd != E) out[cmd] = false;
        }
        if (p.dash) out[E] = false;
        if (kit.champion == ChampionId::Darius || kit.champion == ChampionId::Camille)
            out[R] &= targetable && delta <= kit.abilities[3].range*kit.abilities[3].range;
        if (kit.champion == ChampionId::Jayce && p.form) {
            double q_range = ability(i,p,Q).range, e_range = ability(i,p,E).range+body(i,p,t)+body(1-i,other,enemy_time);
            out[Q] &= targetable && delta <= q_range*q_range;
            out[E] &= targetable && delta <= e_range*e_range;
        }
        if (rooted) {
            if (kit.champion == ChampionId::Renekton || (kit.champion == ChampionId::Camille && p.e_window > t)) out[E] = false;
            if (kit.champion == ChampionId::Camille || kit.champion == ChampionId::Ahri) out[R] = false;
            if (kit.champion == ChampionId::Jayce && p.form) out[Q] = false;
        }
        return;
    }
    out[E] = !rooted && ready(p.e_ready,t);
    out[FLASH] = !rooted && !p.flash_used && ready(p.flash_ready,t);
    if (p.cast == Q || p.cast == W) return;
    out[MOVE] = !rooted;
    if (p.cast != NOOP) return;
    out[ATTACK] = targetable && !p.dash && p.aa_windup == 0 && ready(p.aa_ready,t) && delta <= r*r;
    out[Q] = ready(p.q_ready,t) && (p.q_stage == 0 || ready(p.q_next,t));
    out[W] = ready(p.w_ready,t);
    out[R] = ready(p.r_ready,t);
}
Vec Game::delayed_axis(int i) const {
    const auto& p = current.p[i];
    Vec delta = known_position(1-i)-p.pos;
    return delta.norm2() > eps ? delta.unit() : p.face;
}

Game::Parameters Game::parameters(int i, int cmd, double t) const {
    const auto& kit = config(i);
    const auto& p = current.p[i];
    auto bins = [](double lo, double hi) {
        std::array<double,num_dists> values{};
        for (int k = 0; k < num_dists; ++k) values[k] = lo+(hi-lo)*k/(num_dists-1);
        return Parameters{true,values};
    };
    if (cmd == FLASH) return bins(.2*kit.f_max,kit.f_max);
    if (cmd == MOVE) return {true};
    if (cmd < Q || cmd > R) return {false};
    double range = ability(i,p,cmd).range;
    switch (kit.champion) {
    case ChampionId::Aatrox:
        return cmd == E ? bins(kit.e_min,kit.e_max) : Parameters{cmd != R};
    case ChampionId::Darius:
        return {cmd == E};
    case ChampionId::Renekton:
        return {cmd == E};
    case ChampionId::Camille:
        return {cmd == W || cmd == E};
    case ChampionId::Ahri:
        return {cmd != W};
    case ChampionId::Jayce:
        if (!p.form && cmd == E) return {true,{100,200,325,485,650}};
        return {!p.form && cmd == Q};
    case ChampionId::Akali:
        if (cmd == W) return bins(0,350.);
        if (cmd == R) return {p.recast_r > t};
        return {cmd != E || p.mark_kind != MarkKind::AkaliE || p.mark_end <= t};
    case ChampionId::Hwei:
        if (!p.hwei_book) return {cmd == R};
        if (cmd == R || (p.hwei_book == 2 && cmd == E)) return {false};
        if ((p.hwei_book == 1 && cmd == W) || (p.hwei_book == 2 && cmd == W)
            || (p.hwei_book == 3 && (cmd == W || cmd == E)))
            return bins(0,kit.abilities[QQSlot+(p.hwei_book-1)*3+cmd-Q].range);
        return {true};
    case ChampionId::Syndra:
        if (cmd == Q || (cmd == W && p.w_charges)) return bins(0,range);
        return {cmd == E};
    case ChampionId::Irelia:
        if (cmd == E) return {true,{.15*range,.35*range,.55*range,.78*range,range}};
        return {cmd != Q};
    case ChampionId::Ekko:
        if (cmd == W) return bins(0,range);
        if (cmd == E) return bins(.4*range,range);
        return {cmd == Q};
    case ChampionId::Talon:
        return {cmd == W || cmd == E};
    case ChampionId::Zed:
        if (cmd == W) {
            const auto* shadow = find_object(i,ObjectKind::ZedShadowW,t);
            return shadow && !shadow->used ? Parameters{false} : bins(325,range);
        }
        return {cmd == Q};
    }
    return {false};
}

Action Game::action(int i, int cmd, int direction, int distance, bool mirror) const {
    if (cmd < 0 || cmd >= num_cmds || direction < 0 || direction >= num_dirs || distance < 0 || distance >= num_dists)
        throw std::invalid_argument("action out of range");
    const auto params = parameters(i,cmd,now());
    int index = mirror ? (num_dirs-direction)%num_dirs : direction;
    Vec x = delayed_axis(i), rot = bearing(tau*index/num_dirs);
    Vec aim = params.direction ? x*rot.x+x.left()*rot.y : current.p[i].face;
    bool uses_distance = params.distances.back() > 0;
    return {cmd,aim,params.distances[distance],false,params.direction ? index : -1,uses_distance ? distance : -1};
}
Action Game::point(int cmd, Vec target, int seat) const {
    if (cmd < 0 || cmd > ATTACK_MOVE || !std::isfinite(target.x) || !std::isfinite(target.y))
        throw std::invalid_argument("invalid point action");
    const auto& p = current.p[seat];
    Vec delta = target-p.pos;
    double d = delta.norm();
    Vec aim = d > eps ? delta*(1/d) : p.face;
    auto params = parameters(seat,cmd,now());
    Vec x = delayed_axis(seat);
    int direction = int(std::lround(std::atan2(x.cross(aim),x.dot(aim))*num_dirs/tau));
    auto nearest = std::min_element(params.distances.begin(),params.distances.end(),[d](double a,double b) {
        return std::abs(d-a) < std::abs(d-b);
    });
    int distance = params.distances.back() > 0 ? int(nearest-params.distances.begin()) : -1;
    return {cmd,aim,d,true,params.direction ? (direction+num_dirs)%num_dirs : -1,distance};
}
bool Game::threatened(int i, double t) const {
    const auto& enemy = current.p[1-i];
    const auto& p = current.p[i];
    if (current.tether[1-i].end > t) return true;
    if (current.missile[1-i].left > 0 && (current.missile[1-i].pos-p.pos).norm() < 450) return true;
    for (const auto& missile : current.projectiles[1-i]) {
        if (missile.kind != MissileKind::None && (missile.pos-p.pos).norm2() < 450*450) return true;
    }
    Vec d = p.pos-enemy.pos;
    const auto& other = config(1-i);
    return enemy.cast == Q && (new_kit(other) ? d.norm() <= other.abilities[0].range :
        q_hit(other,enemy.q_stage,{d.dot(enemy.cast_dir),enemy.cast_dir.cross(d)},config(i).body) != 0);
}
void Game::start_attack(int i, double t, Vec target) {
    auto& p = current.p[i];
    const auto& kit = config(i);
    double rate = attack_speed(i,p,t);
    if (p.aa_boost_end <= t) p.aa_boost = Plain;
    p.aa_empowered = new_kit(kit) ? p.aa_boost || (kit.champion == ChampionId::Jayce && !p.form && p.w_charges)
                                : ready(p.p_ready,t);
    bool fury = p.aa_boost == FuryStrike || p.aa_boost == ChargedFuryStrike;
    bool blink_strike = kit.champion == ChampionId::Ekko && p.aa_boost != Plain;
    p.aa_windup = t+(fury ? kit.abilities[1].cast : blink_strike ? .25 : kit.windup/rate);
    p.aa_ready = std::max(p.aa_windup,t+1/rate);
    if (fury) {
        p.cast = W; p.cast_start = t; p.cast_end = p.aa_windup;
    }
    if (kit.champion == ChampionId::Akali) p.reveal_end = t+1.;
    reveal_bush_cast(i,t);
    p.face = (target-p.pos).unit();
}
void Game::cast(int i, const Action& a, double t, const Mask& legal, Vec attack_target) {
    auto& p = current.p[i];
    const auto& c = config(i);
    p.last_cmd = a.cmd == CHASE || a.cmd == ATTACK_MOVE ? ATTACK : a.cmd == STOP ? NOOP : a.cmd;
    p.last_dir = a.dir_index;
    p.last_dist = a.dist_index;
    if (a.cmd == NOOP) return;
    if (a.cmd < STOP && !legal[a.cmd]) return;
    if (a.cmd >= STOP && !legal[MOVE]) return;

    bool changes_book = c.champion == ChampionId::Hwei
        && (p.hwei_book == 0 ? a.cmd >= Q && a.cmd <= E : a.cmd == R);
    if (a.cmd != ATTACK && a.cmd != CHASE && a.cmd != ATTACK_MOVE && !changes_book
        && p.aa_windup > 0 && !uncancellable_windup(p)) {
        p.aa_windup = 0;
        p.aa_ready = t;
    }
    if (a.cmd == MOVE || a.cmd == STOP || a.cmd == CHASE || a.cmd == ATTACK_MOVE) {
        p.motion = a.cmd == STOP ? NOOP : a.cmd == MOVE && a.point ? STOP : a.cmd;
        p.move = a.dir;
        bool has_goal = (a.cmd == MOVE && a.point) || a.cmd == ATTACK_MOVE;
        p.goal = has_goal ? clamp(i,p.pos+a.dir*a.distance) : p.pos;
        return;
    }
    if (a.cmd == ATTACK) {
        p.motion = NOOP;
        start_attack(i,t,attack_target);
    } else if (a.cmd == FLASH || (a.cmd == E && !new_kit(c))) {
        double d = a.cmd == E ? std::clamp(a.distance,c.e_min,c.e_max) : std::clamp(a.distance,0.,c.f_max);
        Vec target = clamp(i,p.pos+a.dir*d);
        p.trail_from = p.pos;
        p.trail_to = target;
        p.trail_cmd = a.cmd;
        p.trail_end = t+.35;
        if (visual) visual->events.push_back({a.cmd == E ? Effect::Dash : Effect::Flash,i,p.pos,target});
        if (a.cmd == E) {
            p.e_ready = t+c.e_cd;
            p.aa_ready = t;
            p.dash_goal = target;
            p.dash = (target-p.pos).norm2() > eps;
            if (p.cast == Q) {
                ++stats[QE];
                ++stats[t-p.cast_start < c.q_cast/2 ? E_EARLY : E_LATE];
            } else ++stats[threatened(i,t) ? E_DEFENSE : E_OTHER];
        } else {
            ++stats[p.cast == Q || p.cast == W || !threatened(i,t) ? FLASH_OFFENSE : FLASH_DEFENSE];
            if (p.cast == Q) ++stats[QFLASH];
            p.flash_used = true;
            p.flash_ready = t+c.f_cd;
            if (p.dash) p.dash_goal = clamp(i,p.dash_goal+target-p.pos);
            p.pos = target;
        }
    } else if (new_kit(c)) {
        if (mage_kit(c.champion)) cast_mage(i,a,t);
        else if (assassin_kit(c.champion)) cast_assassin(i,a,t);
        else cast_kit(i,a,t);
    } else {
        if (a.cmd == Q || a.cmd == W) reveal_bush_cast(i,t);
        p.cast = a.cmd;
        p.cast_start = t;
        p.cast_dir = a.dir;
        if (a.cmd == Q) {
            p.motion = NOOP;
            p.face = a.dir;
            p.cast_end = t+c.q_cast;
            p.q_next = t+c.q_recast;
            p.q_window = t+c.q_window;
            count_combat(i,Q1_CAST+p.q_stage,SEAT_Q_CAST);
        } else if (a.cmd == W) {
            p.motion = NOOP;
            p.face = a.dir;
            p.cast_end = t+c.w_cast;
            p.w_ready = t+c.w_cd;
            count_combat(i,W_CAST,SEAT_W_CAST);
        } else {
            p.cast_end = t+c.r_cast;
            p.r_ready = t+c.r_cd;
            count_combat(i,R_CAST,SEAT_R_CAST);
            stats[R_TIME] += t;
            stats[R_HP] += p.hp/c.hp;
        }
    }
}

void Game::emit(VisualEvent event) {
    if (visual) visual->events.push_back(event);
}
void Game::apply_dash(int i, Vec goal, double speed, int skill, double t) {
    auto& p = current.p[i];
    p.trail_from = p.pos;
    p.trail_to = p.dash_goal = clamp(i,goal);
    p.trail_cmd = E;
    p.trail_end = t+.35;
    p.dash = skill == TargetedDash || (p.dash_goal-p.pos).norm2() > eps;
    p.dash_hit = false;
    p.dash_speed = speed;
    p.dash_skill = skill;
    if (p.dash || skill == Hook) emit({Effect::Dash,i,p.pos,p.dash_goal});
}
Projectile* Game::launch(int i, Projectile missile) {
    auto& projectiles = current.projectiles[i];
    auto slot = std::find_if(projectiles.begin(),projectiles.end(),[](const Projectile& p) { return p.kind == MissileKind::None; });
    if (slot == projectiles.end()) return nullptr;
    *slot = missile;
    return &*slot;
}
void Game::empower_fury(Fighter& p, double t, double amount, double max_hp) {
    p.resource = std::min(100., p.resource + amount*(p.hp < max_hp/2 ? 1.5 : 1.));
    p.last_combat = t;
}
void Game::cast_kit(int i, const Action& a, double t) {
    auto& p = current.p[i];
    const auto& enemy = current.p[1-i];
    const auto& kit = config(i);
    const auto& spell = ability(i,p,a.cmd);
    ChampionId id = kit.champion;
    std::array<double*,4> cooldown{&p.q_ready,&p.w_ready,&p.e_ready,&p.r_ready};
    bool second_q = a.cmd == Q && id == ChampionId::Camille && p.q_stage && p.q_window > t;
    bool second_e = a.cmd == E && p.e_window > t;
    bool next_r = a.cmd == R && id == ChampionId::Ahri && p.r_charges > 0;
    bool free = second_q || (second_e && id == ChampionId::Camille) || next_r;
    if (kit.resource_type == Resource::Mana && !free) p.resource = std::max(0.,p.resource-spell.cost);
    if (!(second_q || second_e || next_r)) *cooldown[a.cmd-Q] = t+spell.cooldown;
    if (a.cmd == Q) count_combat(i,Q1_CAST+(second_q ? 1 : 0),SEAT_Q_CAST);
    if (a.cmd == W) count_combat(i,W_CAST,SEAT_W_CAST);
    if (a.cmd == R) {
        count_combat(i,R_CAST,SEAT_R_CAST); stats[R_TIME] += t; stats[R_HP] += p.hp/hp_max(i,p,t);
    }
    p.cast_dir = a.dir;
    if (id == ChampionId::Jayce && a.cmd == R) {
        std::swap(p.q_ready,p.alt_ready[0]); std::swap(p.w_ready,p.alt_ready[1]); std::swap(p.e_ready,p.alt_ready[2]);
        p.form = 1-p.form;
        p.speed_start = t; p.speed_end = t+spell.duration; p.speed_bonus = spell.damage/kit.speed; p.speed_decay = false;
        p.aa_boost = p.form ? HammerHit : CannonSunder;
        p.aa_boost_end = t+999.;
        emit({Effect::FormChange,i,p.pos,p.pos,0,0,0,p.form,true,false,0,p.form ? "hammer" : "cannon"});
        return;
    }
    if ((id == ChampionId::Darius && a.cmd == W) || (id == ChampionId::Renekton && a.cmd == W)
        || (id == ChampionId::Camille && a.cmd == Q)) {
        if (id == ChampionId::Darius) p.aa_boost = HeavyStrike;
        if (id == ChampionId::Renekton) p.aa_boost = FuryStrike;
        if (id == ChampionId::Camille) {
            p.aa_boost = !second_q ? BladeFirst : ready(p.q_next,t) ? BladeTrue : BladeSecond;
            if (second_q) { p.q_stage = 0; p.q_window = p.q_next = p.q2_lock = 0; }
        }
        p.aa_boost_end = t+(id == ChampionId::Renekton ? 7. : 4.);
        p.aa_ready = t;
        return;
    }
    if (id == ChampionId::Renekton && a.cmd == E) {
        bool full = second_e && fury_ready(kit,p);
        if (full) p.resource -= 50;
        p.e_window = 0;
        int skill = full ? FurySlice : second_e ? SecondSlice : FirstSlice;
        apply_dash(i,p.pos+a.dir*spell.range,760.+ms(i,p,t),skill,t);
        return;
    }
    if (id == ChampionId::Camille && a.cmd == E) {
        if (second_e) {
            p.wall_hang = p.e_window = 0;
            Vec target = enemy.pos-p.pos;
            bool toward = target.norm2() <= 1400.*1400. && target.dot(a.dir) > .707*target.norm();
            double distance = toward ? spell.range : spell.range/2;
            apply_dash(i,p.pos+a.dir*distance,1050.+ms(i,p,t),WallJump,t);
        } else {
            // Positive root of |pos + k*dir|² = R². Use the wall, not the center limit.
            double along = p.pos.dot(a.dir);
            double distance = -along+std::sqrt(std::max(0.,along*along+c.radius*c.radius-p.pos.norm2()));
            p.hook_point = p.pos+a.dir*std::min(distance,spell.range);
            if (distance <= spell.range+eps) apply_dash(i,p.hook_point,spell.speed,Hook,t);
            else {
                p.trail_from = p.pos; p.trail_to = p.hook_point; p.trail_end = t+.16;
                emit({Effect::SkillImpact,i,p.hook_point,p.pos,0,0,0,1,false,false,0,"camille_hook"});
            }
        }
        return;
    }
    if (id == ChampionId::Jayce && !p.form && a.cmd == E) {
        p.gate_pos = clamp(i,p.pos+a.dir*std::clamp(a.distance,0.,spell.range));
        p.gate_dir = a.dir;
        p.gate_end = t+spell.duration;
        p.gate_used = false;
        return;
    }
    if (id == ChampionId::Jayce && p.form && a.cmd == Q) {
        Vec direction = (enemy.pos-p.pos).unit();
        apply_dash(i,enemy.pos-direction*(body(i,p,t)+body(1-i,enemy,t))*.65,spell.speed,HammerLeap,t);
        // Point-blank leaps still resolve an impact.
        return;
    }
    if (id == ChampionId::Ahri && a.cmd == R) {
        if (!next_r) { p.r_end = t+spell.duration; p.r_charges = 3; }
        --p.r_charges;
        p.r_next = t+1;
        apply_dash(i,p.pos+a.dir*spell.range,spell.move_speed+ms(i,p,t),SpiritRush,t);
        p.trail_cmd = R;
        emit({Effect::SkillImpact,i,p.dash_goal,p.pos,0,0,0,3-p.r_charges,true,false,0,"ahri_r_dash"});
        return;
    }
    if (id == ChampionId::Renekton && a.cmd == R) p.aa_self_lock = 0;
    p.cast = a.cmd;
    p.cast_start = t; p.cast_end = t+spell.cast;
    p.cast_empowered = id == ChampionId::Renekton && a.cmd == Q && fury_ready(kit,p);
    if (p.cast_empowered) p.resource -= 50;
    if (id == ChampionId::Camille && a.cmd == R) p.untargetable = p.cast_end;
    if (id == ChampionId::Jayce && p.form && a.cmd == E) current.p[1-i].root = std::max(current.p[1-i].root,p.cast_end);
    if (!mobile_cast(kit,p) && spell.cast > 0) p.motion = NOOP;
    if (a.dir_index >= 0 && (a.cmd == Q || a.cmd == E)) p.face = a.dir;
}
void Game::advance(const std::array<Action,2>& actions, int ticks, std::array<bool,2> apply) {
    if (clock.done) return;
    if (visual) visual->events.clear();
    double t = now();
    std::array<Mask,2> legal;
    for (int i = 0; i < 2; ++i) mask(i,current,legal[i].data(),t);
    const std::array<Vec,2> targets{current.p[1].pos,current.p[0].pos};
    if (c.enable_bushes) {
        for (int i = 0; i < 2; ++i) {
            if (actions[i].cmd == CHASE) apply[i] &= is_enemy_visible(i,current,t);
            if (actions[i].cmd == ATTACK) legal[i][ATTACK] &= is_enemy_visible(i,delayed(),history_now());
        }
    }
    for (int i = 0; i < 2; ++i) if (apply[i]) {
        cast(i,actions[i],t,legal[i],c.enable_bushes ? targets[i] : current.p[1-i].pos);
    }
    tick();
    continue_ticks(ticks-1);
}
void Game::continue_ticks(int ticks) {
    for (int k = 0; k < ticks && !clock.done; ++k) {
        if (visual) visual->events.clear();
        tick();
    }
}

struct Game::Combat {
    struct Hit {
        int seat;
        double physical, magic, pure, healing, drain, raw_damage;
        bool shatter, attack, passive;
    };
    Game& game;
    double t;
    const std::array<Vec,2>& old;
    std::array<Hit,48> impacts;
    int count = 0;
    std::array<double,2> damage{}, heal{}, airborne{}, stun{}, charm{}, knockback{}, pull_speed{}, fear{}, root{};
    std::array<bool,2> pulled{};
    std::array<Vec,2> anchors{};

    bool targetable(int seat) const { return ready(game.current.p[seat].untargetable,t); }
    void hit(int i, double physical, double magic, double pure = 0, double healing = 0,
             bool shatter = false, bool attack = false, bool passive = false, double drain = 0) {
        if (!targetable(1-i) || count == int(impacts.size())) return;
        const auto& kit = game.config(i);
        auto& p = game.current.p[i];
        auto& b = game.current.p[1-i];
        const auto& enemy = game.config(1-i);
        double resist = enemy.champion == ChampionId::Jayce && b.form ? enemy.abilities[3].resists : 0;
        double armor = (enemy.armor+resist)*(1-(b.shred_end > t ? b.shred_armor : 0));
        double mr = (enemy.mr+resist)*(1-(b.shred_end > t ? b.shred_mr : 0));
        armor *= 1-kit.armor_penetration;
        double raw_damage = physical+magic;
        if (b.channel > t) { physical *= .50; magic *= .75; }
        impacts[count++] = {i,physical*mit(armor),magic*mit(mr),pure,healing,drain,raw_damage,shatter,attack,passive};
        if (kit.resource_type == Resource::Fury) p.last_combat = t;
        if (enemy.resource_type == Resource::Fury) b.last_combat = t;
    }
    void slow(int i, double amount, double duration, bool decays = false) {
        auto& p = game.current.p[i];
        if (p.slow > t && p.slow_amount > amount && p.slow_start == 0.) return;
        p.slow_start = decays ? t : 0.;
        p.slow = t+duration;
        p.slow_amount = amount;
    }
    void control(int i, Effect type, double duration) {
        if (game.current.p[1-i].channel > t) return;
        auto& timers = type == Effect::Stun ? stun : type == Effect::Charm ? charm : type == Effect::Fear ? fear
            : type == Effect::Root ? root : knockback;
        timers[1-i] = std::max(timers[1-i],t+duration);
        game.emit({type,i,game.current.p[1-i].pos,game.current.p[i].pos,0,0,0,0,true,false,duration});
    }
    void bleed(int i) {
        auto& p = game.current.p[i];
        if (p.stacks_end <= t) p.stacks = 0;
        if (p.stacks == 0) p.stack_tick = t+1.25;
        int former = p.stacks;
        p.stacks = p.buff_end > t ? 5 : std::min(5,p.stacks+1);
        p.stacks_end = t+5;
        if (former < 5 && p.stacks == 5 && p.buff_end <= t) {
            p.buff_end = t+5;
            game.emit({Effect::Bloodrage,i,p.pos,p.pos,0,0,0,5,true,false,5});
        }
    }
    void spirit(int) {}
    void resolve_damage() {
        for (int k = 0; k < count; ++k) {
            auto h = impacts[k];
            auto& p = game.current.p[h.seat];
            auto& b = game.current.p[1-h.seat];
            const auto& c = game.config(h.seat);
            bool camille_ward = game.config(1-h.seat).champion == ChampionId::Camille;
            if (camille_ward) {
                b.incoming_physical += h.physical;
                b.incoming_magic += h.magic;
            }
            bool had_ward = b.shield_phys+b.shield_magic > 0;
            if (h.shatter && b.shield_phys+b.shield_magic+b.shield_all > 0) {
                game.emit({Effect::ShieldBreak,h.seat,b.pos,p.pos,0,0,0,0,true,false,b.shield_phys+b.shield_magic+b.shield_all});
                b.shield_phys = b.shield_magic = b.shield_all = b.shield_end = 0;
            }
            double absorbed = 0;
            auto soak = [&](double& shield,double& amount) {
                double used = std::min(shield,amount);
                shield -= used; amount -= used; absorbed += used;
            };
            soak(b.shield_phys,h.physical); soak(b.shield_magic,h.magic);
            soak(b.shield_all,h.physical); soak(b.shield_all,h.magic); soak(b.shield_all,h.pure);
            if (camille_ward && had_ward && b.shield_phys+b.shield_magic <= eps) {
                b.shield_phys = b.shield_magic = 0;
                if (b.shield_all <= eps) b.shield_end = 0;
                b.p_ready = t+game.config(1-h.seat).p_cd;
            }
            if (absorbed > eps)
                game.emit({Effect::ShieldAbsorb,h.seat,b.pos,p.pos,0,0,0,0,true,false,absorbed});
            if (h.pure > eps)
                game.emit({Effect::TrueDmg,h.seat,b.pos,p.pos,0,0,0,0,true,false,h.pure});
            if (h.attack)
                game.emit({h.passive ? Effect::Passive : Effect::Attack,h.seat,b.pos,p.pos,h.physical,h.magic});
            double total = h.physical+h.magic+h.pure;
            damage[1-h.seat] += total;
            if (p.mark_kind == MarkKind::ZedR && p.mark_end > t) p.mark_damage += h.raw_damage;
            double amp = c.champion == ChampionId::Aatrox && p.r_end > t ? c.r_heal : 0.;
            heal[h.seat] += (h.healing+(c.e_heal+h.drain)*total)*(1+amp);
        }
    }
};

#include "mage_kits.hpp"
#include "assassin_kits.hpp"

void Game::resolve_kit(int i, Combat& combat) {
    auto& p = current.p[i];
    auto& b = current.p[1-i];
    const auto& c = config(i);
    const auto& other = config(1-i);
    auto id = c.champion;
    double t = combat.t;
    double health = hp_max(i,p,t), enemy_health = hp_max(1-i,b,t);
    bool targetable = combat.targetable(1-i);
    Vec delta = b.pos-p.pos;
    double distance = delta.norm();
    auto skill_event = [&](const char* kind,bool connected,bool enhanced=false,int stage=0,Zone zone={}) {
        emit({Effect::SkillImpact,i,connected ? b.pos : p.pos,p.pos,0,0,0,stage,connected,enhanced,0,kind,zone});
    };
    auto impact_zone = [&](ZoneKind kind,double radius,double inner=0.,double angle=0.) {
        return Zone{kind,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*radius,radius,0,inner,angle};
    };
    auto speed = [&](double fraction,double seconds,bool decay) {
        p.speed_bonus = fraction; p.speed_start = t; p.speed_end = t+seconds; p.speed_decay = decay;
    };
    auto shot = [&](MissileKind kind,const Ability& spell,double raw,bool tracking = false) {
        Vec direction = tracking ? delta.unit() : p.cast_dir;
        Vec target = tracking ? b.pos : p.pos+direction*spell.range;
        return launch(i,{kind,p.pos,direction,p.pos,target,tracking ? spell.range*1.5 : spell.range,
            spell.speed,spell.radius,raw,0,false,false,false,tracking});
    };

    if (id == ChampionId::Darius && p.stacks) {
        if (t > p.stacks_end+eps) p.stacks = 0;
        else if (ready(p.stack_tick,t)) {
            p.stack_tick += 1.25;
            combat.hit(i,p.stacks*(c.p_damage+c.p_ad*bonus_ad(i,p,t))/4,0);
        }
    }
    if (p.q_window <= t && p.q_stage) { p.q_stage = 0; p.q_window = p.q_next = 0; }
    if (p.r_charges && p.r_end <= t) p.r_charges = 0;
    if (id != ChampionId::Syndra && p.w_charges && p.boost_end <= t) p.w_charges = 0;
    if (p.dash_skill == Hook && !p.dash) {
        p.dash_skill = OrdinaryDash;
        if ((p.pos-p.dash_goal).norm2() <= eps) p.e_window = p.wall_hang = t+1;
    }
    if (p.dash_skill == FirstSlice || p.dash_skill == SecondSlice || p.dash_skill == FurySlice || p.dash_skill == WallJump) {
        const auto& e = c.abilities[2];
        double radius = body(i,p,t)+body(1-i,b,t);
        bool connected = targetable && !p.dash_hit && segment_dist2({},combat.old[i]-combat.old[1-i],p.pos-b.pos) <= radius*radius;
        if (connected) {
            bool fury = p.dash_skill == FurySlice;
            bool wall = p.dash_skill == WallJump;
            double raw = fury ? e.empowered_damage+e.empowered_ad*bonus_ad(i,p,t)
                : e.damage+e.ad*ad(i,p,t)+e.bonus_ad*bonus_ad(i,p,t);
            combat.hit(i,raw,0);
            p.dash_hit = true;
            if (wall) {
                combat.control(i,Effect::Stun,e.duration); p.boost_end = t+5;
                p.dash = false;
            } else {
                if (p.dash_skill == FirstSlice) p.e_window = t+e.duration;
                if (!fury) empower_fury(p,t,10,health);
                else {
                    b.shred_armor = .25; b.shred_mr = 0.; b.shred_end = t+4;
                    emit({Effect::ArmorShred,i,b.pos,p.pos,0,0,0,2,true,false,.25,"renekton_e"});
                }
            }
            skill_event(wall ? "camille_hook" : "renekton_e",true,fury,p.dash_skill == FirstSlice ? 1 : 2);
        }
        if (!p.dash) p.dash_skill = OrdinaryDash;
    }
    if (p.dash_skill == HammerLeap && !p.dash) {
        p.dash_skill = OrdinaryDash;
        const auto& q = c.abilities[4];
        bool connected = targetable && distance <= q.radius+body(1-i,b,t);
        if (connected) {
            combat.hit(i,q.damage+q.ad*ad(i,p,t)+q.bonus_ad*bonus_ad(i,p,t),0);
            combat.slow(1-i,q.fraction,q.duration);
            ++stats[Q1_HIT];
        }
        skill_event("jayce_hammer_q",connected);
    }
    if (id == ChampionId::Ahri) {
        for (const auto& missile : current.projectiles[i]) {
            if (missile.kind == MissileKind::AhriW) {
                p.w_ready = std::max(p.w_ready,t+c.abilities[1].cooldown);
                break;
            }
        }
    }
    if (p.dash_skill == SpiritRush && !p.dash) {
        p.dash_skill = OrdinaryDash;
        const auto& r = c.abilities[3];
        if (targetable && is_enemy_visible(i,current,t) && distance <= r.radius) {
            auto bolt = r;
            bolt.range = r.radius; bolt.radius = 22;
            shot(MissileKind::AhriR,bolt,r.damage,true);
        }
    }
    if (p.aura_end > t && ready(p.aura_tick,t)) {
        bool storm = id == ChampionId::Renekton;
        const auto& aura = c.abilities[storm ? 3 : 5];
        p.aura_tick += .5;
        if (targetable && distance <= aura.radius+body(1-i,b,t)) combat.hit(i,0,aura.damage/2);
        if (storm) p.resource = std::min(c.resource_max,p.resource+2.5);
    }
    if (p.aa_windup > 0 && ready(p.aa_windup,t)) {
        p.aa_windup = 0;
        if (p.aa_boost_end <= t) p.aa_boost = Plain;
        bool uncancellable = uncancellable_windup(p);
        double range = this->range(i,p,b,t,t)+c.aa_leash;
        bool connected = targetable && is_enemy_visible(i,current,t) && (uncancellable || distance <= range);
        if (visual) visual->swings[i] = {p.face,b.pos,t,t+.32,p.aa_empowered,connected};
        if (!connected) {
            p.aa_ready = t;
        } else {
            double kit_magic = 0;
            if (mage_kit(id) && c.aa_missile_speed <= 0) mage_basic(i,combat,kit_magic);
            int boost = std::exchange(p.aa_boost,Plain);
            p.aa_boost_end = 0;
            double physical = ad(i,p,t), magic = kit_magic, pure = 0;
            if (assassin_kit(id)) assassin_basic(i,combat,boost,magic);
            bool shatter = false;
            if (id == ChampionId::Darius) {
                if (boost == HeavyStrike) {
                    physical *= 1+c.abilities[1].fraction;
                    combat.slow(1-i,.90,c.abilities[1].duration);
                }
                combat.bleed(i);
            }
            if (id == ChampionId::Renekton) {
                bool ravage = boost == FuryStrike || boost == ChargedFuryStrike;
                bool consume_fury = boost == FuryStrike && fury_ready(c,p);
                // A restored pre-upgrade empowered W already spent its Fury.
                shatter = boost == ChargedFuryStrike || consume_fury;
                if (consume_fury) p.resource -= 50;
                if (ravage) {
                    const auto& w = c.abilities[1];
                    physical = w.damage+w.ad*physical;
                    if (shatter) physical *= 1.5;
                    combat.control(i,Effect::Stun,w.duration*(shatter ? 2 : 1));
                    p.aa_self_lock = t+.325;
                    skill_event("renekton_w",true,shatter,shatter ? 3 : 2);
                }
                if (!shatter) empower_fury(p,t,ravage ? 10 : 5,health);
            }
            if (id == ChampionId::Camille) {
                if (ready(p.p_ready,t)) {
                    p.shield_phys = p.shield_magic = 0;
                    double shield = health*c.p_heal;
                    bool magic_primary = p.incoming_magic == p.incoming_physical
                        ? (other.champion == ChampionId::Ahri || other.champion == ChampionId::Akali
                            || other.champion == ChampionId::Hwei || other.champion == ChampionId::Syndra
                            || other.champion == ChampionId::Ekko)
                        : p.incoming_magic > p.incoming_physical;
                    if (magic_primary) p.shield_magic = shield;
                    else p.shield_phys = shield;
                    p.shield_end = t+2; p.p_ready = t+c.p_cd;
                    count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
                    skill_event("camille_shield",true);
                }
                if (boost == BladeFirst || boost == BladeSecond || boost == BladeTrue) {
                    const auto& q = c.abilities[0];
                    physical *= 1+q.ad*(boost == BladeTrue ? 2 : 1);
                    if (boost == BladeTrue) { pure = q.fraction*physical; physical -= pure; }
                    if (boost == BladeFirst) {
                        p.q_stage = 1; p.q_next = t+1.5; p.q_window = t+q.duration;
                        p.q_ready = t+q.cooldown; p.q2_lock = t+.25;
                    }
                    speed(q.move_speed,1,false);
                    ++stats[Q1_HIT+(boost == BladeFirst ? 0 : 1)];
                    skill_event("camille_q",true,boost == BladeTrue,boost == BladeFirst ? 1 : 2);
                }
                if (p.cage_end > t) magic += c.abilities[3].damage+c.abilities[3].fraction*b.hp;
            }
            if (id == ChampionId::Jayce) {
                if (p.form) p.resource = std::min(c.resource_max,p.resource+c.abilities[5].mana_on_hit);
                if (boost == HammerHit) magic += c.p_damage;
                if (!p.form && p.w_charges) { physical *= c.abilities[1].fraction; --p.w_charges; }
            }
            if (c.aa_missile_speed > 0 && !p.form) {
                const auto& attack = Ability{1,0,0,c.radius*4,13,c.aa_missile_speed};
                if (auto* launched = shot(MissileKind::RangedAA,attack,physical,true))
                    launched->sunders = boost == CannonSunder;
            } else if (boost == FuryStrike || shatter) {
                count_combat(i,AA_HIT,SEAT_AA_HIT);
                int strikes = shatter ? 3 : 2;
                for (int strike = 0; strike < strikes; ++strike)
                    combat.hit(i,physical/strikes,0,0,0,shatter && strike == 0,true);
            } else {
                count_combat(i,AA_HIT,SEAT_AA_HIT);
                combat.hit(i,physical,magic,pure,0,false,true);
            }
        }
    }
    if (mage_kit(id)) { resolve_mage(i,combat); return; }
    if (assassin_kit(id)) { resolve_assassin(i,combat); return; }
    if (p.cast == NOOP || !ready(p.cast_end,t)) return;
    int cmd = std::exchange(p.cast,NOOP);
    const auto& spell = ability(i,p,cmd);
    double raw = spell.damage+spell.ad*ad(i,p,t)+spell.bonus_ad*bonus_ad(i,p,t);
    double enemy_body = body(1-i,b,t);
    if (id == ChampionId::Darius) {
        if (cmd == Q) {
            bool hit = targetable && distance <= spell.range;
            bool outer = hit && distance >= spell.inner;
            if (hit) {
                combat.hit(i,raw*(outer ? 1 : .35),0,0,outer ? spell.fraction*(health-p.hp) : 0);
                ++stats[Q1_HIT];
                if (outer) { ++stats[Q1_SWEET]; combat.bleed(i); }
            }
            skill_event("darius_q",hit,outer,0,impact_zone(ZoneKind::DariusQ,spell.range,spell.inner));
        } else if (cmd == E) {
            bool hit = targetable && in_cone(delta,p.cast_dir,spell,enemy_body);
            if (hit) {
                combat.pulled[1-i] = true; combat.pull_speed[1-i] = 1500;
                combat.anchors[1-i] = clamp(1-i,p.pos+delta.unit()*155);
                combat.airborne[1-i] = t+spell.duration;
                combat.slow(1-i,.40,1);
            }
            skill_event("darius_e",hit,false,0,impact_zone(ZoneKind::DariusE,spell.range,0,spell.angle));
        } else if (cmd == R && targetable) {
            combat.hit(i,0,0,raw*(1+.2*p.stacks));
            combat.bleed(i);
            skill_event("darius_r",true);
        }
    } else if (id == ChampionId::Renekton && cmd == Q) {
        double radius = renekton_q_radius(c,p,t);
        bool hit = targetable && distance <= radius+enemy_body;
        if (hit) {
            double bonus = bonus_ad(i,p,t);
            double damage = p.cast_empowered ? spell.empowered_damage+spell.empowered_ad*bonus : raw;
            double heal = (spell.damage*spell.fraction+.17*bonus)*(p.cast_empowered ? 3 : 1);
            combat.hit(i,damage,0,0,std::min(health-p.hp,heal));
            if (!p.cast_empowered) empower_fury(p,t,10,health);
            ++stats[Q1_HIT];
        }
        skill_event("renekton_q",hit,p.cast_empowered,0,impact_zone(ZoneKind::RenektonQ,radius));
    } else if (id == ChampionId::Camille && cmd == W) {
        bool hit = targetable && in_cone(delta,p.cast_dir,spell,enemy_body), outer = hit && distance >= spell.inner;
        if (hit) {
            double bonus = outer ? enemy_health*spell.fraction : 0;
            combat.hit(i,raw+bonus,0,0,0,false,false,false,bonus > 0 ? bonus/(raw+bonus) : 0.);
            if (outer) combat.slow(1-i,.80,spell.duration,true);
        }
        skill_event("camille_w",hit,outer,0,impact_zone(ZoneKind::CamilleW,spell.range,spell.inner,spell.angle));
    } else if (id == ChampionId::Ahri) {
        if (cmd == Q) shot(MissileKind::AhriQ,spell,raw);
        if (cmd == E) shot(MissileKind::AhriE,spell,raw);
        if (cmd == W) {
            speed(spell.fraction,2.,true);
            for (int k = 0; k < 3; ++k) {
                Vec direction = bearing(k*tau/3);
                if (auto* spirit = launch(i,{MissileKind::AhriW,p.pos+direction*150,direction,p.pos,b.pos,
                    std::max(spell.range,spell.bonus_range)*1.5,spell.speed*(1-.18*k),spell.radius,
                    k ? raw*spell.repeat_damage : raw})) {
                    spirit->activate = t+.25;
                    spirit->expires = t+spell.duration;
                    spirit->origin_t = t;
                }
            }
            skill_event("ahri_w",targetable && distance <= fox_fire_range(spell,p,t));
        }
    } else if (id == ChampionId::Jayce) {
        if (!p.form && cmd == Q) shot(MissileKind::JayceQ,spell,raw);
        if (cmd == W && !p.form) {
            p.w_charges = 3; p.boost_end = t+spell.duration; p.aa_ready = t;
        }
        if (cmd == W && p.form) {
            p.aura_end = t+spell.duration; p.aura_tick = t+.5;
        }
        if (cmd == E && p.form && targetable) {
            combat.hit(i,0,spell.damage+spell.bonus_ad*bonus_ad(i,p,t)+enemy_health*spell.fraction);
            combat.control(i,Effect::Knockback,spell.duration);
            combat.pulled[1-i] = true; combat.pull_speed[1-i] = spell.knockback/spell.duration;
            combat.anchors[1-i] = clamp(1-i,b.pos+delta.unit()*spell.knockback);
            p.q_ready = std::max(p.q_ready,t+.4);
            p.alt_ready[0] = std::max(p.alt_ready[0],t+.4);
            skill_event("jayce_hammer_e",true);
        }
    }
}

void Game::resolve_projectiles(int i, Combat& combat) {
    auto& p = current.p[i];
    auto& b = current.p[1-i];
    const auto& kit = config(i);
    if (mage_kit(kit.champion)) resolve_mage_projectiles(i,combat);
    if (assassin_kit(kit.champion)) resolve_assassin_projectiles(i,combat);
    double t = combat.t;
    double enemy_body = body(1-i,b,t);
    for (auto& shot : current.projectiles[i]) {
        MissileKind kind = shot.kind;
        if (kind == MissileKind::None || kind >= MissileKind::AkaliE) continue;
        if (shot.expires > 0 && shot.expires <= t) { shot = {}; continue; }
        if (kind == MissileKind::AhriW && !shot.tracking) {
            Vec rotation = bearing(c.dt()*2.65);
            shot.dir = shot.dir*rotation.x+shot.dir.left()*rotation.y;
            shot.pos = p.pos+shot.dir*150;
            shot.to = b.pos;
            const auto& w = kit.abilities[1];
            bool prioritized = p.extra_end > t;
            bool armed = prioritized ? ready(shot.activate,t) : ready(shot.origin_t+.40,t);
            double acquire_range = prioritized ? std::max(w.range,w.bonus_range) : w.range;
            if (!armed || !combat.targetable(1-i) || !is_enemy_visible(i,current,t) ||
                (b.pos-p.pos).norm() > acquire_range)
                continue;
            shot.tracking = true;
            shot.from = shot.pos;
        }
        if (kind == MissileKind::AhriQ && shot.returning)
            shot.speed = std::min(2600.,shot.speed+1900.*c.dt());
        double step = std::min(shot.left,shot.speed*c.dt());
        if (shot.tracking || shot.returning) {
            shot.to = shot.returning ? p.pos : b.pos;
            Vec delta = shot.to-shot.pos;
            if (delta.norm2() > eps) shot.dir = delta.unit();
            step = std::min(step,delta.norm());
        }
        Vec next = shot.pos+shot.dir*step;
        if (kind == MissileKind::JayceQ && !shot.accelerated && p.gate_end > t &&
            crosses_gate(shot.pos,next,p.gate_pos,p.gate_dir,kit.abilities[2].radius)) {
            shot.accelerated = true;
            shot.left = 1600-(shot.pos-shot.from).norm();
            shot.speed = kit.abilities[0].empowered_speed;
            shot.damage *= 1.4;
            shot.radius = kit.abilities[0].empowered_radius;
            shot.to = shot.from+shot.dir*1600;
        }
        // Relative sweep prevents a crossing target from bypassing a projectile between frames.
        double projectile_radius = (kind == MissileKind::JayceQ ? kit.abilities[0].line_width : shot.radius)+enemy_body;
        bool collision = segment_dist2({},shot.pos-combat.old[1-i],next-b.pos) <= projectile_radius*projectile_radius;
        bool hit = collision && combat.targetable(1-i);
        shot.pos = next;
        shot.left -= step;
        if (kind == MissileKind::AhriQ) {
            if (hit && !shot.hit) {
                combat.hit(i,0,shot.returning ? 0 : shot.damage,shot.returning ? shot.damage : 0);
                combat.spirit(i);
                ++stats[Q1_HIT];
                shot.hit = true;
                emit({Effect::ProjectileImpact,i,b.pos,shot.from,0,0,0,shot.returning ? 2 : 1,true,shot.returning,
                    shot.damage,"ahri_q"});
            }
            if (shot.returning && ((p.pos-next).norm2() <= 16*16 || shot.left <= eps)) shot = {};
            else if (!shot.returning && shot.left <= eps) {
                shot.returning = true; shot.hit = false; shot.left = 4*c.radius;
                shot.to = p.pos; shot.dir = (p.pos-next).unit(); shot.speed = 60.;
            }
            continue;
        }
        bool expire = shot.left <= eps || (shot.tracking && (shot.to-next).norm2() <= eps);
        if (kind == MissileKind::JayceQ && (hit || expire)) {
            hit = combat.targetable(1-i) && (b.pos-next).norm2() <= (shot.radius+enemy_body)*(shot.radius+enemy_body);
            if (hit) { combat.hit(i,shot.damage,0); ++stats[Q1_HIT]; }
            emit({Effect::ProjectileImpact,i,next,shot.from,0,0,0,0,hit,shot.accelerated,shot.radius,"jayce_q"});
            shot = {};
        } else if (hit) {
            bool attack = kind == MissileKind::RangedAA;
            if (attack) {
                if (mage_kit(kit.champion)) mage_basic(i,combat,shot.magic);
                combat.hit(i,shot.damage,shot.magic,0,0,false,true);
                count_combat(i,AA_HIT,SEAT_AA_HIT);
                if (kit.champion == ChampionId::Ahri) p.extra_end = t+3;
                if (shot.sunders) { b.shred_end = t+5; b.shred_armor = b.shred_mr = kit.abilities[3].fraction; }
            } else {
                combat.hit(i,0,shot.damage);
                combat.spirit(i);
                if (kind == MissileKind::AhriE) {
                    combat.control(i,Effect::Charm,kit.abilities[2].duration);
                    p.extra_end = t+3;
                }
            }
            emit({Effect::ProjectileImpact,i,b.pos,shot.from,0,0,0,0,true,false,shot.radius,
                missile_names[static_cast<int>(kind)]});
            shot = {};
        } else if (expire) shot = {};
    }
}

std::array<Zone,zone_slots> Game::zones(const Frame& frame, int i, double t) const {
    const auto& p = frame.p[i];
    const auto& c = config(i);
    std::array<Zone,zone_slots> result{};
    int slot = 0;
    auto add = [&](Zone z) { if (slot < zone_slots) result[slot++] = z; };
    auto cast_zone = [&](ZoneKind kind,int cmd) {
        if (p.cast != cmd) return;
        const auto& spell = c.abilities[cmd-Q];
        add({kind,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*spell.range,spell.range,rem(p.cast_end,t),spell.inner,spell.angle});
    };
    switch (c.champion) {
        case ChampionId::Aatrox: {
            const auto& w = frame.tether[i];
            if (w.end > t) add({ZoneKind::AatroxTether,w.anchor,w.dir,w.anchor,w.anchor+w.dir*c.w_front,c.w_front,rem(w.end,t)});
            break;
        }
        case ChampionId::Darius:
            cast_zone(ZoneKind::DariusQ,Q);
            cast_zone(ZoneKind::DariusE,E);
            break;
        case ChampionId::Camille:
            cast_zone(ZoneKind::CamilleW,W);
            if (p.cage_end > t)
                add({ZoneKind::CamilleCage,p.cage_center,{},p.cage_center,p.cage_center,c.abilities[3].radius,rem(p.cage_end,t)});
            if ((p.dash_skill == Hook && p.dash) || p.wall_hang > t)
                add({ZoneKind::CamilleHook,p.pos,(p.hook_point-p.pos).unit(),p.pos,p.hook_point,0,
                    p.dash ? .1 : rem(p.wall_hang,t)});
            break;
        case ChampionId::Renekton:
            if (p.cast == Q) {
                double radius = renekton_q_radius(c,p,t);
                add({ZoneKind::RenektonQ,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*radius,radius,rem(p.cast_end,t)});
            }
            if (p.aura_end > t) add({ZoneKind::RenektonStorm,p.pos,p.face,p.pos,p.pos,c.abilities[3].radius,rem(p.aura_end,t)});
            break;
        case ChampionId::Jayce:
            if (p.gate_end > t) {
                double width = c.abilities[2].radius;
                Vec side = p.gate_dir.left()*width;
                add({ZoneKind::JayceGate,p.gate_pos,p.gate_dir,p.gate_pos-side,p.gate_pos+side,width,rem(p.gate_end,t)});
            }
            if (p.aura_end > t) add({ZoneKind::JayceField,p.pos,p.face,p.pos,p.pos,c.abilities[5].radius,rem(p.aura_end,t)});
            break;
        case ChampionId::Akali:
            cast_zone(ZoneKind::AkaliQ,Q);
            break;
        case ChampionId::Syndra:
            cast_zone(ZoneKind::SyndraE,E);
            break;
        case ChampionId::Irelia:
            if (p.cast == W) {
                const auto& spell = c.abilities[1];
                add({ZoneKind::IreliaW,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*spell.range,spell.radius,rem(p.cast_end,t)});
            }
            break;
        default:
            break;
    }
    return result;
}

void Game::tick() {
    ++clock.tick;
    double t = now(), before = t-c.dt();
    std::array<Vec,2> old{current.p[0].pos,current.p[1].pos};
    const std::array<bool,2> seen_before{c.enable_bushes && is_enemy_visible(0,current,before),
                                         c.enable_bushes && is_enemy_visible(1,current,before)};
    Combat combat{*this,t,old};
    std::array<bool,2> target_dash_arrival{};
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        auto& b = current.p[1-i];
        const auto& kit = config(i);
        if (p.shield_end > 0 && p.shield_end <= t) {
            if (kit.champion == ChampionId::Camille && (p.shield_phys > 0 || p.shield_magic > 0))
                p.p_ready = t+kit.p_cd;
            p.shield_phys = p.shield_magic = p.shield_all = p.shield_end = 0;
        }
        if (kit.champion == ChampionId::Irelia && p.channel > t && p.stacks_end > t)
            p.stacks_end += c.dt();
        if (kit.resource_type == Resource::Mana)
            p.resource = std::min(kit.resource_max,p.resource+kit.resource_regen*c.dt()/5);
        if (kit.resource_type == Resource::Energy)
            p.resource = std::min(kit.resource_max,p.resource+kit.resource_regen*c.dt());
        if (kit.resource_type == Resource::Fury && p.last_combat+12 < t && p.r_end <= t)
            p.resource = std::max(0.,p.resource-kit.resource_regen*c.dt());
        if (p.pull) {
            Vec d = p.pull_goal-p.pos;
            double step = p.pull_speed*c.dt();
            if (p.pull_speed <= 0.) step = d.norm();
            p.pull = d.norm2() > (step+eps)*(step+eps);
            p.pos = p.pull ? p.pos+d.unit()*step : p.pull_goal;
        } else if (p.fear > before && p.root <= before) {
            p.dash = false;
            p.dash_skill = OrdinaryDash;
            p.face = (p.pos-old[1-i]).unit();
            p.pos = clamp(i,p.pos+p.face*(.60*ms(i,p,before)*c.dt()));
        } else if (p.charm > before && p.root <= before) {
            p.dash = false;
            p.dash_skill = OrdinaryDash;
            Vec d = old[1-i]-p.pos;
            double step = .35*ms(i,p,before)*c.dt();
            if (d.norm2() > eps) p.face = d.unit();
            p.pos = clamp(i,p.pos+p.face*std::min(step,d.norm()));
        } else if (locked(p,before) || p.root > before || p.channel > before) {
            p.dash = false;
            p.dash_skill = OrdinaryDash;
        } else if (p.dash) {
            if (p.dash_skill == TargetedDash) {
                bool irelia_q = kit.champion == ChampionId::Irelia;
                Vec direction = old[1-i]-p.pos;
                if (irelia_q) {
                    if (direction.norm2() > eps && direction.dot(p.cast_dir) > 0) p.cast_dir = direction.unit();
                    p.dash_goal = p.trail_to = clamp(i,old[1-i]+p.cast_dir*100.);
                } else {
                    double separation = kit.pathing+config(1-i).pathing;
                    double travel = std::max(0.,direction.norm()-separation);
                    p.dash_goal = p.trail_to = clamp(i,p.pos+direction.unit()*travel);
                }
            }
            Vec d = p.dash_goal-p.pos;
            double step = (new_kit(kit) ? p.dash_speed : kit.e_speed)*c.dt();
            p.dash = d.norm2() > (step+eps)*(step+eps);
            p.pos = p.dash ? p.pos+d.unit()*step : p.dash_goal;
            if (p.dash_skill == TargetedDash && !p.dash) target_dash_arrival[i] = true;
        } else if ((p.cast == NOOP || (!new_kit(kit) && p.cast == R) || mobile_cast(kit,p)) &&
                   p.aa_windup == 0 && p.motion != NOOP && p.wall_hang <= before) {
            bool seen = c.enable_bushes ? seen_before[i] : is_enemy_visible(i,current,before);
            if (c.enable_bushes && !seen && p.motion == CHASE) p.motion = NOOP;
            Vec target = p.motion == CHASE ? (seen ? old[1-i] : b.seen_pos) : p.goal;
            Vec d = target-p.pos;
            double step = ms(i,p,before)*c.dt();
            bool seeks_attack = p.motion == CHASE || p.motion == ATTACK_MOVE;
            if (seeks_attack && seen && ready(b.untargetable,before) && (old[1-i]-p.pos).norm() <= range(i,p,b,before,before)) {
                if (p.cast == NOOP && ready(p.aa_ready,before)) start_attack(i,before,c.enable_bushes ? old[1-i] : b.pos);
            } else {
                if (p.motion == NOOP) d = {};
                if (p.motion == MOVE) d = p.move*step;
                if (d.norm2() > eps) p.face = d.unit();
                p.pos = clamp(i,p.pos+(d.norm2() > step*step ? p.face*step : d));
            }
        }
        if (!p.gate_used && p.gate_end > t && crosses_gate(old[i],p.pos,p.gate_pos,p.gate_dir,kit.abilities[2].radius)) {
            p.gate_used = true; p.speed_start = t; p.speed_end = t+3;
            p.speed_bonus = kit.abilities[2].fraction; p.speed_decay = true;
        }
    }
    // Spend any remaining movement on the target's new position before confirming arrival.
    const std::array<Vec,2> moved{current.p[0].pos,current.p[1].pos};
    for (int i = 0; i < 2; ++i) if (target_dash_arrival[i]) {
        auto& p = current.p[i];
        bool irelia_q = config(i).champion == ChampionId::Irelia;
        double reach = config(i).pathing+config(1-i).pathing;
        Vec direction = moved[1-i]-old[i];
        if (irelia_q) {
            if (direction.norm2() > eps && direction.dot(p.cast_dir) > 0) p.cast_dir = direction.unit();
            Vec dest = clamp(i,moved[1-i]+p.cast_dir*100.);
            Vec d = dest-old[i];
            double step = p.dash_speed*c.dt();
            p.dash_goal = p.trail_to = dest;
            p.pos = clamp(i,old[i]+d.unit()*std::min(d.norm(),step));
        } else {
            double travel = std::max(0.,direction.norm()-reach);
            double step = p.dash_speed*c.dt();
            p.dash_goal = p.trail_to = clamp(i,old[i]+direction.unit()*travel);
            p.pos = clamp(i,old[i]+direction.unit()*std::min(travel,step));
        }
    }
    for (int i = 0; i < 2; ++i) if (target_dash_arrival[i]) {
        auto& p = current.p[i];
        const auto& b = current.p[1-i];
        double reach = config(i).pathing+config(1-i).pathing+eps;
        p.dash_hit = config(i).champion == ChampionId::Irelia || (p.pos-b.pos).norm2() <= reach*reach;
        p.dash = !p.dash_hit;
    }
    auto& a = current.p[0];
    auto& b = current.p[1];
    conceal(0,t);
    conceal(1,t);
    Vec separation = b.pos-a.pos;
    bool phased = (!new_kit(config(0)) && a.r_end > t) || (!new_kit(config(1)) && b.r_end > t)
        || (config(0).champion == ChampionId::Darius && a.cast == Q)
        || (config(1).champion == ChampionId::Darius && b.cast == Q)
        || (config(0).champion == ChampionId::Camille && a.cast == W)
        || (config(1).champion == ChampionId::Camille && b.cast == W)
        || a.dash || b.dash || target_dash_arrival[0] || target_dash_arrival[1]
        || a.untargetable > t || b.untargetable > t || a.wall_hang > t || b.wall_hang > t
        || !is_enemy_visible(1,current,t) || !is_enemy_visible(0,current,t);
    // Aatrox mirror retains its existing collision behavior even during an E dash.
    if (!new_kit(config(0)) && !new_kit(config(1))) phased = a.r_end > t || b.r_end > t;
    double separation_limit = config(0).pathing+config(1).pathing;
    if (!phased && separation.norm2() < separation_limit*separation_limit) {
        Vec diff = (separation.norm2() > eps ? separation.unit() : a.face)*((separation_limit-separation.norm())/2);
        a.pos = clamp(0,a.pos-diff);
        b.pos = clamp(1,b.pos+diff);
    }

    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        auto& b = current.p[1-i];
        const auto& kit = config(i);
        if (p.cast != R || !ready(p.cast_end,t)) continue;
        if (kit.champion == ChampionId::Aatrox || kit.champion == ChampionId::Renekton) {
            p.r_start = t;
            p.r_end = t+kit.r_duration;
            p.cast = NOOP;
            emit({Effect::Ultimate,i,p.pos});
            if (kit.champion == ChampionId::Renekton) {
                p.hp += 300;
                p.resource = std::min(kit.resource_max,p.resource+20);
                p.aura_end = p.r_end; p.aura_tick = t+.5;
                p.pos = clamp(i,p.pos);
            }
        } else if (kit.champion == ChampionId::Camille) {
            p.cast = NOOP;
            if (combat.targetable(1-i)) {
                Vec direction = (b.pos-p.pos).unit();
                p.pos = clamp(i,b.pos-direction*130);
                p.cage_center = b.pos; p.cage_end = t+kit.abilities[3].duration;
                emit({Effect::Ultimate,i,p.pos});
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        double apothem = config(i).abilities[3].radius*std::cos(tau/12);
        if (p.cage_end > t && hex_projection(p.pos-p.cage_center) > apothem+eps) p.cage_end = 0;
    }
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        p.caged_end = current.p[1-i].cage_end;
        if (p.caged_end > t || config(i).champion == ChampionId::Renekton) p.pos = clamp(i,p.pos);
        p.velocity = (p.pos-old[i])*c.hz;
    }
    for (int i = 0; i < 2; ++i) {
        auto& fighter = current.p[i];
        if (c.enable_bushes && !is_enemy_visible(i,current,t)) {
            if (fighter.aa_windup > 0) {
                fighter.aa_windup = 0;
                fighter.aa_ready = t;
            }
            if (fighter.motion == CHASE) fighter.motion = NOOP;
        }
        if (new_kit(config(i))) {
            resolve_projectiles(i,combat);
            resolve_kit(i,combat);
            continue;
        }
        auto& p = current.p[i];
        auto& other = current.p[1-i];
        const auto& c = config(i);
        const auto& enemy = config(1-i);
        auto hit = [&](double physical, double magic, double passive_heal, bool sweet) {
            combat.hit(i,physical,magic,0,passive_heal);
            p.p_ready = std::max(t,p.p_ready-(sweet ? c.p_sweet : c.p_reduce));
        };
        auto& missile = current.missile[i];
        auto& tether = current.tether[i];
        if (p.cast == Q && ready(p.cast_end,t)) {
            Vec d = other.pos-p.pos;
            int stage = p.q_stage;
            int q_result = combat.targetable(1-i) ? q_hit(c,stage,{d.dot(p.cast_dir),p.cast_dir.cross(d)},body(1-i,other,t)) : 0;
            bool sweet = q_result == 2;
            double raw = (c.q_damage+c.q_ad*ad(i,p,t))*(1+c.q_ramp*stage)*(1+(sweet ? c.q_sweet : 0));
            if (q_result) {
                hit(raw,0,0,sweet);
                ++stats[Q1_HIT+stage];
                if (sweet) {
                    ++stats[Q1_SWEET+stage];
                    combat.airborne[1-i] = t+c.q_air;
                }
            }
            if (visual) {
                double center = stage == 0 ? c.q1_length/2 : stage == 1 ? (c.q2_front-c.q2_back)/2 : c.q3_offset;
                Vec impact = q_result ? other.pos : p.pos+p.cast_dir*center;
                visual->events.push_back({Effect::QImpact,i,impact,{},q_result ? raw*mit(enemy.armor) : 0,
                                          0,0,stage+1,q_result != 0,sweet});
            }
            p.impact_pos = p.pos;
            p.impact_dir = p.cast_dir;
            p.impact_stage = stage+1;
            p.impact_end = t+.15;
            p.cast = NOOP;
            if (++p.q_stage == 3) {
                p.q_stage = 0;
                p.q_window = 0;
                p.q_ready = t+c.q_cd;
            }
        }
        if (p.cast != Q && p.q_stage && ready(p.q_window,t)) {
            p.q_ready = p.q_window+c.q_cd;
            p.q_window = 0;
            p.q_stage = 0;
        }
        if (p.aa_windup > 0 && ready(p.aa_windup,t)) {
            p.aa_windup = 0;
            double r = c.aa_range + (p.aa_empowered ? c.p_range : 0) + c.aa_leash
                + (c.body == enemy.body ? c.body*((p.r_end > t ? c.r_size : 1.)+(other.r_end > t ? enemy.r_size : 1.)) : body(i,p,t)+body(1-i,other,t));
            bool connected = combat.targetable(1-i) && is_enemy_visible(i,current,t) && (other.pos-p.pos).norm2() <= r*r;
            if (visual) visual->swings[i] = {p.face,other.pos,t,t+.32,p.aa_empowered,connected};
            if (!connected) {
                p.aa_ready = t;
            } else {
                double magic = p.aa_empowered ? c.p_damage*hp_max(1-i,other,t) : 0.;
                if (p.aa_empowered) {
                    p.p_ready = t+c.p_cd;
                    count_combat(i,PASSIVE_HIT,SEAT_PASSIVE_HIT);
                }
                count_combat(i,AA_HIT,SEAT_AA_HIT);
                double physical = ad(i,p,t), passive_heal = magic*mit(enemy.mr)*c.p_heal;
                hit(physical,magic,passive_heal,false);
                if (visual) visual->events.push_back({p.aa_empowered ? Effect::Passive : Effect::Attack,i,other.pos,p.pos,
                    physical*mit(enemy.armor),magic*mit(enemy.mr),passive_heal*(1+(p.r_end > t ? c.r_heal : 0))});
            }
        }
        double w_damage = c.w_damage+c.w_ad*ad(i,p,t);
        if (tether.end > 0) {
            Vec d = other.pos-tether.anchor;
            double x = d.dot(tether.dir), y = tether.dir.cross(d);
            if (!combat.targetable(1-i) || !intersects({x,y},tether_shape(c),0.)) {
                tether.end = 0;
                ++stats[W_ESCAPE];
                if (visual) visual->events.push_back({Effect::WEscape,i,other.pos,tether.anchor});
            } else if (ready(tether.end,t)) {
                tether.end = 0;
                combat.pulled[1-i] = true;
                combat.pull_speed[1-i] = c.w_pull;
                combat.anchors[1-i] = tether.anchor;
                hit(w_damage,0,0,false);
                ++stats[W_PULL];
                if (visual) visual->events.push_back({Effect::WPull,i,other.pos,tether.anchor,w_damage*mit(enemy.armor)});
            }
        }
        if (missile.left > 0) {
            double step = std::min(missile.left,c.w_speed*c.dt());
            Vec next = missile.pos+missile.dir*step;
            // Relative sweep accounts for a moving target within the same tick.
            double radius = c.w_width+body(1-i,other,t);
            if (combat.targetable(1-i) && segment_dist2({},missile.pos-old[1-i],next-other.pos) <= radius*radius) {
                hit(w_damage,0,0,false);
                missile.left = 0;
                combat.slow(1-i,c.w_slow,c.w_tether);
                tether = {other.pos,missile.dir,t+c.w_tether};
                ++stats[W_HIT];
                if (visual) visual->events.push_back({Effect::WHit,i,other.pos,p.pos,w_damage*mit(enemy.armor)});
            } else {
                missile.pos = next;
                missile.left -= step;
            }
        }
        if (p.cast == W && ready(p.cast_end,t)) {
            missile = {p.pos,p.cast_dir,c.w_range};
            p.cast = NOOP;
        }
    }
    combat.resolve_damage();
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        const auto& kit = config(i);
        bool crowd_control = combat.airborne[i] > 0 || combat.stun[i] > 0 || combat.charm[i] > 0 || combat.knockback[i] > 0 || combat.fear[i] > 0;
        if (combat.pulled[i] && p.channel <= t) {
            p.pull_goal = combat.anchors[i];
            p.pull = (p.pull_goal-p.pos).norm2() > eps;
            p.pull_speed = combat.pull_speed[i];
            if (combat.airborne[i] == 0 && combat.knockback[i] == 0) {
                const auto& enemy = config(1-i);
                p.pull_lock = t+enemy.w_lock;
            }
        }
        if ((crowd_control || combat.pulled[i]) && p.channel <= t) {
            p.cc = std::max(p.cc,combat.airborne[i]);
            p.stun = std::max(p.stun,combat.stun[i]);
            p.charm = std::max(p.charm,combat.charm[i]);
            p.knockback = std::max(p.knockback,combat.knockback[i]);
            p.fear = std::max(p.fear,combat.fear[i]);
            p.dash = false;
            p.dash_skill = OrdinaryDash;
            p.wall_hang = p.e_window = 0;
            if (p.aa_windup > 0 && !uncancellable_windup(p)) {
                p.aa_ready = t;
                p.aa_windup = 0;
            }
        }
        if (combat.root[i] > t && p.channel <= t) {
            p.root = std::max(p.root,combat.root[i]);
            p.dash = false;
            p.dash_skill = OrdinaryDash;
        }
        // Cross-seat damage is simultaneous. Healing cannot revive a lethal hit.
        p.damage_taken += std::min(std::max(0.,p.hp),combat.damage[i]);
        p.hp -= combat.damage[i];
        if (p.hp > 0) {
            double max_hp = hp_max(i,p,t);
            double effective = std::min(max_hp-p.hp,combat.heal[i]);
            if (effective > eps) emit({Effect::Heal,i,p.pos,{},0,0,effective});
            p.hp = std::min(max_hp,p.hp+combat.heal[i]+kit.hp5*c.dt()/5);
        }
        conceal(i,t);
        if (!c.enable_bushes && is_enemy_visible(1-i,current,t)) p.seen_pos = p.pos;
        if (kit.champion == ChampionId::Ekko) {
            recent_trail[i][clock.tick%(rewind_ticks+1)] = {p.pos,p.hp,p.damage_taken};
            const auto echo = four_seconds_ago(i);
            p.echo_pos = echo.pos;
            p.echo_heal = std::max(0.,p.damage_taken-echo.damage);
        }
    }
    double distance = (b.pos-a.pos).norm();
    double& sample = distances[(clock.tick-1)%distances.size()];
    clock.tail_sum += distance-sample;
    sample = distance;
    clock.dist_sum += distance;
    clock.kill = a.hp <= 0 || b.hp <= 0;
    clock.done = clock.kill || ready(c.limit,t);
    if (clock.done) {
        double h0 = std::max(0.,a.hp), h1 = std::max(0.,b.hp);
        double max0 = hp_max(0,a,t), max1 = hp_max(1,b,t);
        if (max0 != max1) { h0 /= max0; h1 /= max1; }
        clock.score = h0 == h1 ? .5 : h0 > h1 ? 1. : 0.;
    }
    history[clock.tick%history.size()] = current;
    if (c.enable_bushes) update_bush_memory();
}

namespace {
template<std::size_t N, typename... T>
void write_features(float* out, T... values) {
    static_assert(sizeof...(values) == N);
    ((*out++ = float(values == 0 ? 0 : values)), ...);
}
struct ObservedEntity {
    int family, kind, owner;
    Vec pos, dir, to;
    double radius, inner, angle, left, activate, distance, stage;
    bool returning = false, accelerated = false;
};
}

void Game::observe(int i, bool mirror, Observation out) const {
    const bool privileged = out.privileged_feat != nullptr;
    const auto& past = privileged ? current : delayed();
    const auto& p = current.p[i];
    const auto& b = past.p[1-i];
    const auto& live_enemy = current.p[1-i];
    double t = now(), delayed_time = history_now(), old = privileged ? t : delayed_time;
    double sign = mirror ? -1. : 1.;
    bool live_seen = is_enemy_visible(i,current,t);
    bool actor_seen = live_seen && is_enemy_visible(i,delayed(),delayed_time);
    bool enemy_seen = privileged || actor_seen;
    Vec known = known_position(1-i);
    Vec actor_x = delayed_axis(i);
    Vec delta = (privileged ? b.pos : known)-p.pos;
    Vec x = privileged && delta.norm2() > eps ? delta.unit() : privileged ? p.face : actor_x;
    auto project = [&](Vec v, double scale = 1.) { return Vec{x.dot(v)/scale,x.cross(v)*sign/scale}; };
    Vec center = project(p.pos*-1,c.radius);
    Vec movement = project(p.motion == MOVE ? p.move : Vec{});
    Vec goal = project(p.motion == STOP || p.motion == ATTACK_MOVE ? p.goal-p.pos : Vec{},c.radius);
    Vec last = p.last_dir >= 0 ? bearing(tau*p.last_dir/num_dirs) : Vec{};
    double last_dist = p.last_dist >= 0 ? double(p.last_dist)/(num_dists-1) : 0.;
    double own_range = enemy_seen ? range(i,p,b,t,old)
        : attack_range(i,p,t)+body(i,p,t)+config(1-i).body;
    write_features<global_fields.size()>(out.global_feat,
        delta.norm()/c.radius,p.face.cross(x)*sign,p.face.dot(x),center.x,center.y,
        (c.radius-config(i).body-p.pos.norm())/c.radius,rem(c.limit,t)/c.limit,t-old,
        own_range/c.radius,enemy_seen ? range(1-i,b,p,old,t)/c.radius : 0.,
        movement.x,movement.y,goal.x,goal.y,p.aa_empowered && p.aa_windup > t,last.x,last.y*sign,last_dist);
    if (c.enable_bushes) {
        const auto bushes = lane_bushes(c.radius);
        Vec first = project(bushes[0].center-p.pos,c.radius), second = project(bushes[1].center-p.pos,c.radius);
        // Unlabelled terrain must have the same order after seat rotation or mirror augmentation.
        if (std::tie(first.x,first.y) > std::tie(second.x,second.y)) std::swap(first,second);
        Vec seen = last_seen_tick[i] < 0 ? Vec{} : project(current.p[1-i].seen_pos,c.radius);
        double age = last_seen_tick[i] < 0 ? 1. : std::min(1.,(clock.tick-last_seen_tick[i])/(c.hz*c.limit));
        write_features<vision_fields.size()>(out.global_feat+global_fields.size(),
            live_seen,seen.x,seen.y,age,bush_at(p.pos)>=0,first.x,first.y,second.x,second.y,bushes[0].radius/c.radius);
    }
    out.global_cats[0] = p.last_cmd;

    auto fighter = [&](int side, const Fighter& f, double time, bool seen) {
        int seat = side ? 1-i : i;
        const auto& kit = config(seat);
        auto* feat = out.fighter_feat+side*fighter_fields.size();
        auto* cats = out.fighter_cats+side*fighter_categories.size();
        double max_hp = hp_max(seat,f,time);
        cats[0] = int(kit.champion);
        cats[1] = int(kit.resource_type);
        if (!seen) {
            std::fill_n(feat,fighter_fields.size(),0.f);
            std::fill(cats+2,cats+fighter_categories.size(),0);
            if (!c.enable_bushes) feat[0] = float(f.hp/max_hp);
            return;
        }
        cats[2] = f.cast;
        cats[3] = f.q_stage;
        cats[4] = f.form;
        cats[5] = f.hwei_book;
        cats[6] = f.mark_end > time ? int(f.mark_kind) : 0;
        cats[7] = side || c.enable_bushes || is_enemy_visible(1-seat,current,time);
        Vec vel = project(f.velocity,kit.speed), face = project(f.face);
        Vec aim = project(f.cast ? f.cast_dir : Vec{});
        Vec dash = project(f.dash ? f.dash_goal-f.pos : Vec{},c.radius);
        Vec pull = project(f.pull ? f.pull_goal-f.pos : Vec{},c.radius);
        bool ekko = kit.champion == ChampionId::Ekko;
        Vec echo = project(ekko ? f.echo_pos-p.pos : Vec{},c.radius);
        double left = rem(f.cast_end,time);
        double max_stacks = kit.champion == ChampionId::Ahri ? 9. : kit.champion == ChampionId::Irelia ? 4.
            : kit.champion == ChampionId::Talon || ekko ? 3. : 5.;
        double q_buff = kit.champion == ChampionId::Camille && f.q_stage ? rem(f.q_window,time) : 0.;
        double dash_speed = new_kit(kit) ? f.dash_speed : kit.e_speed;
        write_features<fighter_fields.size()>(feat,
            f.hp/max_hp,vel.x,vel.y,face.x,face.y,left,
            f.cast && f.cast_end > f.cast_start ? std::clamp(1-left/(f.cast_end-f.cast_start),0.,1.) : 0.,
            aim.x,aim.y,rem(f.aa_ready,time),rem(f.aa_windup,time),
            rem(f.q_ready,time)/(new_kit(kit) ? ability(seat,f,Q).cooldown : kit.q_cd),
            rem(f.q_window,time)/kit.q_window,rem(f.q_next,time),
            rem(f.w_ready,time)/(new_kit(kit) ? ability(seat,f,W).cooldown : kit.w_cd),
            rem(f.e_ready,time)/(new_kit(kit) ? ability(seat,f,E).cooldown : kit.e_cd),
            rem(f.r_ready,time)/kit.r_cd,rem(f.flash_ready,time)/kit.f_cd,rem(f.p_ready,time)/kit.p_cd,
            rem(f.r_end,time)/kit.r_duration,ms_bonus(seat,f,time),rem(f.cc,time),rem(f.slow,time),
            rem(f.stun,time),rem(f.charm,time),rem(f.knockback,time),rem(f.fear,time),rem(f.root,time),
            rem(f.channel,time),rem(f.untargetable,time),f.pull || f.pull_lock > time,f.dash,
            rem(f.stealth,time),f.flash_used,dash.x,dash.y,pull.x,pull.y,ms(seat,f,time)/kit.speed,
            kit.resource_max ? f.resource/kit.resource_max : 0.,fury_ready(kit,f),
            f.shield_phys/max_hp,f.shield_magic/max_hp,f.shield_all/max_hp,
            rem(f.alt_ready[0],time),rem(f.alt_ready[1],time),rem(f.alt_ready[2],time),f.stacks/max_stacks,
            std::max({rem(f.buff_end,time),rem(f.boost_end,time),q_buff}),q_buff > 0 && ready(f.q_next,time),
            rem(f.wall_hang,time),rem(std::max(f.cage_end,f.caged_end),time),f.r_charges/3.,f.w_charges/3.,
            rem(f.e_window,time),rem(f.mark_end,time),
            f.mark_end > time ? f.mark_damage/config(1-seat).hp : 0.,
            echo.x,echo.y,ekko ? f.echo_heal/kit.hp : 0.,f.slow > time ? f.slow_amount : 0.,
            f.aa_boost ? std::min(rem(f.aa_boost_end,time),c.limit) : 0.,
            rem(f.shield_end,time),rem(f.stacks_end,time),rem(f.speed_end,time),rem(f.aura_end,time),
            rem(f.recast_r,time),rem(f.r_next,time),rem(f.reveal_end,time),
            f.dash ? (f.dash_goal-f.pos).norm()/std::max(dash_speed,1.) : 0.,
            rem(f.aa_self_lock,time),rem(f.pull_lock,time),rem(f.shred_end,time),f.shred_armor,f.shred_mr);
    };
    fighter(0,p,t,true);
    fighter(1,b,old,enemy_seen);

    std::array<ObservedEntity,2*(1+projectile_slots+zone_slots+world_slots)> entities;
    std::array<std::pair<double,int>,entities.size()> nearest;
    int count = 0;
    auto add = [&](ObservedEntity entity) {
        entities[count] = entity;
        nearest[count] = {(entity.pos-p.pos).norm2(),count};
        ++count;
    };
    auto gather = [&](const Frame& frame, int seat, int side, double time) {
        const auto& kit = config(seat);
        const auto& m = frame.missile[seat];
        if (m.left > 0)
            add({ProjectileEntity,int(MissileKind::AatroxW),side,m.pos,m.dir,m.pos+m.dir*m.left,
                kit.w_width,0,0,m.left/kit.w_speed,0,m.left,0});
        for (const auto& shot : frame.projectiles[seat]) {
            if (shot.kind == MissileKind::None || (!enemy_seen && shot.tracking && !shot.returning)) continue;
            double left = shot.expires > 0 ? rem(shot.expires,time) : shot.left/std::max(shot.speed,1.);
            add({ProjectileEntity,int(shot.kind),side,shot.pos,shot.dir,shot.to,shot.radius,0,0,left,
                rem(shot.activate,time),shot.left,0,shot.returning,shot.accelerated});
        }
        for (const auto& z : zones(frame,seat,time)) {
            if (z.kind == ZoneKind::None || (!enemy_seen && z.kind == ZoneKind::AatroxTether)) continue;
            add({ZoneEntity,zone_offset+int(z.kind),side,z.pos,z.dir,z.to,z.radius,z.inner,z.angle,z.left,
                0,(z.to-z.pos).norm(),0});
        }
        for (const auto& o : frame.objects[seat]) {
            if (o.kind == ObjectKind::None || o.end <= time) continue;
            bool locates_enemy = o.kind == ObjectKind::HweiR || o.kind == ObjectKind::HweiSignature
                || o.kind == ObjectKind::AkaliRing || o.kind == ObjectKind::IreliaWall
                || (o.kind == ObjectKind::TalonBlades && o.stage >= 2);
            if (!enemy_seen && locates_enemy) continue;
            add({WorldEntity,world_offset+int(o.kind),side,o.pos,o.dir,o.to,o.radius,o.inner,0,
                rem(o.end,time),rem(o.at,time),(o.to-o.pos).norm(),o.stage/4.});
        }
    };
    gather(current,i,0,t);
    if (enemy_seen) gather(past,1-i,1,old);
    int used = std::min(count,out.entity_capacity);
    std::partial_sort(nearest.begin(),nearest.begin()+used,nearest.begin()+count);
    for (int k = 0; k < out.entity_capacity; ++k) {
        auto* feat = out.entity_feat+k*entity_fields.size();
        auto* cats = out.entity_cats+k*entity_categories.size();
        out.entity_mask[k] = k < used;
        if (k >= used) {
            std::fill_n(feat,entity_fields.size(),0.f);
            std::fill_n(cats,entity_categories.size(),0);
            continue;
        }
        const auto& e = entities[nearest[k].second];
        Vec rel = project(e.pos-p.pos,c.radius), dir = project(e.dir), to = project(e.to-p.pos,c.radius);
        write_features<entity_fields.size()>(feat,rel.x,rel.y,dir.x,dir.y,to.x,to.y,e.radius/c.radius,e.inner/c.radius,
            e.angle/tau,e.left,e.activate,e.distance/c.radius,e.stage,e.returning,e.accelerated);
        cats[0] = e.family;
        cats[1] = e.kind;
        cats[2] = e.owner;
    }

    mask(i,past,out.legal_cmd,old);
    for (int cmd = 0; cmd < num_cmds; ++cmd) {
        const auto params = parameters(i,cmd,t);
        out.uses_dir[cmd] = params.direction;
        out.uses_dist[cmd] = params.distances.back() > 0;
    }
    if (privileged) {
        Vec residual = (live_enemy.pos-known)*(1./300);
        double dx = actor_x.dot(residual), dy = actor_x.cross(residual)*sign;
        double rx = std::clamp(dx,-2.,2.), ry = std::clamp(dy,-2.,2.);
        Vec velocity = live_enemy.velocity*(1./config(1-i).speed);
        write_features<belief_fields.size()>(out.belief_target,rx,ry,actor_x.dot(velocity),actor_x.cross(velocity)*sign);
        out.belief_cast[0] = live_enemy.cast;
        write_features<privileged_fields.size()>(out.privileged_feat,t-delayed_time,actor_seen,
            c.enable_bushes ? dx : rx,c.enable_bushes ? dy : ry,last.x,last.y*sign,last_dist);
    }
}
}
