#include "lane.hpp"

namespace lane {
double wall(double x, bool upper) {
    double a = std::abs(x);
    if (upper) return 515+95*std::max(0.,1-std::abs(a-700)/1600);
    return -405-130*std::max(0.,1-a/1050);
}
int bush(Vec p) {
    if (std::abs(p.y-bush_y)>bush_ry) return -1;
    for (int i = 0; i < 3; ++i) {
        Vec local{(p.x-(i-1)*bush_spacing)/bush_rx,(p.y-bush_y)/bush_ry};
        if (local.norm2() <= 1) return i;
    }
    return -1;
}
Vec terrain(Vec pos, double radius, int team) {
    pos.x = std::clamp(pos.x,-4200+radius,4200-radius);
    pos.y = std::clamp(pos.y,wall(pos.x,false)+radius,wall(pos.x,true)-radius);
    for (int i = 0; i < 2; ++i) {
        Vec center = tower_position(i), d = pos-center;
        double n = d.length(), r = tower_radius+radius;
        if (n < r) pos = center+(n < eps ? Vec{double(facing(team)),0} : d*(1/n))*r;
    }
    return pos;
}
static double segment_distance(Vec p, Vec a, Vec b) {
    Vec d = b-a;
    return (p-a-d*std::clamp((p-a).dot(d)/d.norm2(),0.,1.)).norm2();
}
int q_hit(int stage, Vec p, double radius) {
    auto s = shapes[stage];
    if (s.circle) {
        double d = (p-Vec{s.center,0}).length();
        return d <= s.sweet_radius ? 2 : d <= s.radius ? 1 : 0;
    }
    p.y = std::abs(p.y);
    double half = s.near_half+(s.far_half-s.near_half)*(p.x-s.lo)/(s.hi-s.lo);
    if (p.x >= s.lo && p.x <= s.hi && p.y <= half) return p.x >= s.sweet_from ? 2 : 1;
    Vec a{s.lo,s.near_half}, b{s.hi,s.far_half};
    return std::min({segment_distance(p,a,b),segment_distance(p,{s.lo,0},a),
                     segment_distance(p,{s.hi,0},b)}) <= radius*radius ? 1 : 0;
}

void Champion::refresh() {
    double g = (level-1)*(.7025+.0175*(level-1));
    base = {650+114*g,60+5*g,38+4.8*g,32+2.05*g,345,0,.651*(1+.025*g),
            (3+.5*g)/5,0,false,false};
    int boots = 0;
    for (int id : inventory) if (id >= 0) {
        const auto& item = items[id];
        base.hp += item.hp; base.ad += item.ad; base.armor += item.armor;
        base.haste += item.haste; boots = std::max(boots,item.speed);
        if (id == Blade) base.vamp = .035;
        if (id == Steelcaps) base.steel = true;
        if (id == Shield) base.shield = true;
    }
    base.speed += boots;
    hp = std::clamp(hp+base.hp-max_hp,0.,base.hp);
    max_hp = base.hp;
}
static int credit(const Champion& c, int part, unsigned& consume) {
    for (int i = 0; i < 6; ++i) if (c.inventory[i] == part && !(consume & (1u<<i))) {
        consume |= 1u<<i;
        return items[part].price;
    }
    int total = 0;
    for (int child : items[part].parts) if (child >= 0) total += credit(c,child,consume);
    return total;
}
Purchase quote(const Champion& c, int id) {
    Purchase p{items[id].price,0,false};
    for (int part : items[id].parts) if (part >= 0) p.cost -= credit(c,part,p.consume);
    p.space = p.consume || std::find(c.inventory.begin(),c.inventory.end(),-1) != c.inventory.end();
    return p;
}
void buy(Champion& c, int id, Purchase p) {
    for (int i = 0; i < 6; ++i) if (p.consume & (1u<<i)) {
        c.inventory[i] = -1;
        c.charges[i] = 0;
    }
    int slot = std::find(c.inventory.begin(),c.inventory.end(),-1)-c.inventory.begin();
    c.inventory[slot] = id;
    c.charges[slot] = id == Refillable ? 2 : id == HealthPotion;
    c.gold -= p.cost;
    c.refresh();
}
Game::Game(Rules r, uint64_t key) : rules(r), seed(key) {
    for (int i = 0; i < 2; ++i) {
        auto& c = champ[i];
        c.pos = c.destination = fountain(i);
        c.level = rules.start_level;
        c.xp = xp_floor[c.level-1];
        c.refresh();
        auto& t = towers[i];
        t.pos = tower_position(i);
        t.hp = t.max_hp = 5000;
    }
}
const Body* Game::body(int id) const {
    if (id < 0) return nullptr;
    if (id < 2) return &champ[id];
    if (id < 4) return &towers[id-2];
    auto it = std::lower_bound(minions.begin(),minions.end(),id,
                               [](const Minion& m, int n) { return m.id < n; });
    return it != minions.end() && it->id == id ? &*it : nullptr;
}
Body* Game::body(int id) { return const_cast<Body*>(static_cast<const Game&>(*this).body(id)); }
int Game::add_minion(int team, int kind, Vec p, double hp) {
    Minion m{};
    m.team = team; m.id = 2*next_serial[team]++ + team; m.kind = kind;
    m.pos = terrain(p,25,team); m.row = m.pos.y;
    m.max_hp = minion_stats[kind-Melee].hp;
    m.hp = hp < 0 ? m.max_hp : hp;
    if (minions.empty() || minions.back().id < m.id) minions.push_back(m);
    else {
        auto place = std::lower_bound(minions.begin(),minions.end(),m.id,
                                      [](const Minion& unit, int id){ return unit.id < id; });
        minions.insert(place,m);
    }
    return m.id;
}
void Game::spawn_wave() {
    ++wave;
    // One deterministic formation offset shared by both seats.
    uint64_t mix = seed + uint64_t(wave)*0x9e3779b97f4a7c15ULL;
    mix ^= mix >> 30; mix *= 0xbf58476d1ce4e5b9ULL;
    double offset = int((mix >> 32)%41)-20;
    for (int j = 0; j < 6+(wave%3==0); ++j) for (int side = 0; side < 2; ++side) {
        Vec p{(-3500.-(j/3)*95)*facing(side),60.*(j%3-1)+offset};
        add_minion(side,j<3 ? Melee : j<6 ? Caster : Cannon,p);
    }
}
bool Game::visible(int seat, Vec p, double reveal) const {
    int brush = bush(p);
    auto sees = [&](Vec ally, double vision) {
        return close(ally,p,vision) && (brush < 0 || reveal > now || bush(ally)==brush || close(ally,p,100));
    };
    if (sees(champ[seat].pos,1050) || sees(towers[seat].pos,1095)) return true;
    for (const auto& m : minions) if (m.team == seat && m.hp > 0 && sees(m.pos,800)) return true;
    return false;
}
bool Game::visible_id(int seat, int id) const {
    auto b = body(id);
    return b && (id%2 == seat || visible(seat,b->pos,id<2 ? champ[id].reveal : 0));
}
void Game::remember() {
    for (int i = 0; i < 2; ++i) if (visible_id(i,1-i)) seen[i] = {champ[1-i].pos,now};
}
bool Game::protected_tower(int team) const {
    for (const auto& m : minions)
        if (m.team != team && m.hp > 0 && close(m.pos,towers[team].pos,tower_range)) return false;
    return true;
}
std::array<bool,item_count> Game::shop_mask(int seat) const {
    std::array<bool,item_count> mask{};
    const auto& c = champ[seat];
    if (!rules.enable_shop || result || !c.home(seat)) return mask;
    for (int i = 0; i < item_count; ++i) {
        auto p = quote(c,i);
        mask[i] = p.space && c.gold+eps >= p.cost;
    }
    return mask;
}
int Game::aa_target(int side, int cmd) const {
    const auto& c = champ[side];
    double reach = 175+body_radius(side)+(c.passive <= now+eps ? 50 : 0);
    if (cmd == Attack)
        return close(c.pos,champ[1-side].pos,reach+body_radius(1-side)) && visible_id(side,1-side) ? 1-side : -1;
    if (cmd == Siege)
        return close(c.pos,towers[1-side].pos,reach+tower_radius) ? 3-side : -1;
    int target = -1;
    double best = 1e20;
    for (const auto& m : minions)
        if (m.team != side && m.hp < best && close(c.pos,m.pos,reach+25) && visible(side,m.pos)) {
            target = m.id; best = m.hp;
        }
    return target;
}
std::array<bool,Commands> Game::legal(int side) const {
    std::array<bool,Commands> mask{};
    mask[Wait] = true;
    if (result) return mask;
    const auto& c = champ[side];
    auto shop = shop_mask(side);
    mask[Buy] = std::any_of(shop.begin(),shop.end(),[](bool b){return b;});
    if (c.airborne > now+eps) return mask;
    mask[Flash] = c.ready[4] <= now+eps;
    mask[E] = c.level >= 2 && c.ready[2] <= now+eps && c.dash_speed == 0;
    if ((c.cast != Wait && c.cast != R) || c.dash_speed > 0) return mask;
    mask[Move] = mask[Stop] = !c.aa_impact || !c.aa_empowered;
    if (c.cast == R) return mask;
    mask[Recall] = !c.recall && !c.aa_impact;
    mask[Potion] = c.hp < c.max_hp && c.potion_end <= now+eps &&
        std::any_of(c.charges.begin(),c.charges.end(),[](int n){return n > 0;});
    if (c.aa_impact) return mask;
    if (c.aa_ready <= now+eps)
        for (int cmd : {Attack,LastHit,Siege}) mask[cmd] = aa_target(side,cmd) >= 0;
    mask[Q] = c.ready[0] <= now+eps;
    mask[W] = c.level >= 3 && c.ready[1] <= now+eps;
    mask[R] = c.level >= 6 && c.ready[3] <= now+eps;
    return mask;
}
} // namespace lane
