#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lane {
constexpr double eps = 1e-8, hz = 30., tower_range = 775., tower_radius = 95.;
constexpr int decision_ticks = 6, directions = 32, distances = 5, item_count = 12;
struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y}; }
    Vec operator*(double k) const { return {x*k,y*k}; }
    double dot(Vec b) const { return x*b.x+y*b.y; }
    double norm2() const { return dot(*this); }
    double length() const { return std::sqrt(norm2()); }
};
inline int facing(int team) { return team ? -1 : 1; }
inline Vec fountain(int team) { return {-3850.*facing(team),0}; }
inline Vec tower_position(int team) { return {-2350.*facing(team),-145}; }
inline bool close(Vec a, Vec b, double r) { return (a-b).norm2() <= r*r+eps; }
inline Vec toward(Vec from, Vec to, double distance) {
    Vec d = to-from;
    double n = d.length();
    return n <= distance || n < eps ? to : from+d*(distance/n);
}
constexpr double bush_spacing = 825, bush_y = 465, bush_rx = 310, bush_ry = 125;
double wall(double x, bool upper);
int bush(Vec p);
Vec terrain(Vec pos, double radius, int team);
struct Shape {
    bool circle;
    double lo, hi, near_half, far_half, sweet_from, center, radius, sweet_radius;
};
constexpr Shape shapes[] = {
    {false,0,625,90,90,475,0,0,0}, {false,-100,475,150,250,355,0,0,0},
    {true,0,0,0,0,0,200,300,180}
};
int q_hit(int stage, Vec local, double radius);

enum Command { Wait, Move, Stop, Attack, LastHit, Siege, Q, W, E, R, Flash, Recall, Potion, Buy, Commands };
constexpr std::array<const char*,Commands> command_names = {
    "WAIT","MOVE","STOP","ATTACK","LAST_HIT","SIEGE","Q","W","E","R","FLASH","RECALL","POTION","BUY"};
enum Item { HealthPotion, Refillable, Boots, Cloth, Sword, Ruby, Blade, Shield, Pickaxe, Hammer, Steelcaps, Sky };
struct ItemDef {
    const char *name;
    int price, ad, hp, armor, speed, haste;
    std::array<int,3> parts;
};
constexpr ItemDef items[] = {
    {"Health Potion",50,0,0,0,0,0,{-1,-1,-1}}, {"Refillable Potion",150,0,0,0,0,0,{-1,-1,-1}},
    {"Boots",300,0,0,0,25,0,{-1,-1,-1}}, {"Cloth Armor",300,0,0,15,0,0,{-1,-1,-1}},
    {"Long Sword",350,10,0,0,0,0,{-1,-1,-1}}, {"Ruby Crystal",400,0,150,0,0,0,{-1,-1,-1}},
    {"Doran's Blade",450,10,80,0,0,0,{-1,-1,-1}}, {"Doran's Shield",450,0,110,0,0,0,{-1,-1,-1}},
    {"Pickaxe",875,25,0,0,0,0,{-1,-1,-1}}, {"Caulfield's Warhammer",1100,25,0,0,0,10,{Sword,Sword,-1}},
    {"Plated Steelcaps",1100,0,0,20,45,0,{Boots,Cloth,-1}},
    {"Sundered Sky",2800,50,350,0,0,15,{Hammer,Ruby,Pickaxe}}
};
enum Kind { Turret, Melee, Caster, Cannon, TowerShot, CasterShot, CannonShot, ChainShot, Brush, Tether };
struct MinionDef { double hp, damage, reach, cadence, xp; int gold; };
constexpr MinionDef minion_stats[] = {{477,12,90,1.25,60.45,21},{296,24,480,1.5,29.76,14},{912,40,320,1.4,93,60}};
constexpr std::array<double,11> xp_floor = {0,280,660,1140,1720,2400,3180,4060,5040,6120,7300};
struct Order { int cmd, dir, dist, shop; };
struct Body { Vec pos; double hp = 0, max_hp = 0; };
struct Stats { double hp, ad, armor, mr, speed, haste, as, regen, vamp; bool steel, shield; };
struct Champion : Body {
    int level = 1, cs = 0, cast = Wait, stage = 0, aa_target = -1;
    bool aa_empowered = false;
    double gold = 500, xp = 0, reveal = 0, recall = 0, airborne = 0, cast_end = 0;
    double aa_ready = 0, passive = 0, aa_impact = 0, q_window = 0;
    double r_end = 0, dash_speed = 0, potion_end = 0, potion_rate = 0, shield_end = 0;
    double tether_end = 0, slow_end = 0;
    Vec destination, dash_to, cast_dir, anchor, tether_dir;
    std::array<double,5> ready{}; // Q, W, E, R, Flash
    std::array<int,6> inventory{-1,-1,-1,-1,-1,-1}, charges{};
    Stats base{};
    void refresh();
    bool home(int side) const { return close(pos,fountain(side),290); }
    double ad(double now) const { return base.ad*(r_end > now ? 1.2+(level==11 ? .1 : 0) : 1); }
    double cooldown(double seconds) const { return seconds*100/(100+base.haste); }
};
struct Purchase { int cost; unsigned consume; bool space; };
Purchase quote(const Champion& c, int item);
void buy(Champion& c, int item, Purchase purchase);
struct Minion : Body {
    int id, team, kind, target = -1;
    double ready = 0, aggro = 0, row = 0, airborne = 0;
    Vec next;
};
struct Tower : Body {
    int target = -1, streak = 0;
    double ready = 0, aggro = 0;
};
struct Shot {
    int kind, team, source, target;
    Vec pos, dir;
    double remaining, damage;
};
struct Hit {
    int source, target;
    double physical, magic = 0;
    bool attack = false, empowered = false, sweet = false;
};
struct Memory { Vec pos; double time = -1; };
struct Rules { double max_time = 900; int start_level = 1; bool enable_shop = true; };
enum Result { Playing, FirstBlood, FirstTower, HundredCS, Timeout };
constexpr const char *results[] = {"playing","first_blood","first_tower","100_cs","timeout"};
struct Game {
    Rules rules;
    int tick = 0, wave = 0, result = Playing;
    double now = 0, score = .5;
    uint64_t seed;
    std::array<int,2> next_serial{2,2};
    std::array<Champion,2> champ;
    std::array<Tower,2> towers;
    std::array<Memory,2> seen;
    std::vector<Minion> minions;
    std::vector<Shot> shots;
    std::vector<Hit> hits;
    explicit Game(Rules r, uint64_t seed);
    Body* body(int id);
    const Body* body(int id) const;
    int add_minion(int team, int kind, Vec pos, double hp = -1);
    void spawn_wave();
    bool visible(int seat, Vec p, double reveal = 0) const;
    bool visible_id(int seat, int id) const;
    void remember();
    double body_radius(int id) const {
        return id < 2 ? 65*(champ[id].r_end>now ? 1.05 : 1.) : id < 4 ? tower_radius : 25.;
    }
    int aa_target(int seat, int cmd) const;
    bool protected_tower(int team) const;
    std::array<bool,item_count> shop_mask(int seat) const;
    std::array<bool,Commands> legal(int seat) const;
    void step(const Order* orders);
    void command(int seat, Order order, int target);
    void advance(double dt);
    void move_champion(int seat, double dt);
    void resolve_cast(int seat);
    void minion_ai(double dt);
    void tower_ai(int team);
    void projectiles(double dt, const std::array<Vec,2>& previous);
    void damage();
    void finish_tick();
};
} // namespace lane
