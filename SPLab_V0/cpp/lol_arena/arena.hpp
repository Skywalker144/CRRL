#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace arena {
constexpr double tau = 6.283185307179586;
constexpr double eps = 1e-8;
enum Cmd { NOOP, MOVE, ATTACK, Q, W, E, R, FLASH, STOP, CHASE, ATTACK_MOVE };
constexpr int num_cmds = FLASH+1, num_dirs = 32, num_dists = 5, max_entities = 24;
constexpr int aatrox_entity_limit = 4; // One W projectile and one W tether per seat.
enum class ChampionId { Aatrox, Darius, Renekton, Camille, Ahri, Jayce, Akali, Hwei, Syndra, Irelia, Ekko, Talon, Zed };
constexpr std::array champion_names{"aatrox", "darius", "renekton", "camille", "ahri", "jayce", "akali", "hwei", "syndra",
    "irelia", "ekko", "talon", "zed"};
enum class Resource { None, Mana, Fury, Energy };
constexpr std::array resource_names{"none", "mana", "fury", "energy"};
enum class MarkKind { None, AkaliE, Irelia, ZedR, HweiSignature };
constexpr std::array mark_names{"", "akali_e", "irelia", "zed_r", "hwei_signature"};
enum Metric {
    Q1_CAST, Q2_CAST, Q3_CAST, Q1_HIT, Q2_HIT, Q3_HIT, Q1_SWEET, Q2_SWEET, Q3_SWEET,
    QE, QFLASH, E_EARLY, E_LATE, E_DEFENSE, E_OTHER, W_CAST, W_HIT, W_PULL, W_ESCAPE,
    R_CAST, R_TIME, R_HP, FLASH_OFFENSE, FLASH_DEFENSE, AA_HIT, PASSIVE_HIT, METRICS
};
enum SeatMetric {
    SEAT_AA_HIT, SEAT_PASSIVE_HIT, SEAT_Q_CAST, SEAT_W_CAST, SEAT_R_CAST,
    SEAT_KILL, SEAT_COMPLETE, SEAT_METRICS
};
struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y}; }
    Vec operator*(double q) const { return {x * q, y * q}; }
    double dot(Vec b) const { return x*b.x + y*b.y; }
    double cross(Vec b) const { return x*b.y - y*b.x; }
    double norm2() const { return dot(*this); }
    double norm() const { return std::hypot(x, y); }
    Vec unit() const { double n = norm(); return n > eps ? *this * (1/n) : Vec{1, 0}; }
    Vec left() const { return {-y, x}; }
};
inline Vec bearing(double radians) { return {std::cos(radians), std::sin(radians)}; }
inline double mit(double resist) { return resist >= 0 ? 100/(100+resist) : 2 - 100/(100-resist); }
enum MageSpell { QSlot = 0, WSlot, ESlot, RSlot, QQSlot = 7, QWSlot, QESlot, WQSlot, WWSlot, WESlot, EQSlot, EWSlot, EESlot };
struct Ability {
    double cooldown = 1, cast = 0, cost = 0, range = 0, radius = 0, speed = 0;
    double damage = 0, ad = 0, duration = 0, inner = 0, fraction = 0, angle = 0;
    double bonus_ad = 0, empowered_damage = 0, empowered_ad = 0;
    double return_damage = 0, return_speed = 0, return_bonus_ad = 0, charge_time = 0;
    double initial_damage = 0, delay = 0, missile_range = 0;
    double line_width = 0, bonus_range = 0, range_multiplier = 1;
    double empowered_radius = 0, empowered_speed = 0;
    double knockback = 0, mana_on_hit = 0, move_speed = 0, resists = 0, repeat_damage = 0;
};
struct Config {
    bool enable_bushes = false;
    ChampionId champion = ChampionId::Aatrox;
    Resource resource_type = Resource::None;
    double resource_max = 0, resource_regen = 0, aa_missile_speed = 0, followup_range = 0, armor_penetration = 0;
    std::array<Ability,16> abilities{};
    double radius, spawn_min, spawn_max, hz, limit, tail_seconds;
    int decision_ticks, delay_ticks;
    double hp, hp5, ad, armor, mr, as, as_ratio, windup, speed, aa_range, body, pathing, select, aa_leash;
    double p_range, p_cd, p_damage, p_heal, p_reduce, p_sweet;
    double p_ad, p_fraction, p_duration, p_mana, p_speed;
    double q_cast, q_window, q_recast, q_cd, q_damage, q_ad, q_ramp, q_sweet, q_air;
    double q1_length, q1_width, q1_sweet, q2_back, q2_front, q2_back_width, q2_front_width, q2_sweet;
    double q3_offset, q3_radius, q3_sweet;
    bool q_circle_all;
    double w_cast, w_cd, w_damage, w_ad, w_slow, w_range, w_width, w_speed, w_tether;
    double w_back, w_front, w_near, w_far, w_pull, w_lock;
    double e_cd, e_heal, e_min, e_max, e_speed;
    double r_cast, r_duration, r_cd, r_speed, r_decay, r_interval, r_ad, r_heal, r_size;
    double f_cd, f_max;
    double dt() const { return 1/hz; }
    int tail_ticks() const { return std::max(1, int(std::ceil(std::min(tail_seconds, limit)*hz))); }
};
struct Bush {
    Vec center;
    double radius;
};
inline std::array<Bush,2> lane_bushes(double radius) {
    return {Bush{{0, .52*radius}, .19*radius}, Bush{{0, -.52*radius}, .19*radius}};
}

struct Shape {
    std::array<Vec,4> poly{}, sweet_poly{};
    Vec center{};
    double radius = 0, sweet_radius = 0;
    bool circular = false;
};
Shape q_shape(const Config& c, int stage);
int q_hit(const Config& c, int stage, Vec local, double radius);
std::array<Vec,4> tether_shape(const Config& c);

struct Action {
    int cmd = NOOP;
    Vec dir{1, 0};
    double distance = 0;
    bool point = false;
    int dir_index = 0, dist_index = 0;
};
struct Missile {
    Vec pos{}, dir{};
    double left = 0;
};
enum class MissileKind { None, AatroxW, AhriQ, AhriW, AhriE, AhriR, JayceQ, RangedAA,
    AkaliE, TalonW, ZedQ, HweiQQ, HweiEQ, HweiEW, HweiR, SyndraE, SyndraR, EkkoQ, IreliaR };
constexpr std::array missile_names{"", "aatrox_w", "ahri_q", "ahri_w", "ahri_e", "ahri_r", "jayce_q", "ranged_aa",
    "akali_e", "talon_w", "zed_q", "hwei_qq", "hwei_eq", "hwei_ew", "hwei_r", "syndra_e", "syndra_r", "ekko_q", "irelia_r"};
struct Projectile {
    MissileKind kind = MissileKind::None;
    Vec pos{}, dir{}, from{}, to{};
    double left = 0, speed = 0, radius = 0, damage = 0, magic = 0;
    bool returning = false, accelerated = false, hit = false, tracking = false, sunders = false;
    double activate = 0, expires = 0, origin_t = 0;
};
constexpr int projectile_slots = 8;
enum class ZoneKind { None, AatroxTether, DariusQ, CamilleW, CamilleCage, CamilleHook, JayceGate, JayceField, RenektonStorm,
    DariusE, RenektonQ, AkaliQ, SyndraE, IreliaW, HweiEE };
constexpr std::array zone_names{"", "aatrox_tether", "darius_q", "camille_w", "camille_cage", "camille_hook", "jayce_gate",
    "jayce_field", "renekton_storm", "darius_e", "renekton_q", "akali_q", "syndra_e", "irelia_w", "hwei_ee"};
struct Zone {
    ZoneKind kind = ZoneKind::None;
    Vec pos{}, dir{}, from{}, to{};
    double radius = 0, left = 0, inner = 0, angle = 0;
};
constexpr int zone_slots = 3;
enum class ObjectKind { None, AkaliRing, AkaliSmoke, IreliaBlade, IreliaWall, TalonBlades, ZedShadowW, ZedShadowR,
    HweiSignature, HweiQW, HweiQE, HweiWQ, HweiWW, HweiEW, HweiR, SyndraSphere, EkkoW, EkkoQ, EkkoEcho, HweiEE };
constexpr std::array object_names13{"", "akali_ring", "akali_smoke", "irelia_blade", "irelia_wall", "talon_blades", "zed_shadow_w",
    "zed_shadow_r", "hwei_signature", "hwei_qw", "hwei_qe", "hwei_wq", "hwei_ww", "hwei_ew", "hwei_r",
    "syndra_sphere", "ekko_w", "ekko_q", "ekko_echo", "hwei_ee"};
constexpr int world_slots = 8, rewind_ticks = 120;
struct WorldObject {
    ObjectKind kind = ObjectKind::None;
    Vec pos{}, dir{}, to{};
    double radius = 0, inner = 0, end = 0, at = 0, next = 0, damage = 0, speed = 0;
    int stage = 0;
    bool used = false;
};
struct TrailPoint { Vec pos{}; double hp = 0, damage = 0; };
struct Tether {
    Vec anchor{}, dir{};
    double end = 0;
};
enum class Effect {
    Attack, Passive, QImpact, WHit, WEscape, WPull, Dash, Flash, Ultimate, Heal,
    ShieldAbsorb, ShieldBreak, Charm, Stun, Knockback, FormChange, Bloodrage, TrueDmg,
    SkillImpact, ProjectileImpact, ArmorShred, Fear, Root
};
struct VisualEvent {
    Effect effect;
    int seat;
    Vec pos{}, to{};
    double physical = 0, magic = 0, heal = 0;
    int stage = 0;
    bool hit = false, sweet = false;
    double amount = 0;
    const char* kind = "";
    Zone cast_zone{};
};
struct Swing {
    Vec direction{}, target{};
    double start = 0, end = 0;
    bool empowered = false, hit = false;
};
struct Visuals {
    std::array<Swing,2> swings{};
    std::vector<VisualEvent> events;
};
struct Fighter {
    Vec pos{}, face{1,0}, velocity{}, move{}, goal{}, cast_dir{1,0}, dash_goal{}, pull_goal{};
    Vec trail_from{}, trail_to{};
    double hp = 0, cast_end = 0, cast_start = 0, aa_ready = 0, aa_windup = 0;
    double q_ready = 0, q_window = 0, q_next = 0, w_ready = 0, e_ready = 0, r_ready = 0;
    double flash_ready = 0, p_ready = 0, r_start = 0, r_end = 0, cc = 0, slow = 0, pull_lock = 0;
    double trail_end = 0, impact_end = 0;
    Vec impact_pos{}, impact_dir{};
    int cast = NOOP, q_stage = 0, impact_stage = 0, trail_cmd = NOOP;
    int motion = NOOP, last_cmd = NOOP, last_dir = -1, last_dist = -1;
    bool aa_empowered = false, flash_used = false, dash = false, pull = false;
    double resource = 0, shield_phys = 0, shield_magic = 0, shield_all = 0, shield_end = 0;
    double stun = 0, charm = 0, knockback = 0, untargetable = 0, pull_speed = 0;
    double slow_amount = 0, slow_start = 0, last_combat = 0, speed_end = 0, speed_start = 0, speed_bonus = 0;
    double buff_end = 0, aa_boost_end = 0, stacks_end = 0, stack_tick = 0, boost_end = 0, shred_end = 0, shred_armor = 0, shred_mr = 0;
    double incoming_physical = 0, incoming_magic = 0;
    double aura_end = 0, aura_tick = 0, e_window = 0, wall_hang = 0, r_next = 0, cage_end = 0, caged_end = 0;
    double gate_end = 0, dash_speed = 0;
    Vec cage_center{}, gate_pos{}, gate_dir{}, hook_point{};
    std::array<double,3> alt_ready{};
    int form = 0, stacks = 0, r_charges = 0, w_charges = 0, aa_boost = 0, dash_skill = NOOP;
    bool cast_empowered = false, dash_hit = false, gate_used = false, speed_decay = false;
    Vec seen_pos{}, cast_target{}, blade_dir{}, echo_pos{};
    double fear = 0, root = 0, channel = 0, stealth = 0, reveal_end = 0;
    double mark_end = 0, mark_damage = 0, damage_taken = 0, echo_heal = 0;
    double recast_r = 0, extra_tick = 0, extra_end = 0, extra_damage = 0;
    double aa_self_lock = 0, q2_lock = 0, e_hit_t = -1;
    MarkKind mark_kind = MarkKind::None;
    int hwei_book = 0, cast_variant = 0, q_hits = 0;
    std::array<double,8> wall_ready{};
};
struct Frame {
    std::array<Fighter,2> p{};
    std::array<Missile,2> missile{};
    std::array<Tether,2> tether{};
    std::array<std::array<Projectile,projectile_slots>,2> projectiles{};
    std::array<std::array<WorldObject,world_slots>,2> objects{};
};
struct Clock {
    std::uint64_t rng = 0;
    int tick = 0;
    bool done = false, kill = false;
    double score = .5, dist_sum = 0, tail_sum = 0;
};
using Stats = std::array<double,METRICS>;
using SeatStats = std::array<std::array<double,SEAT_KILL>,2>;

constexpr std::array global_fields{
    "distance", "bearing_sin", "bearing_cos", "center_x", "center_y", "boundary", "time_left",
    "enemy_age", "own_attack_range", "enemy_attack_range", "move_dx", "move_dy", "move_x", "move_y",
    "aa_locked_passive", "last_dx", "last_dy", "last_dist"
};
constexpr std::array vision_fields{
    "enemy_visible", "last_seen_x", "last_seen_y", "time_since_last_seen", "self_in_bush",
    "bush1_x", "bush1_y", "bush2_x", "bush2_y", "bush_radius"
};
constexpr std::array global_categories{"last_cmd"};
constexpr std::array fighter_fields{
    "hp", "vx", "vy", "face_x", "face_y", "cast_left", "cast_progress", "aim_x", "aim_y",
    "aa_cd", "aa_windup", "q_cd", "q_window", "q_recast", "w_cd", "e_cd", "r_cd", "flash_cd",
    "passive_cd", "r_left", "r_ms", "cc", "slow", "stun", "charm", "knockback", "fear", "root",
    "channel", "untargetable", "pull", "dash", "stealth", "flash_used", "dash_x", "dash_y",
    "pull_x", "pull_y", "speed", "resource", "empowered_fury", "shield_phys", "shield_magic",
    "shield_all", "alt_q_cd", "alt_w_cd", "alt_e_cd", "stacks", "buff_left", "q2_ready",
    "wall_hang", "cage", "r_charges", "w_charges", "e_recast", "mark_left", "mark_damage",
    "ekko_4s_x", "ekko_4s_y", "ekko_4s_heal", "slow_amount", "aa_boost_left", "shield_left",
    "stacks_left", "speed_left", "aura_left", "r_recast", "r_next", "reveal_left", "dash_left",
    "aa_self_lock", "pull_lock", "shred_left", "shred_armor", "shred_mr"
};
constexpr std::array fighter_categories{
    "champion_id", "resource_type", "cast_cmd", "q_stage", "form", "hwei_book", "mark_kind", "visible"
};
constexpr std::array entity_fields{
    "rel_x", "rel_y", "dir_x", "dir_y", "to_x", "to_y", "radius", "inner_radius", "angle",
    "time_left", "activate_left", "range_or_dist_left", "stage_norm", "returning", "accelerated"
};
constexpr std::array entity_categories{"family_id", "kind_id", "owner"};
constexpr std::array privileged_fields{
    "enemy_age", "enemy_visible_to_actor", "enemy_pos_residual_x", "enemy_pos_residual_y",
    "last_dx", "last_dy", "last_dist"
};
constexpr std::array belief_fields{"enemy_pos_residual_x", "enemy_pos_residual_y", "enemy_true_vx", "enemy_true_vy"};
enum EntityFamily { NoEntity, ProjectileEntity, ZoneEntity, WorldEntity };
constexpr int zone_offset = missile_names.size()-1;
constexpr int world_offset = zone_offset+zone_names.size()-1;
constexpr int num_entity_kinds = world_offset+object_names13.size();
static_assert(num_entity_kinds <= 256);
using Mask = std::array<bool,num_cmds>;
struct Observation {
    float* global_feat;
    std::uint8_t* global_cats;
    float* fighter_feat;
    std::uint8_t* fighter_cats;
    float* entity_feat;
    std::uint8_t* entity_cats;
    bool* entity_mask;
    bool* legal_cmd;
    bool* uses_dir;
    bool* uses_dist;
    float* privileged_feat;
    float* belief_target;
    std::uint8_t* belief_cast;
    int entity_capacity;
};

class Game {
public:
    explicit Game(const Config& config, std::uint64_t seed = 0, bool render = false);
    Game(const Config& first, const Config& second, std::uint64_t seed, bool render);
    void set_matchup(const Config& first, const Config& second) { seats = {&first,&second}; }
    const Config& config(int seat) const { return *seats[seat]; }
    void reset(std::uint64_t seed);
    void scenario(std::array<Vec,2> positions, std::array<double,2> hp);
    void advance(const std::array<Action,2>& actions, int ticks, std::array<bool,2> apply = {true,true});
    void continue_ticks(int ticks);
    Action action(int seat, int cmd, int direction, int distance, bool mirror) const;
    Action point(int cmd, Vec target, int seat) const;
    void observe(int seat, bool mirror, Observation out) const;
    double now() const { return clock.tick / c.hz; }
    double history_now() const { return std::max(0, clock.tick-c.delay_ticks)/c.hz; }
    double ad(int seat, const Fighter& p, double t) const;
    double bonus_ad(int seat, const Fighter& p, double t) const;
    double ms_bonus(int seat, const Fighter& p, double t) const;
    double ms(int seat, const Fighter& p, double t) const;
    double range(int seat, const Fighter& a, const Fighter& b, double t, double enemy_time) const;
    double body(int seat, const Fighter& p, double t) const;
    double hp_max(int seat, const Fighter& p, double t) const;
    double attack_speed(int seat, const Fighter& p, double t) const;
    double attack_range(int seat, const Fighter& p, double t) const;
    int bush_at(Vec pos) const;
    bool is_enemy_visible(int observer, const Frame& frame, double t) const;
    TrailPoint four_seconds_ago(int seat) const;
    const Ability& ability(int seat, const Fighter& p, int cmd) const;
    std::array<Zone,zone_slots> zones(const Frame& frame, int seat, double t) const;
    const Frame& delayed() const { return history[(std::max(0, clock.tick-c.delay_ticks))%history.size()]; }
    const Visuals& visual_state() const {
        static const Visuals empty{};
        return visual ? *visual : empty;
    }
    const Config& c;
    Frame current{};
    Clock clock{};
    std::array<int,2> last_seen_tick{}; // Indexed by observer. -1 means never observed.
    Stats stats{};
    SeatStats seat_stats{};
    std::vector<Frame> history;
    std::vector<double> distances;
    std::array<std::array<TrailPoint,rewind_ticks+1>,2> recent_trail{};
private:
    void count_combat(int seat, int metric, SeatMetric seat_metric) {
        ++stats[metric];
        ++seat_stats[seat][seat_metric];
    }
    std::array<const Config*,2> seats;
    std::optional<Visuals> visual;
    double random();
    Vec clamp(int seat, Vec pos) const;
    void update_bush_memory();
    void reveal_bush_cast(int seat, double t);
    Vec known_position(int target) const;
    struct Parameters { bool direction; std::array<double,num_dists> distances{}; };
    Parameters parameters(int seat, int cmd, double time) const;
    Vec delayed_axis(int seat) const;
    void mask(int seat, const Frame& frame, bool* out, double enemy_time) const;
    void cast(int i, const Action& a, double t, const Mask& legal, Vec attack_target);
    void tick();
    void start_attack(int i, double t, Vec target);
    bool threatened(int i, double t) const;
    void cast_kit(int seat, const Action& action, double t);
    struct Combat;
    void resolve_kit(int seat, Combat& combat);
    void resolve_projectiles(int seat, Combat& combat);
    bool mage_legal(int seat, int command, const Frame& frame, double t) const;
    void cast_mage(int seat, const Action& action, double t);
    void resolve_mage(int seat, Combat& combat);
    void mage_basic(int seat, Combat& combat, double& magic);
    void mage_passive(int seat, Combat& combat, double& magic, int source);
    void resolve_mage_projectiles(int seat, Combat& combat);
    bool assassin_legal(int seat, int command, const Fighter& opponent, double t, bool targetable) const;
    void cast_assassin(int seat, const Action& action, double t);
    void resolve_assassin(int seat, Combat& combat);
    void resolve_assassin_projectiles(int seat, Combat& combat);
    void assassin_basic(int seat, Combat& combat, int boost, double& magic);
    void assassin_mark(int seat, double t);
    WorldObject* place(int seat, WorldObject object);
    WorldObject* find_object(int seat, ObjectKind kind, double t);
    const WorldObject* find_object(int seat, ObjectKind kind, double t) const;
    void conceal(int seat, double t);
    void empower_fury(Fighter& fighter, double at, double amount, double max_hp);
    Projectile* launch(int seat, Projectile missile);
    void apply_dash(int seat, Vec goal, double speed, int skill, double t);
    void emit(VisualEvent event);
};
}
