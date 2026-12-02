#pragma once
#include "lane.hpp"

namespace lane {
// Raw game units at the API, fixed scales for neural input.
#define GLOBAL_FIELDS(X) X(time,900) X(limit,900) X(wave,30) X(next_wave,30) X(shop_enabled,1) X(in_fountain,1) X(last_seen_x,4200) X(last_seen_y,600) X(time_since_seen,60) X(seen_before,1)
#define FIGHTER_FIELDS(X) X(x,4200) X(y,600) X(hp,2500) X(max_hp,2500) X(level,11) X(cs,100) X(gold,3000) X(xp,7300) X(ad,170) X(armor,100) X(attack_speed,1) X(move_speed,450) X(haste,40) X(recall,8) X(cast,14) X(cast_left,1) X(q_stage,3) X(aim_x,1) X(aim_y,1) X(airborne,1) X(ult,10) X(q_cd,14) X(w_cd,18) X(e_cd,9) X(r_cd,120) X(flash_cd,300) X(aa_cd,2) X(passive_cd,22) X(potion_left,12) X(reveal,1) X(dash_x,4200) X(dash_y,600) X(dash_speed,1340) X(goal_x,4200) X(goal_y,600) X(aa_windup,1) X(q_window,4) X(shield_regen,8) X(slot0,12) X(slot1,12) X(slot2,12) X(slot3,12) X(slot4,12) X(slot5,12) X(charge0,2) X(charge1,2) X(charge2,2) X(charge3,2) X(charge4,2) X(charge5,2) X(aa_target,400) X(empowered,1) X(potion_rate,10) X(mr,65) X(omnivamp,1) X(slow,1.5)
#define ENTITY_FIELDS(X) X(kind,10) X(side,1) X(x,4200) X(y,600) X(hp,5000) X(max_hp,5000) X(radius,775) X(radius_y,600) X(dir_x,1) X(dir_y,1) X(ready,3) X(target,400) X(id,400) X(aggro,3) X(streak,3) X(backdoor,1) X(remaining,2400) X(damage,350) X(lane_y,600) X(visible,1) X(airborne,1)
#define DECLARE(name,scale) name,
#define NAME(name,scale) #name,
#define SCALE(name,scale) scale,
namespace global { enum { GLOBAL_FIELDS(DECLARE) count }; }
namespace fighter { enum { FIGHTER_FIELDS(DECLARE) count }; }
namespace entity { enum { ENTITY_FIELDS(DECLARE) count }; }
constexpr std::array<const char*,global::count> global_names{GLOBAL_FIELDS(NAME)};
constexpr std::array<const char*,fighter::count> fighter_names{FIGHTER_FIELDS(NAME)};
constexpr std::array<const char*,entity::count> entity_names{ENTITY_FIELDS(NAME)};
constexpr std::array<float,global::count> global_scales{GLOBAL_FIELDS(SCALE)};
constexpr std::array<float,fighter::count> fighter_scales{FIGHTER_FIELDS(SCALE)};
constexpr std::array<float,entity::count> entity_scales{ENTITY_FIELDS(SCALE)};
#undef DECLARE
#undef NAME
#undef SCALE
#undef GLOBAL_FIELDS
#undef FIGHTER_FIELDS
#undef ENTITY_FIELDS

struct Row {
    float *g, *f, *e;
    bool *fighters, *entities, *cmd, *shop;
};
void observe(const Game& game, int seat, bool truth, Row row);
} // namespace lane
