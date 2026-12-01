export const SNAP_RADIUS = 280;
export const bodyRadius = (unit) => unit?.body ?? unit?.radius ?? 65;

const baseRanges = {aatrox:175,darius:175,renekton:125,camille:125,ahri:550,jayce:500,
  akali:125,hwei:550,syndra:550,irelia:200,ekko:125,talon:125,zed:125};

export function attackRangeDetails(unit,other,champion=unit.champion ?? "aatrox") {
  const base = unit.attack_range_base ?? (champion==="jayce" && unit.form===1 ? 125 : baseRanges[champion] ?? 175);
  const baseRadius = base+bodyRadius(unit);
  const legacyBonus = champion==="aatrox" && unit.passive_cd<=.01 ? 50 : 0;
  const radius = unit.aa_edge_range ?? (unit.aa_range == null ? baseRadius+legacyBonus : unit.aa_range-bodyRadius(other));
  const bonus = Math.max(0,radius-baseRadius);
  return {base,bonus,baseRadius,radius};
}

export function attackRange(unit,other) {
  return attackRangeDetails(unit,other).radius;
}

export function targetsEnemy(point,enemy,attackMove) {
  if (!point || !enemy || enemy.hp <= 0 || enemy.untargetable > 0 || enemy.visible===false) return false;
  const selection = enemy.select_radius ?? bodyRadius(enemy);
  const radius = attackMove ? Math.max(selection,SNAP_RADIUS) : selection;
  return Math.hypot(point[0]-enemy.pos[0],point[1]-enemy.pos[1]) <= radius;
}
