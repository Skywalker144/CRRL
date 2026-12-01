// Original diagrams of trajectories, contact areas, and combat states.
const glyphs = {
  darius: {
    P: '<path d="M10 27l4-5 4 5-4 5zm10-8 4-5 4 5-4 5zm10 8 4-5 4 5-4 5z" fill="currentColor"/><path d="m14 37 10-5 10 5M24 9v3"/>',
    Q: '<circle cx="24" cy="24" r="6"/><path d="M15 11a16 16 0 1 1-6 18m2-8-2 8 8-1" stroke-width="4"/><path d="m29 9 3 4m8 3-4 3m3 13-4-2"/>',
    W: '<path d="m11 12 13 17m4-13 7 9m-14 4 15 7M26 9l9 8" stroke-width="3"/><path d="m23 36-4 5m9-2v4m5-6 4 3" opacity=".62"/>',
    E: '<path d="M14 11v11q0 10 10 10h11m-5-5 5 5-5 5" stroke-width="3.5"/><circle cx="14" cy="10" r="3" fill="currentColor"/><path d="M23 12h12m-5-5 5 5-5 5" opacity=".56"/>',
    R: '<path d="m24 7 6 16-6 5-6-5z" fill="currentColor"/><path d="M10 35h28m-23-7-5 4m23-4 5 4m-19 8h10" stroke-width="2.5"/><path d="M24 29v3" stroke="#fff0f0"/>',
  },
  renekton: {
    P: '<path d="M9 32a15 15 0 0 1 30 0M13 27l-3-2m8-8-2-3m8 1v-4m7 6 2-3m4 13 3-2"/><path d="m24 30 9-9m-18 15h18" stroke-width="3"/><circle cx="24" cy="30" r="3" fill="currentColor"/>',
    Q: '<path d="M13 13q24-1 24 17l-9-4q-1-8-15-13zm23 21q-22 8-26-11l9 3q2 7 17 8z" fill="currentColor"/><circle cx="24" cy="24" r="3" stroke="#fff2ca"/>',
    W: '<path d="m13 29 9-16m-1 23 10-17m-1 19 8-13" stroke-width="4"/><path d="m10 18 4 1m10 2 5 1m7 13 4 2" opacity=".55"/>',
    E: '<path d="M8 34h7l13-20h11m-6-5 6 5-6 5M12 27l7-11h7m-11 23h7l10-15" stroke-width="2.6"/><circle cx="8" cy="34" r="2" fill="currentColor"/>',
    R: '<path d="M10 19q13-15 27-4m1 4q7 11-5 17m-4 3q-19 3-20-15" stroke-width="3"/><path d="m25 13 8 12-5 9h-8l-5-9z" opacity=".5"/><path d="m23 19-2 6 6 3 2-6z" fill="currentColor"/>',
  },
  camille: {
    P: '<path d="m24 8 14 7v10q-1 8-14 15-13-7-14-15V15z"/><path d="M24 15v18M17 19l7-4 7 4v6l-7 8-7-8z" fill="currentColor" fill-opacity=".32"/>',
    Q: '<path d="m14 34 11-19 2 6-13 13zm9 2 11-22 3 8-14 14z" fill="currentColor"/><path d="m9 28 4-3m16 12 5-4M19 10l5 2"/>',
    W: '<path d="M12 32l22-21q6 7 6 19z" fill="currentColor" fill-opacity=".19"/><path d="M28 17q6 6 6 13m-12-7q3 4 3 8"/><circle cx="12" cy="32" r="2" fill="currentColor"/>',
    E: '<path d="M10 37 27 17m-3-5 5 1 2 6m-4-2 9 17m-5-1 5 1 2-5" stroke-width="2.7"/><path d="M34 9h7M39 13h4M37 17h6" opacity=".63"/><circle cx="10" cy="37" r="3" fill="currentColor"/>',
    R: '<path d="m24 8 14 8v16l-14 8-14-8V16z" fill="currentColor" fill-opacity=".15"/><path d="m24 15 8 4v10l-8 4-8-4V19z" opacity=".65"/><circle cx="24" cy="24" r="4" fill="currentColor"/>',
  },
  ahri: {
    P: '<path d="M9 23a15 15 0 1 1 6 13M8 29l3 6 7-1"/><path d="M24 17v14m-7-7h14" stroke-width="4"/><path d="M24 8v4m12 11h5" opacity=".55"/>',
    Q: '<path d="M9 23q12-17 28-5m-8 0 8 0-3-7M39 26q-12 14-29 7m8-3-8 3 7 4"/><circle cx="26" cy="23" r="5" fill="currentColor" stroke="#f1fffb"/>',
    W: '<path d="M13 35a13 13 0 0 1 7-21m7-1a13 13 0 0 1 8 20m-4 4q-6 4-11 1" opacity=".58"/><circle cx="24" cy="12" r="4" fill="currentColor"/><circle cx="36" cy="34" r="4" fill="currentColor"/><circle cx="12" cy="34" r="4" fill="currentColor"/>',
    E: '<path d="M10 31q4-14 15-10m-7-4 7 4-7 5m19 6q-5-8-12-6" stroke-width="2.8"/><circle cx="34" cy="15" r="5" fill="currentColor"/><path d="m29 12-3-3m13 9 3 2" opacity=".63"/>',
    R: '<path d="m10 35 9-11 7 4 12-16m-7 1 7-1 1 7" stroke-width="3"/><path d="m9 26 5-7m8 20 4-5m4-15 3-4" opacity=".5"/><circle cx="19" cy="24" r="2.5" fill="currentColor"/><circle cx="26" cy="28" r="2.5" fill="currentColor"/>',
  },
  jayce: {
    P: '<path d="M10 24h8m12 0h8M19 13v22m10-22v22" stroke-width="3"/><path d="m24 11-2 7 4-2-2 7m0 2-2 7 4-2-2 7" stroke="#fff3bd"/>',
    Q: '<path d="M9 24h21m-19-6h13m-13 12h13" opacity=".66"/><circle cx="32" cy="24" r="8" fill="currentColor" fill-opacity=".34"/><path d="m32 18 4 6-4 6-4-6z" fill="currentColor"/>',
    W: '<path d="M10 14h19m-19 10h25m-25 10h19" stroke-width="3"/><path d="m29 11 5 3-5 3m6 4 5 3-5 3m-6 4 5 3-5 3" fill="currentColor"/>',
    E: '<path d="m11 17 10-6v26l-10-6zm16 0 10-6v26l-10-6z" fill="currentColor" fill-opacity=".13"/><path d="M12 24h26m-4-4 4 4-4 4" stroke="#fff3bd"/>',
    R: '<path d="M12 10h22l5 4-5 4H12z"/><path d="M24 20v10m-4-4 4 4 4-4" stroke-width="3"/><path d="M17 32h14v9H17z" fill="currentColor" opacity=".65"/>',
  },
  hammer: {
    Q: '<path d="M24 8v19m-6-5 6 5 6-5" stroke-width="3.5"/><path d="m10 34 14-5 14 5-14 5z" fill="currentColor" fill-opacity=".38"/><path d="m11 25 4 3m22-3-4 3m-14 13h10"/>',
    W: '<circle cx="24" cy="24" r="14" fill="currentColor" fill-opacity=".17"/><path d="m23 13-7 13h8l-1 9 9-14h-9z" fill="currentColor"/><path d="m8 16 3 2m28-2-3 2m3 14-3-2m-25 0-3 2"/>',
    E: '<path d="M12 12v24m2-12h21m-7-7 7 7-7 7" stroke-width="3"/><path d="M14 20l-4 4 4 4M22 15l4 2m-4 16 4-2" opacity=".59"/><circle cx="37" cy="24" r="4" fill="currentColor"/>',
    R: '<path d="M17 8h14v9H17z"/><path d="M24 19v10m-4-4 4 4 4-4" stroke-width="3"/><path d="M12 32h22l5 4-5 4H12z" fill="currentColor" opacity=".65"/>',
  },
  akali: {
    P: '<circle cx="24" cy="24" r="14" stroke-dasharray="5 3"/><path d="m15 33 17-17m-5-1 6 0 0 6" stroke-width="3"/><circle cx="24" cy="24" r="4" fill="currentColor"/>',
    Q: '<path d="m11 35 11-18m-3 18 11-22m-3 22 10-20" stroke-width="2.7"/><path d="M11 19q13-9 26-3" opacity=".58"/>',
    W: '<path d="M11 28q2-9 11-9 2-7 10-6 7 1 7 8 4 5-1 10H14q-6-1-3-3z" fill="currentColor" fill-opacity=".22"/><circle cx="20" cy="24" r="2.2" fill="currentColor"/><circle cx="28" cy="24" r="2.2" fill="currentColor"/>',
    E: '<path d="M10 34q9-6 17-14l-3-7 13-2-2 13-7-3"/><path d="m14 23 11 11" opacity=".65"/>',
    E2: '<path d="m11 36 22-22m-8-1 9 0 0 9" stroke-width="3.2"/><path d="m12 24 12-12m0 24 12-12" opacity=".52"/>',
    R: '<path d="m9 34 15-18 15 11m-5-5 5 5-7 2" stroke-width="3"/><circle cx="24" cy="16" r="3" fill="currentColor"/>',
    R2: '<path d="m9 26 28-8-16 17m-6-21 22 17" stroke-width="3"/><path d="m32 14 6 4-3 6" fill="currentColor"/>',
  },
  hwei: {
    P: '<path d="m14 36 14-14 6-10-10 6-14 14z" fill="currentColor" fill-opacity=".25"/><circle cx="31" cy="17" r="3" fill="currentColor"/><path d="M11 37q8-2 13 0 6 2 13-4" opacity=".6"/>',
    Q: '<path d="M24 10c7 8 10 14 10 19a10 10 0 0 1-20 0c0-5 3-11 10-19z" fill="currentColor" fill-opacity=".24"/><path d="M24 20c3 4 4 7 4 10a4 4 0 0 1-8 0c0-3 1-6 4-10z" fill="currentColor"/>',
    W: '<path d="M10 28q7-7 14 0t14 0M10 19q7-7 14 0t14 0" stroke-width="2.6"/><circle cx="24" cy="13" r="2.5" fill="currentColor"/>',
    E: '<path d="M10 24q14-12 28 0-14 12-28 0z" fill="currentColor" fill-opacity=".18"/><circle cx="24" cy="24" r="5" fill="currentColor"/><path d="m16 12 3 4m13-4-3 4"/>',
    R: '<circle cx="24" cy="24" r="14" stroke-dasharray="6 3"/><path d="M17 24q7-10 14 0t-14 0z" fill="currentColor" fill-opacity=".35"/><circle cx="24" cy="24" r="4" fill="currentColor"/>',
    QQ: '<path d="M10 26h18l8-6-4 9 4 5-10-3H10z" fill="currentColor" fill-opacity=".3"/><circle cx="29" cy="25" r="5" fill="currentColor"/>',
    QW: '<path d="M26 8 18 23h7l-4 15 11-16h-7z" fill="currentColor"/><path d="M11 35h26" stroke-width="2.6"/>',
    QE: '<path d="M10 34 22 14l5 9 4-6 7 17z" fill="currentColor" fill-opacity=".28"/><path d="M9 36h30" stroke-width="2.6"/>',
    WQ: '<path d="M10 30q14-14 28-4m-6-5 6 5-7 3M10 21q12-10 22-3" stroke-width="2.6"/>',
    WW: '<circle cx="24" cy="24" r="13" fill="currentColor" fill-opacity=".22"/><circle cx="24" cy="24" r="7" stroke-dasharray="4 3"/>',
    WE: '<circle cx="24" cy="12" r="4" fill="currentColor"/><circle cx="14" cy="31" r="4" fill="currentColor"/><circle cx="34" cy="31" r="4" fill="currentColor"/><path d="M24 16v7m-7 5 7-5 7 5" opacity=".55"/>',
    EQ: '<path d="M11 24h22m-6-6 7 6-7 6" stroke-width="3"/><circle cx="16" cy="24" r="5" fill="currentColor"/>',
    EW: '<path d="M10 24q14-11 28 0-14 11-28 0z"/><circle cx="24" cy="24" r="4" fill="currentColor"/><path d="M24 9v5m0 20v5" opacity=".6"/>',
    EE: '<path d="M12 14l6 8-6 8m24-16-6 8 6 8" stroke-width="3"/><path d="M18 22h12" stroke-dasharray="2 3"/>',
    WASH: '<path d="M13 13 35 35M35 13 13 35" stroke-width="3"/><circle cx="24" cy="24" r="13" opacity=".5"/>',
  },
  syndra: {
    P: '<circle cx="24" cy="24" r="8" fill="currentColor" fill-opacity=".4"/><path d="M11 18a15 15 0 0 1 26 0m0 12a15 15 0 0 1-26 0" opacity=".7"/>',
    Q: '<circle cx="24" cy="24" r="10" fill="currentColor" fill-opacity=".35"/><circle cx="24" cy="24" r="5" fill="currentColor"/><path d="M12 24a12 12 0 0 1 24 0" stroke-dasharray="3 3"/>',
    W: '<circle cx="24" cy="19" r="7" fill="currentColor" fill-opacity=".32"/><path d="M12 31q12-7 24 0M15 37q9-5 18 0" stroke-width="2.5"/>',
    E: '<path d="M10 34 26 12q10 8 10 22z" fill="currentColor" fill-opacity=".22"/><circle cx="29" cy="24" r="4" fill="currentColor"/><path d="m14 28 11-7"/>',
    R: '<circle cx="24" cy="13" r="4" fill="currentColor"/><circle cx="14" cy="23" r="4" fill="currentColor"/><circle cx="34" cy="23" r="4" fill="currentColor"/><circle cx="19" cy="34" r="4" fill="currentColor"/><circle cx="29" cy="34" r="4" fill="currentColor"/>',
  },
  irelia: {
    P: '<path d="m11 34 8-22 3 9-11 13zm9 2 8-24 3 10-11 14zm9-2 8-20 2 9-10 11z" fill="currentColor"/>',
    Q: '<path d="m10 36 25-25 2 8-19 19z" fill="currentColor"/><path d="m10 26 8-8m10 18 8-8" opacity=".6"/>',
    W: '<path d="m24 9 13 8v12q-2 7-13 11-11-4-13-11V17z" fill="currentColor" fill-opacity=".25"/><path d="m14 24 20-7m-20 9 20-7" stroke-width="2.5"/>',
    E: '<path d="m11 33 7-14 2 6zm26-18-7 14-2-6z" fill="currentColor"/><path d="M15 30 33 18" stroke-width="2.6" stroke-dasharray="3 3"/>',
    R: '<path d="M10 34 24 10 38 34m-14-14v18m-7-10v10m14-10v10" stroke-width="2.6"/>',
  },
  ekko: {
    P: '<circle cx="24" cy="24" r="14"/><path d="M17 17h14l-14 14h14" stroke-width="3"/>',
    Q: '<circle cx="24" cy="24" r="8" fill="currentColor" fill-opacity=".28"/><path d="M24 9v6m0 18v6M9 24h6m18 0h6m-25-11 4 4m12 12 4 4m0-20-4 4M18 30l-4 4" stroke-width="2.5"/>',
    W: '<circle cx="24" cy="24" r="14" fill="currentColor" fill-opacity=".18"/><path d="M24 14v10l7 5" stroke-width="2.8"/><path d="M11 18a14 14 0 0 1 26 0" opacity=".65"/>',
    E: '<path d="m9 33 13-14 5 5 11-11m-6-1h7v7" stroke-width="2.8"/><circle cx="14" cy="28" r="3" fill="currentColor"/>',
    R: '<path d="M13 18a13 13 0 1 1-1 11"/><path d="m10 13 3 7 7-3" stroke-width="2.6"/><path d="M24 17v8l5 3"/>',
  },
  talon: {
    P: '<path d="m13 14 9 19m5-21 8 19m-15 3 14-8" stroke-width="3"/><circle cx="24" cy="34" r="3" fill="currentColor"/>',
    Q: '<path d="m11 35 16-22 6 3-18 19z" fill="currentColor"/><path d="m26 11 10 3-4 9"/>',
    W: '<path d="m24 27-11-13 6 15zm0 0 0-18 4 17zm0 0 11-13-6 15z" fill="currentColor"/>',
    E: '<path d="M10 33q14-20 28 0m-6-4 6 4-6 4" stroke-width="2.8"/><path d="M12 37h24" opacity=".55"/>',
    R: '<circle cx="24" cy="24" r="14" stroke-dasharray="4 4"/><path d="m24 7 3 8h-6zm0 34-3-8h6zM7 24l8-3v6zm34 0-8 3v-6z" fill="currentColor"/>',
  },
  zed: {
    P: '<path d="M11 34 35 12m-21 1 21 21" stroke-width="3"/><circle cx="24" cy="24" r="4" fill="currentColor"/>',
    Q: '<path d="M24 9l4 11 11 4-11 4-4 11-4-11-11-4 11-4z" fill="currentColor" fill-opacity=".35"/><circle cx="24" cy="24" r="3" fill="currentColor"/>',
    W: '<circle cx="17" cy="20" r="5" fill="currentColor" fill-opacity=".4"/><path d="M10 36q7-10 14 0" fill="currentColor" fill-opacity=".35"/><circle cx="31" cy="20" r="5" stroke-dasharray="3 2"/><path d="M24 36q7-10 14 0" stroke-dasharray="3 2"/>',
    E: '<circle cx="24" cy="24" r="13" stroke-dasharray="10 5"/><path d="m15 15 18 18m-18 0 18-18" opacity=".6"/>',
    R: '<path d="m12 12 24 24M36 12 12 36" stroke-width="3.6"/><circle cx="24" cy="24" r="11" opacity=".55"/>',
  },
};

const palette = {
  darius:["#351126","#ffa3aa"], renekton:["#34201c","#ffd47e"],
  camille:["#162544","#9ef1f0"], ahri:["#192b47","#9af5ca"],
  jayce:["#222751","#acd9ff"], hammer:["#352441","#f6ce9a"],
  akali:["#13332e","#87f5be"], hwei:["#2c1f3d","#e6a2ef"],
  syndra:["#261942","#d3a4ff"], irelia:["#331e36","#f7bdd6"],
  ekko:["#15323b","#9affef"], talon:["#1a273d","#a9dcff"],
  zed:["#351624","#ff8da6"],
};

const hweiPalettes = {
  QQ:["#3d1a16","#ff8b5e"], QW:["#3d1a16","#ffbe78"], QE:["#3d1a16","#ff774f"],
  WQ:["#162f42","#78e0ff"], WW:["#162f42","#8cc8ff"], WE:["#162f42","#aef5ff"],
  EQ:["#2d1840","#cf8cff"], EW:["#2d1840","#e0a8ff"], EE:["#2d1840","#c678ff"],
  WASH:["#252736","#f0d898"],
};

function svgIcon([background,ink],markup) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">
    <defs><radialGradient id="back"><stop stop-color="${background}"/>
    <stop offset="1" stop-color="#101321"/></radialGradient></defs>
    <rect width="48" height="48" rx="5" fill="url(#back)"/>
    <rect x="2" y="2" width="44" height="44" rx="4" fill="none" stroke="${ink}" stroke-opacity=".27"/>
    <g fill="none" color="${ink}" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">${markup}</g>
  </svg>`;
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

const icons = new Map(Object.entries(glyphs).map(([id,skills])=>[id,
  Object.fromEntries(Object.entries(skills).map(([key,markup])=>[
    key,
    svgIcon((id==="hwei" && hweiPalettes[key]) || palette[id], markup),
  ])),
]));

const flash = svgIcon(["#332c23","#ffe599"],
  '<path d="m26 7-14 20h12l-3 14 16-22H25z" fill="currentColor"/><path d="M9 12h7m-7 5h4m24 16h3m-6 5h6" opacity=".57"/>');

export function abilityIcon(id,key,form=0) {
  const slot = String(key ?? "").toUpperCase();
  if (slot==="F") return flash;
  const skills = id!=="hammer" ? icons.get(id) : undefined;
  if (!skills) return undefined;
  if (id==="jayce" && form===1 && Object.hasOwn(icons.get("hammer"),slot)) return icons.get("hammer")[slot];
  return Object.hasOwn(skills,slot) ? skills[slot] : undefined;
}
