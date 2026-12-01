import {surface,TEAM} from "./overlay.js";

function line(ctx,a,b) {
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
}

export function drawChart(canvas, frames, index, mode) {
  const [ctx,w,h] = surface(canvas);
  const left = 41, right = 15, top = 10, bottom = 18;
  const xf = Math.max(1,w-left-right), yf = h-top-bottom;
  const last = frames.at(-1);
  const duration = mode === "replay" ? last?.t || 1 : last?.limit || 60;
  const x = (t) => left + t/duration*xf;
  const y = (v) => top + (1-v)*yf;
  ctx.font = "11px ui-monospace,monospace";
  ctx.fillStyle = "#abb2bf";
  ctx.strokeStyle = "#3b4250";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const percent of [1,.5,0]) {
    ctx.fillText(`${Math.round(percent*100)}%`,left-6,y(percent)+4);
    line(ctx,[left,y(percent)],[w-right,y(percent)]);
  }
  ctx.textAlign = "center";
  for (let i=0;i<=4;i++) ctx.fillText(`${Math.round(duration*i/4)}s`,x(duration*i/4),h-1);
  for (let seat=0; seat < 2; seat++) {
    ctx.strokeStyle = TEAM[seat]; ctx.lineWidth = 1.65;
    ctx.beginPath();
    let any = false;
    for (const f of frames) {
      const win = f.policy?.[seat]?.win;
      if (typeof win !== "number") continue;
      if (!any) ctx.moveTo(x(f.t),y(win));
      else ctx.lineTo(x(f.t),y(win));
      any = true;
    }
    if (any) ctx.stroke();
  }
  const current = frames[index];
  if (current) {
    ctx.strokeStyle = "#bbc7d9"; ctx.lineWidth = 1;
    line(ctx,[x(current.t),top],[x(current.t),h-bottom]);
  }
  return {left,width:xf,duration};
}
