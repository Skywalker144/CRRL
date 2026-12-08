"""Write a portable, self-contained arena replay. The observer can inspect either hand."""

import base64
import gzip
from html import escape
import json
from ... import ROOT
from ...provenance import write_text


def write_replay(path, trace):
    encoded = base64.b64encode(
        gzip.compress(json.dumps(trace, separators=(",", ":")).encode(), mtime=0)
    ).decode()
    template = (ROOT / "web/cr/replay.html").read_text()
    template = template.replace("__REPLAY_TITLE__", escape(trace.get("title", "Gate 1 对战回放")))
    write_text(path, template.replace("__TRACE_GZIP__", encoded))


def visible_frame(arena, i, actions):
    s = arena.s
    blue = arena.v.observations[i, 0]
    r = s.entities(blue)
    cols = [
        s.entity[k]
        for k in (
            "id",
            "row",
            "side",
            "x",
            "y",
            "hp",
            "max_hp",
            "flags",
            "target",
            "deploy_ms",
            "kind",
        )
    ]
    seats = []
    for side in (0, 1):
        o = arena.v.observations[i, side]
        seats.append(
            [
                int(s.field(o, "elixir")),
                int(s.field(o, "elixir_reserved")),
                s.field(o, "hand_card").tolist(),
                int(s.field(o, "next_card")),
                int(actions[side]),
                int(s.field(o, "crowns")),
            ]
        )
    return [int(s.field(blue, "tick")), r[:, cols].tolist(), seats]


