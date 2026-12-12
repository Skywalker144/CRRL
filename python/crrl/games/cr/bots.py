"""Match and browser opponents. Load the crforge bridge lazily."""

from importlib import import_module

from .catalog import CLASSIC_DECKS

BOT_MODULES = {
    "ScriptedBot": "crforge_env.scripted",
    "HeuristicBot": "crrl.games.cr.heuristic_bot",
    "PekkaBot": "crrl.games.cr.pekka_bot",
}


def available_bots(names):
    pekka = set(names) == set(CLASSIC_DECKS["pekka-bridge"])
    return tuple(name for name in BOT_MODULES if pekka or name != "PekkaBot")


def bot_class(name):
    if name not in BOT_MODULES:
        raise ValueError(f"Unknown CR bot {name!r}")
    return getattr(import_module(BOT_MODULES[name]), name)
