"""Game entry points which import only the selected simulator."""

from importlib import import_module

GAMES = ("lol", "cr", "lol_toplane")


def get_adapter(game_name: str):
    if game_name not in GAMES:
        raise ValueError(f"Unknown game {game_name!r}")
    return import_module(f".{game_name}.adapter", __name__).Adapter
