"""Combat summaries from terminal native counters."""


def summarize(totals: dict[str, float], games: int) -> dict[str, float]:
    result = {name: value / games for name, value in totals.items()}
    pairs = [(f"q{i}_{quality}", f"q{i}_cast") for i in (1, 2, 3) for quality in ("hit", "sweet")]
    pairs += [("w_hit", "w_cast"), ("w_pull", "w_hit"), ("r_hp", "r_cast"), ("r_time", "r_cast")]
    for count, opportunities in pairs:
        if count in totals and totals.get(opportunities, 0):
            result[f"{count}_per_{opportunities}"] = totals[count] / totals[opportunities]
    # Derived tactical rates mirroring LOLRL monitoring dashboards.
    if "kill" in result:
        result["kill_rate"] = result["kill"]
        result["timeout_rate"] = 1.0 - result["kill"]
    if all(f"q{i}_cast" in totals for i in (1, 2, 3)):
        result["q_cast"] = sum(totals[f"q{i}_cast"] for i in (1, 2, 3)) / games
    e_total = sum(totals.get(k, 0.0) for k in ("e_early", "e_late", "e_defense", "e_other"))
    if e_total > 0:
        for k in ("e_early", "e_late", "e_defense", "e_other"):
            result[f"{k}_share"] = totals.get(k, 0.0) / e_total
    flash_total = totals.get("flash_offense", 0.0) + totals.get("flash_defense", 0.0)
    if flash_total > 0:
        result["flash_offense_share"] = totals.get("flash_offense", 0.0) / flash_total
        result["flash_defense_share"] = totals.get("flash_defense", 0.0) / flash_total
    return result
