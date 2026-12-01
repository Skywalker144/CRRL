"""Combat summaries from terminal native counters."""


def summarize(totals: dict[str, float], games: int) -> dict[str, float]:
    result = {name: value / games for name, value in totals.items()}
    pairs = [(f"q{i}_{quality}", f"q{i}_cast") for i in (1, 2, 3) for quality in ("hit", "sweet")]
    pairs += [("w_hit", "w_cast"), ("w_pull", "w_hit"), ("r_hp", "r_cast"), ("r_time", "r_cast")]
    for count, opportunities in pairs:
        if count in totals and totals.get(opportunities, 0):
            result[f"{count}_per_{opportunities}"] = totals[count] / totals[opportunities]
    return result
