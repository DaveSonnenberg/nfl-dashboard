"""Read only the columns we need from nflverse weekly player stats (the full table costs ~300 MB of memory)."""
from __future__ import annotations

import pandas as pd

URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{}.parquet"


def player_stats(seasons: list[int], cols: list[str]) -> pd.DataFrame:
    import polars as pl
    cols = list(dict.fromkeys(["season", "week", "season_type"] + cols))
    try:
        return pl.concat([pl.read_parquet(URL.format(s), columns=cols) for s in seasons],
                         how="diagonal_relaxed").to_pandas()
    except Exception:
        import nflreadpy as nfl
        return nfl.load_player_stats(seasons).select(cols).to_pandas()
