"""Season-to-date defensive numbers for the Props table (regular season, this season's played games).

Rank 1st = toughest for the offense: allows the least (YPA, air yards, YAC, YPC, explosive runs) or brings the
most (sack+hit rate, blitz rate). nflverse has no pressure rate or yards after contact for current seasons
(participation data stops after 2025), so sack+hit rate and explosive-run rate stand in for them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet"
COLS = ["game_id", "play_id", "season_type", "defteam", "posteam", "pass_attempt", "sack", "qb_hit", "qb_dropback",
        "yards_gained", "air_yards", "yards_after_catch", "complete_pass", "receiver_player_id", "rush_attempt",
        "qb_scramble", "qb_kneel", "rusher_player_id", "two_point_attempt"]

# column -> (header, help, higher_is_tougher, format)
STATS = {
    "ypa": ("Opp YPA", "Passing yards per attempt the defense allows (sacks excluded)", False, "{:.1f}"),
    "sackhit": ("Opp sack+hit %", "Share of dropbacks ending in a sack or QB hit. Stand-in for pressure rate, "
                "which isn't in the free data for this season", True, "{:.0%}"),
    "blitz": ("Opp blitz %", "Share of charted dropbacks with 1+ blitzer (FTN charting)", True, "{:.0%}"),
    "adot": ("Opp air yds", "Average air yards per target the defense allows (how far downfield it gets thrown on)",
             False, "{:.1f}"),
    "yac": ("Opp YAC", "Average yards after the catch per completion the defense allows", False, "{:.1f}"),
    "ypc": ("Opp YPC", "Yards per carry the defense allows on non-QB runs", False, "{:.1f}"),
    "expl": ("Opp 10+ runs", "Share of non-QB runs going 10+ yards. Stand-in for yards after contact, which isn't "
             "in the free data", False, "{:.0%}"),
}
MARKET_STATS = {"pass_yards": ["ypa", "sackhit", "blitz"], "rec_yards": ["adot", "yac"], "receptions": ["adot", "yac"],
                "rush_yards": ["ypc", "expl"], "carries": ["ypc", "expl"]}


def _pbp(season: int) -> pd.DataFrame:
    import polars as pl
    try:
        return pl.read_parquet(PBP_URL.format(season), columns=COLS).to_pandas()
    except Exception:
        import nflreadpy as nfl
        return nfl.load_pbp([season]).select(COLS).to_pandas()


def compute(season: int, qb_ids: set[str] | None = None) -> pd.DataFrame:
    """One row per defense: the STATS columns plus <col>_rank (1 = toughest)."""
    return compute_all(season, qb_ids)[0]


def compute_all(season: int, qb_ids: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(season table by defense, per-game table by game_id + defteam with sackhit and blitz)."""
    import nflreadpy as nfl
    p = _pbp(season)
    p = p[(p["season_type"] == "REG") & (p["two_point_attempt"] != 1) & p["defteam"].notna()]
    att = p[(p["pass_attempt"] == 1) & (p["sack"] != 1)]
    db = p[p["qb_dropback"] == 1]
    tgt = att[att["receiver_player_id"].notna()]
    comp = att[att["complete_pass"] == 1]
    if qb_ids is None:
        r = nfl.load_rosters_weekly([season]).select(["gsis_id", "position"]).to_pandas()
        qb_ids = set(r.loc[r["position"] == "QB", "gsis_id"])
    run = p[(p["rush_attempt"] == 1) & (p["qb_scramble"] != 1) & (p["qb_kneel"] != 1)
            & ~p["rusher_player_id"].isin(qb_ids)]
    D = pd.DataFrame({
        "ypa": att.groupby("defteam")["yards_gained"].sum() / att.groupby("defteam").size(),
        "sackhit": db.assign(x=((db["sack"] == 1) | (db["qb_hit"] == 1)).astype(float)).groupby("defteam")["x"].mean(),
        "adot": tgt.groupby("defteam")["air_yards"].mean(),
        "yac": comp.groupby("defteam")["yards_after_catch"].mean(),
        "ypc": run.groupby("defteam")["yards_gained"].sum() / run.groupby("defteam").size(),
        "expl": run.assign(x=(run["yards_gained"] >= 10).astype(float)).groupby("defteam")["x"].mean(),
    })
    dbx = db.assign(x=((db["sack"] == 1) | (db["qb_hit"] == 1)).astype(float))
    G = pd.DataFrame({"sackhit": dbx.groupby(["game_id", "defteam"])["x"].mean()})
    try:
        f = nfl.load_ftn_charting([season]).select(["nflverse_game_id", "nflverse_play_id", "n_blitzers"]).to_pandas()
        f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        f["play_id"] = pd.to_numeric(f["play_id"], errors="coerce")
        b = db.assign(play_id=pd.to_numeric(db["play_id"], errors="coerce")).merge(f, on=["game_id", "play_id"])
        b = b[b["n_blitzers"].notna()]
        b = b.assign(x=(pd.to_numeric(b["n_blitzers"], errors="coerce") > 0).astype(float))
        D["blitz"] = b.groupby("defteam")["x"].mean()
        G["blitz"] = b.groupby(["game_id", "defteam"])["x"].mean()
    except Exception:
        D["blitz"] = np.nan
        G["blitz"] = np.nan
    for c, (_, _, tough_high, _) in STATS.items():
        D[c + "_rank"] = D[c].rank(ascending=not tough_high, method="min")
    return D, G.reset_index()


def text(D: pd.DataFrame, col: str, team) -> str:
    """'6.9 (12th)' for one defense, or '—'."""
    if team not in D.index or pd.isna(D.at[team, col]):
        return "—"
    k = int(D.at[team, col + "_rank"])
    suf = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{STATS[col][3].format(D.at[team, col])} ({k}{suf})"
