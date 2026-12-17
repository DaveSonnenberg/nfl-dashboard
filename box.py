"""Defensive box-count tendency (FTN charting), net of opponent and situation.

Each defense's tendency to stack the box on early-down designed runs, after removing who it played
(offense fixed effects) and down / distance / shotgun / field position. Units: defenders in the box vs an
average defense (league sd ~0.16 across team-weeks in 2023-26).

Pre-game value for a week = this season through the previous week, shrunk toward last season's full value
(weight runs / (runs + 250)); last season alone until all 32 defenses and 1,500 runs are in.

Findings (2023-26 DraftKings closing lines, see the box-count notes in the README):
  * RB rushing yards fall below the line vs heavy-box defenses: about -5% per sd (p = 0.001),
    unders in the top third 56-57% at DK prices, positive 2023-25, flat in 2026.
  * Not a reaction to run-heavy offenses: the defense's own tendency (it persists season to season).
  * Receiving: offenses throw ~1 point more often vs heavy boxes, but WR/TE/RB receiving lines show no
    reliable edge (WR rec yds +2.4% per sd, p = 0.11). Tracked, not flagged.

    python box.py prior 2026      # writes model/box_prior.json from the 2026 season (run once a year)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT / "model" / "box_prior.json"

SHRINK_K = 250          # runs: weight on this season = runs / (runs + SHRINK_K)
MIN_RUNS = 1500         # league runs needed (with all 32 defenses) before this season counts
BOX_SD = 0.1565         # sd of the pre-game value, 2023-26 team-weeks
HEAVY_BOX = 0.0485      # top third of defenses (2023-26), the "Heavy box D" flag
BOX_B = -0.317          # RB rushing yards: mu *= exp(BOX_B * box), fit on 2024-25 model residuals (p = 0.016)

PBP_COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "rush_attempt",
            "qb_scramble", "down", "ydstogo", "shotgun", "yardline_100"]


def runs(pbp: pd.DataFrame, ftn: pd.DataFrame) -> pd.DataFrame:
    """Early-down designed runs (regular season) with FTN's defenders-in-the-box count."""
    p = pbp[(pbp["season_type"] == "REG") & (pbp["rush_attempt"] == 1) & (pbp["qb_scramble"] != 1)
            & pbp["down"].isin([1, 2])]
    f = ftn.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})[
        ["game_id", "play_id", "n_defense_box"]]
    f = f.assign(play_id=pd.to_numeric(f["play_id"], errors="coerce"))
    X = p.assign(play_id=pd.to_numeric(p["play_id"], errors="coerce")).merge(f, on=["game_id", "play_id"])
    X["n_defense_box"] = pd.to_numeric(X["n_defense_box"], errors="coerce")
    X = X.dropna(subset=["n_defense_box", "ydstogo", "shotgun", "yardline_100", "posteam", "defteam"])
    return X[X["n_defense_box"].between(4, 11)]


def _pbp_cols(season: int) -> pd.DataFrame:
    """Only the play-by-play columns box counts need (reading the whole file takes ~500 MB more memory)."""
    import polars as pl
    try:
        url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
        return pl.read_parquet(url, columns=PBP_COLS).to_pandas()
    except Exception:
        import nflreadpy as nfl
        return nfl.load_pbp([season]).select(PBP_COLS).to_pandas()


def load(season: int, pbp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Runs for one season from nflverse (FTN charting starts 2022)."""
    import nflreadpy as nfl
    if pbp is None:
        pbp = _pbp_cols(season)
    ftn = nfl.load_ftn_charting([season]).select(["nflverse_game_id", "nflverse_play_id", "n_defense_box"]).to_pandas()
    return runs(pbp[pbp["season"] == season], ftn)


def effects(X: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Defense effects (boxes vs average, run-weighted mean 0) from box ~ situation + offense + defense."""
    off = sorted(X["posteam"].unique()); dfn = sorted(X["defteam"].unique())
    cols = [np.ones(len(X)), (X["down"] == 2).to_numpy(float), X["ydstogo"].to_numpy(float),
            X["shotgun"].to_numpy(float), X["yardline_100"].to_numpy(float)]
    cols += [(X["posteam"] == t).to_numpy(float) for t in off[1:]]
    cols += [(X["defteam"] == t).to_numpy(float) for t in dfn[1:]]
    beta = np.linalg.lstsq(np.column_stack(cols), X["n_defense_box"].to_numpy(float), rcond=None)[0]
    e = pd.Series(np.r_[0.0, beta[-(len(dfn) - 1):]], index=dfn)
    n = X.groupby("defteam").size().reindex(dfn)
    return e - np.average(e, weights=n), n


def pregame(cur: pd.DataFrame, prior: pd.Series, week: int) -> pd.Series:
    """Each defense's value going into `week`: this season's weeks < week, shrunk toward `prior`."""
    c = cur[cur["week"] < week]
    teams = sorted(set(prior.index) | set(c["defteam"]))
    if c["defteam"].nunique() < 32 or len(c) < MIN_RUNS:
        return prior.reindex(teams).fillna(0.0)
    e, n = effects(c)
    w = n.reindex(teams).fillna(0) / (n.reindex(teams).fillna(0) + SHRINK_K)
    return w * e.reindex(teams).fillna(0) + (1 - w) * prior.reindex(teams).fillna(0)


def prior_effects(season: int) -> pd.Series:
    """Full-season effects for `season` (the prior for season + 1): model/box_prior.json, else computed."""
    try:
        J = json.loads(PRIOR.read_text())
        if int(J["season"]) == season:
            return pd.Series(J["effects"], dtype=float)
    except (OSError, ValueError, KeyError):
        pass
    return effects(load(season))[0]


def current(season: int, week: int, pbp: pd.DataFrame | None = None) -> pd.Series:
    """Defense -> box tendency going into `week` of `season` (empty Series if FTN is unavailable)."""
    try:
        return pregame(load(season, pbp), prior_effects(season - 1), week)
    except Exception:
        return pd.Series(dtype=float)


def history(seasons: list[int]) -> pd.DataFrame:
    """season, week, defteam, box: pre-game values for every week of `seasons` (for tracking)."""
    out, prev = [], prior_effects(min(seasons) - 1)
    for s in sorted(seasons):
        X = load(s)
        for w in range(1, int(X["week"].max()) + 2):
            v = pregame(X, prev, w)
            out.append(pd.DataFrame({"season": s, "week": w, "defteam": v.index, "box": v.to_numpy()}))
        prev = effects(X)[0]
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "prior":
        s = int(sys.argv[2])
        e, n = effects(load(s))
        PRIOR.write_text(json.dumps({"season": s, "effects": e.round(4).to_dict(), "runs": n.to_dict()}, indent=1))
        print(f"wrote {PRIOR} ({s}, {len(e)} defenses, {int(n.sum())} runs)")
    else:
        print(__doc__)
