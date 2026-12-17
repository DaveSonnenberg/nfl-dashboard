"""Track the "DK +N vs mkt" signal: DraftKings' closing line vs the median of 3+ other books.

    python model/dk_mkt_track.py            # rebuilds model/dk_mkt_track.csv from history/props_lines_history.csv

One row per flagged player-game (|gap| >= 1.5 yards, or >= 0.5 receptions/carries), graded at DraftKings'
line and price. A signal to watch, not a betting rule: in 2023-26 closing lines, DK unders won 56-58%
when DK sat 1.5+ yards above the market (+2.7% ROI over all DK-higher lines, 2024 negative), and the
same test on lines 24 hours before kickoff broke even.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import odds as od            # noqa: E402
import props_model as pm     # noqa: E402

LINES = ROOT / "history" / "props_lines_history.csv"
OUT = ROOT / "model" / "dk_mkt_track.csv"
THRESH = {"rec_yards": 1.5, "rush_yards": 1.5, "pass_yards": 1.5, "receptions": 0.5, "carries": 0.5}
MIN_BOOKS = 3
STAT = {"rec_yards": "receiving_yards", "rush_yards": "rushing_yards", "pass_yards": "passing_yards",
        "receptions": "receptions", "carries": "carries"}


def flagged(L: pd.DataFrame) -> pd.DataFrame:
    L = L[L["game_type"] == "REG"].dropna(subset=["line", "over", "under"]).copy()
    L["market"] = L["market"].astype(str)
    L = L[L["market"].isin(THRESH)]
    po, _ = od.implied_no_vig(L["over"], L["under"])
    L["dist"] = np.abs(np.asarray(po, float) - 0.5)
    L = L.sort_values("dist").drop_duplicates(["game_id", "market", "book", "player_raw"])
    key = ["season", "week", "game_id", "market", "player_raw"]
    dk = L[L["book"] == "DraftKings"].set_index(key)[["line", "over", "under"]]
    oth = L[L["book"] != "DraftKings"].groupby(key).agg(mkt=("line", "median"), n_books=("book", "nunique"))
    X = dk.join(oth, how="inner").reset_index()
    X = X[X["n_books"] >= MIN_BOOKS]
    X["gap"] = X["line"] - X["mkt"]
    X = X[X["gap"].abs() >= X["market"].map(THRESH)]
    return X


def actuals(seasons: list[int]) -> pd.DataFrame:
    from nflcols import player_stats
    W = player_stats(seasons, ["player_display_name"] + list(STAT.values()))
    W = W[W["season_type"] == "REG"]
    rows = []
    for mk, c in STAT.items():
        rows.append(W[["season", "week", "player_display_name", c]].rename(
            columns={"player_display_name": "name", c: "actual"}).assign(market=mk))
    A = pd.concat(rows)
    A["key"] = A["name"].map(pm.norm_name)
    return A.drop_duplicates(["season", "week", "market", "key"])


def grade(X: pd.DataFrame, A: pd.DataFrame) -> pd.DataFrame:
    X = X.assign(key=X["player_raw"].map(pm.norm_name))
    X = X.merge(A[["season", "week", "market", "key", "actual"]], on=["season", "week", "market", "key"], how="left")
    dec_o, dec_u = od.american_to_decimal(X["over"]), od.american_to_decimal(X["under"])
    over, under = X["actual"] > X["line"], X["actual"] < X["line"]
    X["result"] = np.where(X["actual"].isna(), "", np.where(over, "over", np.where(under, "under", "push")))
    X["side"] = np.where(X["gap"] > 0, "under", "over")          # lean: fade DK's side of the market
    X["roi_lean"] = np.where(X["result"] == "", np.nan, np.where(X["result"] == "push", 0.0,
                             np.where(X["result"] == X["side"], np.where(X["side"] == "under", dec_u, dec_o) - 1, -1.0)))
    cols = ["season", "week", "game_id", "market", "player_raw", "line", "mkt", "gap", "n_books", "over", "under",
            "side", "actual", "result", "roi_lean"]
    return X[cols].sort_values(["season", "week", "game_id", "market", "player_raw"])


def summary(T: pd.DataFrame, season: int | None = None, markets=("rec_yards", "rush_yards")) -> dict:
    d = T[T["market"].isin(markets) & (T["side"] == "under") & T["roi_lean"].notna()]
    if season is not None:
        d = d[d["season"] == season]
    g = d[d["result"] != "push"]
    return {"n": len(d), "hit": float((g["result"] == "under").mean()) if len(g) else float("nan"),
            "roi": float(d["roi_lean"].mean()) if len(d) else float("nan")}


def main():
    L = pd.read_csv(LINES)
    X = flagged(L)
    T = grade(X, actuals(sorted(X["season"].unique().tolist())))
    T.to_csv(OUT, index=False)
    for s in sorted(T["season"].unique()):
        print(s, summary(T, s))
    print("all", summary(T))
    print(f"wrote {len(T)} rows -> {OUT}")
    return T


if __name__ == "__main__":
    main()
