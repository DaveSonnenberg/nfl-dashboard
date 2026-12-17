"""Track the "Heavy box D" signal (box.py) at DraftKings' closing main line.

    python model/box_track.py           # rebuilds model/box_track.csv from history/props_lines_history.csv

Rows (opponent in the top third for box tendency, pre-game value, net of opponents):
  heavy_box_rb_under  RB rushing yards, graded betting the DK under (the flag in the app).
  heavy_box_wr_over   WR receiving yards, graded betting the DK over (tracked only: +2.4% per sd vs the line in
                      2023-26, p = 0.11, overs lost money; not flagged until it shows more).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import box                   # noqa: E402
import odds as od            # noqa: E402
import props_model as pm     # noqa: E402

LINES = ROOT / "history" / "props_lines_history.csv"
OUT = ROOT / "model" / "box_track.csv"
SIGNALS = {"heavy_box_rb_under": ("rush_yards", "RB", "rushing_yards", "under"),
           "heavy_box_wr_over": ("rec_yards", "WR", "receiving_yards", "over")}


def dk_main(L: pd.DataFrame) -> pd.DataFrame:
    L = L[(L["game_type"] == "REG") & (L["book"] == "DraftKings")].dropna(subset=["line", "over", "under"]).copy()
    L["market"] = L["market"].astype(str)
    po, _ = od.implied_no_vig(L["over"], L["under"])
    L["dist"] = np.abs(np.asarray(po, float) - 0.5)
    return L.sort_values("dist").drop_duplicates(["game_id", "market", "player_raw"])


def stats(seasons: list[int]) -> pd.DataFrame:
    from nflcols import player_stats
    W = player_stats(seasons, ["player_display_name", "team", "position"] + [v[2] for v in SIGNALS.values()])
    W = W[W["season_type"] == "REG"].assign(key=lambda d: d["player_display_name"].map(pm.norm_name))
    return W.drop_duplicates(["season", "week", "key"])


def main(current_only: bool = False):
    """Rebuild model/box_track.csv. current_only: recompute the latest season and keep the saved rows for
    earlier ones (loads one season of play-by-play, small enough for Streamlit Cloud)."""
    L = dk_main(pd.read_csv(LINES))
    keep = pd.DataFrame()
    if current_only and OUT.exists():
        cur = int(L["season"].max())
        keep = pd.read_csv(OUT)
        keep = keep[keep["season"] < cur]
        L = L[L["season"] == cur]
    seasons = sorted(L["season"].unique().tolist())
    W = stats(seasons)
    B = box.history(seasons).rename(columns={"defteam": "opp"})
    rows = []
    for sig, (mk, pos, col, side) in SIGNALS.items():
        X = L[L["market"] == mk].assign(key=lambda d: d["player_raw"].map(pm.norm_name))
        X = X.merge(W[["season", "week", "key", "team", "position", col]].rename(columns={col: "actual"}),
                    on=["season", "week", "key"])
        X = X[X["position"] == pos]
        X["opp"] = np.where(X["team"] == X["home"], X["away"], X["home"])
        X = X.merge(B, on=["season", "week", "opp"])
        X = X[X["box"] >= box.HEAVY_BOX]
        dec = od.american_to_decimal(X[side])
        res = np.where(X["actual"] > X["line"], "over", np.where(X["actual"] < X["line"], "under", "push"))
        X = X.assign(signal=sig, side=side, result=res,
                     roi=np.where(res == "push", 0.0, np.where(res == side, dec - 1, -1.0)))
        rows.append(X)
    cols = ["signal", "season", "week", "game_id", "player_raw", "team", "opp", "box", "line", "over", "under",
            "side", "actual", "result", "roi"]
    T = pd.concat(rows)[cols]
    T["box"] = T["box"].round(3)
    T = pd.concat([keep, T], ignore_index=True).sort_values(["signal", "season", "week", "game_id", "player_raw"])
    T.to_csv(OUT, index=False)
    for (sig, s), d in T.groupby(["signal", "season"]):
        g = d[d["result"] != "push"]
        print(f"{sig} {s}: {len(d)} bets, {(g['result'] == d['side'].iloc[0]).mean():.1%} hit, {d['roi'].mean():+.1%} ROI")
    print(f"wrote {len(T)} rows -> {OUT}")
    return T


if __name__ == "__main__":
    main(current_only="--current" in sys.argv)
