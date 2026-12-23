"""Production projections for player props: receptions, receiving yards, carries,
rushing yards, passing yards — for every played game (history) and each team's
next unplayed game.

Same structure and tuned constants as the backtests in model/:
  receiving : team targets/g x target share (recency 0.8, 50-target prior, half
              of a missing teammate's share redistributed) x catch rate / yds per
              target (heavily shrunk), x spread/total/opponent-volume multipliers
  rushing   : team non-QB carries/g x carry share (recency 0.7, 10-carry prior,
              half redistribution) x shrunk YPC, x spread/total/opp carries/opp YPC
  passing   : team attempts/g x starter share x QB yards/attempt (whole season +
              half of last season + quarter of the one before), x spread/total/
              opp attempts allowed/opp YPA allowed
Every feature for a game uses only earlier games, the betting lines and who is
expected to play. Coefficients come from model/coefs.json (fit on 2023-2025).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

import box
import personnel
import weather

HERE = Path(__file__).parent
COEFS = HERE / "model" / "coefs.json"
DIST = HERE / "model" / "dist_specs.json"

# tuned constants (see model/*.py)
REC = dict(decay=0.8, k_share=50, k_cr=80, k_ypt=120, w_prior=0.5, alpha=0.5)
# Teammate-return adjustment: past games in which a teammate who is active NOW was absent get their
# share deflated (beta) and down-weighted (gamma), by D = sum of the absent-now-active teammates' shares.
# rec_beta=1 (model/rec_return_and_carries.py, Dec 2026): when a same-position teammate who's active now
# missed earlier games, a receiver's target share in those games is deflated by that teammate's share.
# Out of sample 2025-26: rec yds miss 25.36 -> 25.17 for affected players; DK rec yds +$140 at 5%+ edge.
# Rushing left off: fill-in RBs keep more work than their old role on average (adjustment over-corrects).
TM = dict(rec_beta=1.0, rec_gamma=0.0, rush_beta=0.0, rush_gamma=0.0, same_pos=True,
          rec_over=0.5, rush_over=0.75,
          snap_rec=0.0, snap_rush=0.0, snap_win=2,
          # v2 receiver redistribution (model/wr_out_backtest.py): missing WR targets split by position
          # (WR/TE/RB), WR part weighted by recent snaps; snap floor; efficiency cut with WRs out
          # backtest picked: snap weight 0.4, split 82/15/3, NO snap floor and NO efficiency cut (both hurt)
          rec_v2=True, wr_split=(0.82, 0.15, 0.03), snap_beta=0.4, snap_floor=0.0, floor_min_snap=0.40,
          eff_cut=(0.0, 0.0), cr_cut=(0.0, 0.0), eff_thr=(0.12, 0.30))  # snap_*: exponent on (recent snap% / longer-run snap%)  # backtest (model/teammate_return.py): rush 0.75 helps both seasons; rec no gain  # *_over: how much of an over-allocated room is scaled back
RUSH = dict(decay=0.7, k_share=10, k_ypc=40, w_prior=0.5, alpha=0.5,
            ypc_prior_games=4, ypc_half=5)   # YPC: last season worth 4 games, this season's games fade (half-life 5)
PASS = dict(decay_team=0.8, k_team=4, k_ypa=100, w_prior=0.5,
            ypa_prior_games=2, ypa_half=5)   # QB YPA: last season worth 2 games, half-life 5, two seasons ago dropped
# (model/eff_weighting.py: fit 2025, test 2026 - QB passing yds deviance -1.0%, RB rushing -0.2%;
#  receivers' catch rate / yds per target showed no gain, left as is)
QBR = dict(k_games=1, k_ypc=20)
# Players listed Questionable who play produce less than projected (2023-2026, receivers/RBs
# with prop-level usage: receptions x0.90, rec yds x0.92, carries x0.90, rush yds x0.88;
# 95% intervals exclude zero). QBs showed no effect (n=33). Applied to upcoming games only.
QUESTIONABLE_MULT = {"receptions": 0.91, "rec_yards": 0.92, "carries": 0.90, "rush_yards": 0.89}
# league constants from 2021-2022 (pre-backtest), used as shrinkage targets
POS_CR = {"WR": 0.632, "TE": 0.688, "RB": 0.772}
POS_YPT = {"WR": 7.91, "TE": 7.26, "RB": 5.74}
RB_YPC = 4.324
POS = ["WR", "TE", "RB", "FB"]
MARKETS = {
    "receptions": "Receptions", "rec_yards": "Receiving yards", "carries": "Rush attempts",
    "rush_yards": "Rushing yards", "pass_yards": "Passing yards",
}


# ==========================================================================
# helpers
# ==========================================================================
def _pos(p):
    return "RB" if p in ("RB", "FB") else p


def _decayed(df: pd.DataFrame, col: str, lam: float, keys: list[str]) -> np.ndarray:
    """Sum of earlier values in the group, each older game weighted lam^k."""
    out = np.zeros(len(df)); v = df[col].to_numpy(float)
    for idx in df.groupby(keys, sort=False).indices.values():
        a = 0.0
        for i in idx:
            out[i] = a; a = a * lam + v[i]
    return out


def _roster_adjusted(u: pd.DataFrame, stat: str, team_stat: str, lam: float, share: str,
                     beta: float, gamma: float, same_pos: bool) -> tuple[np.ndarray, np.ndarray]:
    """Decayed sums of `stat` and `team_stat` over each player's earlier games this season (like
    _decayed), where an earlier game h is adjusted for teammates who are active in the current game
    but were absent in h: D_h = sum of those teammates' current `share`; numerator * (1 - beta*D_h),
    weight * exp(-gamma*D_h). beta = gamma = 0 reproduces _decayed exactly."""
    n = len(u)
    num, den = np.zeros(n), np.zeros(n)
    pid = u["player_id"].to_numpy(); gid = u["game_id"].to_numpy(); team = u["team"].to_numpy()
    pos = u["pos"].fillna("RB").to_numpy(); sh = u[share].to_numpy(float)
    v = u[stat].to_numpy(float); tv = u[team_stat].to_numpy(float)
    # active set per (game, team): player -> (pos, current share)
    act = {}
    for i in range(n):
        act.setdefault((gid[i], team[i]), {})[pid[i]] = (pos[i], sh[i])
    for idx in u.groupby(["player_id", "season"], sort=False).indices.values():
        idx = sorted(idx, key=lambda i: (u.at[i, "week"]))
        for a, i in enumerate(idx):
            cur = act[(gid[i], team[i])]
            nn = dd = 0.0
            for b in range(a):
                h = idx[b]
                w = lam ** (a - 1 - b)
                D = 0.0
                if team[h] == team[i] and (beta or gamma):
                    prev = act.get((gid[h], team[h]), {})
                    for j, (pj, sj) in cur.items():
                        if j != pid[i] and j not in prev and (not same_pos or pj == pos[i]) and sj == sj:
                            D += sj
                    D = min(D, 0.9)
                w *= np.exp(-gamma * D)
                nn += w * v[h] * max(1 - beta * D, 0.0)
                dd += w * tv[h]
            num[i], den[i] = nn, dd
    return num, den


def norm_name(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


# ==========================================================================
# raw data
# ==========================================================================
def load_raw(seasons: list[int], current: int | None = None) -> dict:
    ps = (nfl.load_player_stats(seasons).filter(pl.col("season_type") == "REG")
          .select(["player_id", "player_display_name", "position", "season", "week", "game_id", "team",
                   "targets", "receptions", "receiving_yards", "carries", "rushing_yards",
                   "attempts", "passing_yards"]).to_pandas())
    sn = nfl.load_snap_counts([s for s in seasons if s >= min(seasons)]).filter(pl.col("game_type") == "REG").to_pandas()
    sch = nfl.load_schedules(seasons).filter(pl.col("game_type") == "REG").to_pandas()
    sch["fc_wind"] = np.nan
    sch["fc_rain"] = np.nan
    sch["fc_temp"] = np.nan
    if current is not None:  # nflverse leaves most current-season temps/winds blank; fill from play-by-play text
        pbp = None
        try:
            pbp = nfl.load_pbp([current]).select(list(dict.fromkeys(box.PBP_COLS + ["weather"]))).to_pandas()
            wtxt = pbp[["game_id", "weather"]].drop_duplicates()
            sch = weather.fill_from_text(sch, wtxt)
            w = wtxt.drop_duplicates("game_id").set_index("game_id")["weather"]
            outdoor = sch["roof"].fillna("").isin(["outdoors", "open"])
            sch["precip"] = np.where(outdoor, weather.precip_from_text(sch["game_id"].map(w)), "")
        except Exception:
            pass
    if current is not None:  # forecast wind/rain for upcoming games (Open-Meteo; neutral if unreachable)
        try:
            fc = weather.forecast(sch[sch["season"] == current])
            sch["fc_wind"] = sch["game_id"].map(lambda g: fc.get(g, {}).get("wind", np.nan))
            sch["fc_rain"] = sch["game_id"].map(lambda g: fc.get(g, {}).get("rain", np.nan))
            sch["fc_temp"] = sch["game_id"].map(lambda g: fc.get(g, {}).get("temp", np.nan))
        except Exception:
            pass
    players = nfl.load_players().select(["gsis_id", "pfr_id", "display_name", "position"]).to_pandas()
    inj = rost = None
    if current is not None:
        try:
            inj = nfl.load_injuries([current]).to_pandas()
        except Exception:
            inj = None
        try:  # weekly rosters: reserve lists (IR, PUP, NFI, suspended), cut, retired
            rost = nfl.load_rosters_weekly([current]).select(
                ["season", "week", "team", "gsis_id", "position", "status", "status_description_abbr"]).to_pandas()
        except Exception:
            rost = None
    try:  # OverTheCap contract positions (separates edge rushers from off-ball LBs) for personnel.py
        contracts = nfl.load_contracts().select(["gsis_id", "position", "year_signed"]).to_pandas()
    except Exception:
        contracts = None
    box_def = pd.Series(dtype=float)
    if current is not None:  # each defense's box-count tendency going into the next week (FTN charting)
        played = sch[(sch["season"] == current) & sch["home_score"].notna()]["week"]
        box_def = box.current(current, int(played.max()) + 1 if len(played) else 1,
                              pbp.drop(columns="weather") if pbp is not None else None)
    return {"ps": ps, "sn": sn, "sch": sch, "players": players, "inj": inj, "rost": rost, "contracts": contracts,
            "box": box_def}


def _games(sch: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game with lines from the team's view."""
    a = sch[["game_id", "season", "week", "gameday", "home_team", "away_team", "spread_line", "total_line",
             "result", "home_qb_id", "away_qb_id"]].copy()
    a["roof"] = sch["roof"].to_numpy() if "roof" in sch else None
    a["precip"] = sch["precip"].to_numpy() if "precip" in sch else ""
    hs = sch["home_score"].to_numpy(float) if "home_score" in sch else np.full(len(sch), np.nan)
    as_ = sch["away_score"].to_numpy(float) if "away_score" in sch else np.full(len(sch), np.nan)
    pw = weather.played_wind(sch).to_numpy()
    fw = sch["fc_wind"].to_numpy(float) if "fc_wind" in sch else np.full(len(sch), np.nan)
    played = sch["result"].notna().to_numpy()
    a["wind"] = np.where(played, pw, fw)
    a["home_rest"] = sch["home_rest"].to_numpy(float) if "home_rest" in sch else np.nan
    a["away_rest"] = sch["away_rest"].to_numpy(float) if "away_rest" in sch else np.nan
    a["wind_x"] = weather.wind_x(a["wind"])
    pt = weather.played_temp(sch).to_numpy() if "temp" in sch else np.full(len(sch), np.nan)
    ft = sch["fc_temp"].to_numpy(float) if "fc_temp" in sch else np.full(len(sch), np.nan)
    a["temp"] = np.where(played, pt, ft)
    a["cold_x"] = weather.cold_x(a["temp"])
    # rain: forecast chance for upcoming games; observed 1/0 for played games only when supplied (fitting)
    obs = sch["rain_obs"].to_numpy(float) if "rain_obs" in sch else np.zeros(len(sch))
    fr = sch["fc_rain"].to_numpy(float) if "fc_rain" in sch else np.full(len(sch), np.nan)
    a["rain_x"] = np.nan_to_num(np.where(played, obs, fr), nan=0.0)
    h = a.rename(columns={"home_team": "team", "away_team": "opp", "home_qb_id": "qb_id"}).assign(
        home=True, team_score=hs, opp_score=as_)
    w = a.rename(columns={"away_team": "team", "home_team": "opp", "away_qb_id": "qb_id"}).assign(
        home=False, team_score=as_, opp_score=hs)
    g = pd.concat([h, w], ignore_index=True).drop(columns=["away_qb_id", "home_qb_id"], errors="ignore")
    g["team_spread"] = np.where(g["home"], -g["spread_line"], g["spread_line"])  # negative = favored
    g["rest"] = np.where(g["home"], g["home_rest"], g["away_rest"])       # days since last game
    g["opp_rest"] = np.where(g["home"], g["away_rest"], g["home_rest"])
    g = g.drop(columns=["home_rest", "away_rest"])
    g["played"] = g["result"].notna()
    return g


def next_games(sch: pd.DataFrame) -> pd.DataFrame:
    g = _games(sch)
    up = g[~g["played"]].sort_values(["gameday", "week"])
    return up.drop_duplicates("team")


# ==========================================================================
# player-game universe (history + upcoming)
# ==========================================================================
def candidates(raw: dict) -> pd.DataFrame:
    """Players the upcoming projections would include (before any Out removals)."""
    raw2 = {**raw, "manual_out": (), "inj": None, "inj_ret": raw.get("inj")}
    u, _ = _universe(raw2, True)
    return u[u["upcoming"]][["player_id", "name", "position", "team"]]


def _universe(raw: dict, include_upcoming: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    ps, sn, players = raw["ps"], raw["sn"], raw["players"]
    pfr2gsis = players.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
    sn = sn[sn["position"].isin(POS) & (sn["offense_snaps"] > 0)].copy()
    sn["player_id"] = sn["pfr_player_id"].map(pfr2gsis)
    sn = sn.dropna(subset=["player_id"])
    u = sn[["game_id", "season", "week", "team", "player_id", "player", "position", "offense_pct"]].copy()
    stats_cols = ["targets", "receptions", "receiving_yards", "carries", "rushing_yards"]
    u = u.merge(ps[["player_id", "game_id", "player_display_name"] + stats_cols], on=["player_id", "game_id"], how="left")
    u[stats_cols] = u[stats_cols].fillna(0)
    u["name"] = u["player_display_name"].fillna(u["player"])
    u = u.drop(columns=["player_display_name", "player"])
    u["upcoming"] = False
    u["returning"] = False
    u["inj_status"] = None

    # team-game totals (all positions; non-QB carries)
    tt = ps.groupby(["game_id", "team"]).agg(team_targets=("targets", "sum"), team_att=("attempts", "sum"),
                                             team_pyds=("passing_yards", "sum")).reset_index()
    nq = (ps[ps["position"] != "QB"].groupby(["game_id", "team"])
          .agg(team_carries=("carries", "sum"), team_rush_yds=("rushing_yards", "sum")).reset_index())
    G = _games(raw["sch"]).merge(tt, on=["game_id", "team"], how="left").merge(nq, on=["game_id", "team"], how="left")
    try:  # missing starters by unit (own OL, opposing defense): played games from snaps, upcoming from injuries
        G = G.merge(personnel.missing(raw, G), on=["game_id", "team"], how="left")
    except Exception:
        pass
    for f in personnel.FEATURES:
        G[f] = G[f].fillna(0) if f in G else 0.0
    for c in ["team_targets", "team_att", "team_pyds", "team_carries", "team_rush_yds"]:
        G[c] = G[c].fillna(0)

    if include_upcoming:
        cur = raw["sch"]["season"].max()
        up = next_games(raw["sch"][raw["sch"]["season"] == cur])
        rows, excluded, returning = [], [], set()
        inj = raw.get("inj")
        for r in up.itertuples(index=False):
            hist = u[(u["team"] == r.team) & (u["season"] == cur)]
            if hist.empty:  # no games yet this season: last season's regulars on this team
                hist = u[(u["team"] == r.team) & (u["season"] == cur - 1)]
                recent = hist.groupby("player_id").size()
                cand = recent[recent >= 4].index
                base = hist.drop_duplicates("player_id", keep="last")
            else:
                last_weeks = sorted(hist["week"].unique())[-3:]
                cand = set(hist[hist["week"].isin(last_weeks)]["player_id"].unique())
                base = hist.drop_duplicates("player_id", keep="last")
                # returning from injury: played earlier this season, missed the last 3 games, and is on this
                # week's injury report as anything but Out/Doubtful (returners show up there; backtest:
                # model/returners.py cut teammates' carry error ~27% in those games)
                ir = raw.get("inj_ret", raw.get("inj"))
                if ir is not None and len(ir):
                    rep = ir[(ir["season"] == cur) & (ir["week"] == r.week) & (ir["team"] == r.team)
                             & ~ir["report_status"].isin(["Out", "Doubtful"])]
                    back = set(rep["gsis_id"]) & set(hist["player_id"]) - cand
                    cand |= back
                    returning |= back
            b = base[base["player_id"].isin(cand)][["player_id", "name", "position"]].copy()
            # drop players who have since moved to another team (traded, or cut and signed elsewhere):
            # latest weekly-roster team this season, else the team of their latest game this season
            moved_to = {}
            rst = raw.get("rost")
            if rst is not None and len(rst):
                rt = rst[(rst["season"] == cur) & (rst["week"] <= r.week)].sort_values("week")
                moved_to = rt.drop_duplicates("gsis_id", keep="last").set_index("gsis_id")["team"].to_dict()
            lg = u[(u["season"] == cur) & (u["week"] < r.week)].sort_values("week")
            last_game_team = lg.drop_duplicates("player_id", keep="last").set_index("player_id")["team"].to_dict()
            team_now = b["player_id"].map(lambda p: moved_to.get(p, last_game_team.get(p, r.team)))
            b = b[team_now.eq(r.team).to_numpy()]
            status = {}
            if inj is not None and len(inj):
                ii = inj[(inj["season"] == cur) & (inj["week"] == r.week) & (inj["team"] == r.team)]
                status = dict(zip(ii["gsis_id"], ii["report_status"]))
            b["inj_status"] = b["player_id"].map(status).astype(object)
            rost = raw.get("rost")
            if rost is not None and len(rost):  # latest roster status this season up to this week
                rr = rost[(rost["season"] == cur) & (rost["week"] <= r.week)].sort_values("week")
                last = rr.drop_duplicates("gsis_id", keep="last").set_index("gsis_id")["status"]
                off = b["player_id"].map(last).isin(["RES", "CUT", "RET", "EXE"]).to_numpy()
                b.loc[off & ~b["inj_status"].isin(["Out"]).to_numpy(), "inj_status"] = "IR/reserve"
            manual = b["player_id"].isin(raw.get("manual_out", ()))
            b.loc[manual, "inj_status"] = "Out (you)"
            is_out = b["inj_status"].isin(["Out", "Out (you)", "IR/reserve"])
            excluded.append(b[is_out].assign(team=r.team))
            b = b[~is_out]
            b = b.assign(game_id=r.game_id, season=cur, week=r.week, team=r.team, offense_pct=np.nan,
                         upcoming=True, returning=b["player_id"].isin(returning), **{c: 0.0 for c in stats_cols})
            rows.append(b)
        if rows:
            u = pd.concat([u, pd.concat(rows, ignore_index=True)], ignore_index=True)
        raw["excluded"] = pd.concat(excluded, ignore_index=True) if excluded else pd.DataFrame()
    G = G[G["played"] | G["game_id"].isin(u.loc[u["upcoming"], "game_id"])]
    u = u.merge(G[["game_id", "team", "opp", "home", "team_spread", "total_line", "team_targets", "team_carries",
                   "wind", "wind_x", "rain_x", "temp", "cold_x", "rest", "opp_rest"] + personnel.FEATURES],
                on=["game_id", "team"], how="left")
    u["pos"] = u["position"].map(_pos)
    return u, G


# ==========================================================================
# team & opponent context
# ==========================================================================
def _team_context(G: pd.DataFrame) -> pd.DataFrame:
    G = G.sort_values(["team", "season", "week"]).reset_index(drop=True)
    g = G.groupby(["team", "season"])
    out = G[["game_id", "team", "opp", "season", "week", "played"]].copy()
    for col, key, k in [("team_targets", "tpg", 4), ("team_carries", "cpg", 4)]:
        played = G[col].where(G["played"], 0)
        cum = played.groupby([G["team"], G["season"]]).cumsum() - played
        n = G["played"].astype(int).groupby([G["team"], G["season"]]).cumsum() - G["played"].astype(int)
        pm = G[G["played"]].groupby(["team", "season"])[col].mean().rename("p").reset_index(); pm["season"] += 1
        p = G[["team", "season"]].merge(pm, on=["team", "season"], how="left")["p"]
        lg = G[G["played"]].groupby("season")[col].mean()
        lgv = G["season"].map(lg.shift(1)).fillna(lg.mean())
        prior = 0.5 * p.fillna(lgv).to_numpy() + 0.5 * lgv.to_numpy()
        out["est_team_" + key] = (cum.to_numpy() + k * prior) / (n.to_numpy() + k)
        out["lg_" + key] = lgv.to_numpy()
    # passing attempts: recency-weighted
    Gp = G.assign(att=G["team_att"].where(G["played"], 0), one=G["played"].astype(float))
    d_att = _decayed(Gp, "att", PASS["decay_team"], ["team", "season"])
    d_n = _decayed(Gp, "one", PASS["decay_team"], ["team", "season"])
    pm = G[G["played"]].groupby(["team", "season"])["team_att"].mean().rename("p").reset_index(); pm["season"] += 1
    p = G[["team", "season"]].merge(pm, on=["team", "season"], how="left")["p"]
    lg = G[G["played"]].groupby("season")["team_att"].mean(); lga = G["season"].map(lg.shift(1)).fillna(lg.mean())
    out["est_team_att"] = (d_att + PASS["k_team"] * (0.5 * p.fillna(lga) + 0.5 * lga).to_numpy()) / (d_n + PASS["k_team"])
    out["lg_att"] = lga.to_numpy()
    lgy = G[G["played"]].groupby("season")["team_pyds"].sum() / G[G["played"]].groupby("season")["team_att"].sum()
    out["lg_ypa"] = G["season"].map(lgy.shift(1)).fillna(lgy.mean()).to_numpy()
    lgr = G[G["played"]].groupby("season")["team_rush_yds"].sum() / G[G["played"]].groupby("season")["team_carries"].sum()
    out["lg_ypc"] = G["season"].map(lgr.shift(1)).fillna(lgr.mean()).to_numpy()

    # what each DEFENSE allowed in earlier games (offense rows where opp == defense)
    Dd = G.rename(columns={"opp": "defteam"}).sort_values(["defteam", "season", "week"]).reset_index(drop=True)
    pl_ = Dd["played"].astype(int)
    grp = [Dd["defteam"], Dd["season"]]
    cnt = pl_.groupby(grp).cumsum() - pl_
    dd = Dd[["game_id", "defteam", "season"]].copy()
    for c in ["team_targets", "team_carries", "team_rush_yds", "team_att", "team_pyds"]:
        v = Dd[c].where(Dd["played"], 0)
        dd["d_" + c] = v.groupby(grp).cumsum() - v
    dd["d_n"] = cnt
    pv = Dd[Dd["played"]].groupby(["defteam", "season"]).agg(pa=("team_att", "sum"), pn=("team_att", "size"),
                                                            py=("team_pyds", "sum")).reset_index(); pv["season"] += 1
    dd = dd.merge(pv, on=["defteam", "season"], how="left").fillna({"pa": 0, "pn": 0, "py": 0})
    out = out.merge(dd.drop(columns="season"), left_on=["game_id", "opp"], right_on=["game_id", "defteam"], how="left")
    out["opp_tgt_ratio"] = ((out["d_team_targets"] + 6 * out["lg_tpg"]) / (out["d_n"] + 6)) / out["lg_tpg"]
    out["opp_car_ratio"] = ((out["d_team_carries"] + 6 * out["lg_cpg"]) / (out["d_n"] + 6)) / out["lg_cpg"]
    out["opp_ypc_ratio"] = ((out["d_team_rush_yds"] + 150 * out["lg_ypc"]) / (out["d_team_carries"] + 150)) / out["lg_ypc"]
    out["opp_att_ratio"] = ((out["d_team_att"] + out["pa"] / 3 + 6 * out["lg_att"]) / (out["d_n"] + out["pn"] / 3 + 6)) / out["lg_att"]
    out["opp_ypa_ratio"] = ((out["d_team_pyds"] + out["py"] / 3 + 250 * out["lg_ypa"])
                            / (out["d_team_att"] + out["pa"] / 3 + 250)) / out["lg_ypa"]
    # plain per-game numbers for display
    out["opp_pass_yds_pg"] = out["d_team_pyds"] / out["d_n"].replace(0, np.nan)
    out["opp_rush_yds_pg"] = out["d_team_rush_yds"] / out["d_n"].replace(0, np.nan)
    out["opp_targets_pg"] = out["d_team_targets"] / out["d_n"].replace(0, np.nan)
    out["opp_carries_pg"] = out["d_team_carries"] / out["d_n"].replace(0, np.nan)
    out["opp_ypc"] = out["d_team_rush_yds"] / out["d_team_carries"].replace(0, np.nan)
    out["opp_ypa"] = out["d_team_pyds"] / out["d_team_att"].replace(0, np.nan)
    return out.drop(columns=["defteam", "opp", "season", "week", "played"])


# ==========================================================================
# receiving + rushing features
# ==========================================================================
def _redistribute(u: pd.DataFrame, k: float = 60) -> np.ndarray:
    """Target share after accounting for who is missing.

    For each team-game: the team's usual target share by position (earlier games
    this season, shrunk toward league) minus what the active players at that
    position normally get = targets 'missing' at that position. Half of that
    (alpha) goes to active teammates at the same position, in proportion to their
    shares; half of any remaining shortfall is spread across everyone. If the
    actives already add up to more than the team total, all are scaled down.
    Backtest (model/redistribute.py): beats proportional-to-everyone by ~2% in
    games with a teammate out."""
    a = REC["alpha"]
    tg = (u.assign(pos=u["pos"].fillna("RB"))
          .groupby(["season", "week", "game_id", "team", "pos"])["targets"].sum().unstack("pos").fillna(0))
    tg = tg.join(u.groupby(["season", "week", "game_id", "team"])["team_targets"].first()).reset_index()
    tg = tg.sort_values(["team", "season", "week"])
    for p in ["WR", "TE", "RB"]:
        if p not in tg:
            tg[p] = 0.0
    lg = {p: tg[p].sum() / max(tg["team_targets"].sum(), 1) for p in ["WR", "TE", "RB"]}
    gg = tg.groupby(["team", "season"])
    ctt = gg["team_targets"].cumsum() - tg["team_targets"]
    S = []
    for p in ["WR", "TE", "RB"]:
        cum = gg[p].cumsum() - tg[p]
        S.append(tg[["game_id", "team"]].assign(pos=p, S_pos=((cum + k * lg[p]) / (ctt + k)).to_numpy()))
    S = pd.concat(S)
    x = u[["game_id", "team", "pos", "est_tshare"]].merge(S, on=["game_id", "team", "pos"], how="left")
    x["S_pos"] = x["S_pos"].fillna(0)
    x["act_pos"] = x.groupby(["game_id", "team", "pos"])["est_tshare"].transform("sum")
    x["act_tot"] = x.groupby(["game_id", "team"])["est_tshare"].transform("sum")
    x["miss_pos"] = (x["S_pos"] - x["act_pos"]).clip(lower=0)
    per_pos = x.drop_duplicates(["game_id", "team", "pos"]).groupby(["game_id", "team"])["miss_pos"].sum()
    x = x.merge(per_pos.rename("miss_pos_sum").reset_index(), on=["game_id", "team"], how="left")
    miss_tot = (0.995 - x["act_tot"]).clip(lower=0)
    rest = (miss_tot - x["miss_pos_sum"]).clip(lower=0)
    over = (x["act_tot"] - 0.995).clip(lower=0)
    sh = x["est_tshare"]
    out = (sh + a * (x["miss_pos"] * sh / x["act_pos"].replace(0, np.nan)).fillna(0)
           + a * rest * sh / x["act_tot"] - TM["rec_over"] * sh * over / x["act_tot"])
    return out.to_numpy()


def _redistribute_v2(u: pd.DataFrame, k: float = 60) -> tuple[np.ndarray, np.ndarray]:
    """Target share v2. Missing share by position (team's usual position share minus actives'):
    missing WR share goes WR/TE/RB per TM['wr_split'] (league pattern when a key WR is out); the WR part
    is split by est_tshare + snap_beta * recent snap share (backups who take the snaps get the targets);
    missing TE/RB share as in v1. WRs at 40%+ recent snaps get at least snap_floor * snap share. Returns
    (share, missing WR share) - the second drives the efficiency cut."""
    a = REC["alpha"]
    tg = (u.assign(pos=u["pos"].fillna("RB"))
          .groupby(["season", "week", "game_id", "team", "pos"])["targets"].sum().unstack("pos").fillna(0))
    tg = tg.join(u.groupby(["season", "week", "game_id", "team"])["team_targets"].first()).reset_index()
    tg = tg.sort_values(["team", "season", "week"])
    for p in ["WR", "TE", "RB"]:
        if p not in tg:
            tg[p] = 0.0
    lg = {p: tg[p].sum() / max(tg["team_targets"].sum(), 1) for p in ["WR", "TE", "RB"]}
    gg = tg.groupby(["team", "season"])
    ctt = gg["team_targets"].cumsum() - tg["team_targets"]
    S = []
    for p in ["WR", "TE", "RB"]:
        cum = gg[p].cumsum() - tg[p]
        S.append(tg[["game_id", "team"]].assign(pos=p, S_pos=((cum + k * lg[p]) / (ctt + k)).to_numpy()))
    S = pd.concat(S)
    x = u[["game_id", "team", "pos", "est_tshare", "snap_l2"]].merge(S, on=["game_id", "team", "pos"], how="left")
    x["pos"] = x["pos"].fillna("RB")
    x["S_pos"] = x["S_pos"].fillna(0)
    x["snap_l2"] = x["snap_l2"].fillna(0)
    key = ["game_id", "team"]
    x["act_pos"] = x.groupby(key + ["pos"])["est_tshare"].transform("sum")
    x["miss_pos"] = (x["S_pos"] - x["act_pos"]).clip(lower=0)
    mp = x.drop_duplicates(key + ["pos"]).pivot_table(index=key, columns="pos", values="miss_pos", aggfunc="first").fillna(0)
    for p in ["WR", "TE", "RB"]:
        if p not in mp:
            mp[p] = 0.0
    x = x.join(mp[["WR", "TE", "RB"]].add_prefix("m_"), on=key)
    sh = x["est_tshare"].to_numpy(float)
    pos = x["pos"].to_numpy()
    add = np.zeros(len(x))
    fw, ft, fr = TM["wr_split"]
    # missing WR share -> WRs (snap-weighted), TEs and RBs (share-proportional)
    wgt = np.where(pos == "WR", sh + TM["snap_beta"] * x["snap_l2"].to_numpy(float), 0.0)
    x["_w"] = wgt
    wsum = x.groupby(key)["_w"].transform("sum").to_numpy(float)
    add += np.where(pos == "WR", fw * x["m_WR"] * np.divide(wgt, wsum, out=np.zeros_like(wgt), where=wsum > 0), 0)
    for p, f in [("TE", ft), ("RB", fr)]:
        # TEs: split evenly among TEs who play (20%+ snaps) - star TEs gain little when a WR is out;
        # RBs: in proportion to share
        if p == "TE":
            ps = np.where((pos == "TE") & (x["snap_l2"].to_numpy(float) >= 0.2), 1.0, 0.0)
        else:
            ps = np.where(pos == p, sh, 0.0)
        x["_p"] = ps
        psum = x.groupby(key)["_p"].transform("sum").to_numpy(float)
        add += f * x["m_WR"].to_numpy(float) * np.divide(ps, psum, out=np.zeros_like(ps), where=psum > 0)
    # missing TE / RB share: v1 rule (alpha to same position, proportional)
    for p in ["TE", "RB"]:
        same = pos == p
        ap = x["act_pos"].to_numpy(float)
        add += np.where(same, a * x[f"m_{p}"].to_numpy(float) * np.divide(sh, ap, out=np.zeros_like(sh), where=ap > 0), 0)
    out = sh + add
    # snap floor for WRs
    sl2 = x["snap_l2"].to_numpy(float)
    flo = np.where((pos == "WR") & (sl2 >= TM["floor_min_snap"]), TM["snap_floor"] * sl2, 0.0)
    out = np.maximum(out, flo)
    # keep the team total at or under ~1
    x["_o"] = out
    tot = x.groupby(key)["_o"].transform("sum").to_numpy(float)
    over = np.clip(tot - 0.995, 0, None)
    out = out - TM["rec_over"] * out * over / np.where(tot > 0, tot, 1)
    return out, x["m_WR"].to_numpy(float)


def _player_features(u: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    u = u.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    g = u.groupby(["player_id", "season"])
    for c in ["targets", "receptions", "receiving_yards", "carries", "rushing_yards", "team_targets", "team_carries"]:
        u["c_" + c] = g[c].cumsum() - u[c]
    u["c_g"] = g.cumcount()
    u["l4_targets"] = g["targets"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    u["l4_receptions"] = g["receptions"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    u["l4_receiving_yards"] = g["receiving_yards"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    u["l4_carries"] = g["carries"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    u["l4_rushing_yards"] = g["rushing_yards"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    u["d_tgt"] = _decayed(u, "targets", REC["decay"], ["player_id", "season"])
    u["d_tt"] = _decayed(u, "team_targets", REC["decay"], ["player_id", "season"])
    u["d_car"] = _decayed(u, "carries", RUSH["decay"], ["player_id", "season"])
    u["d_tc"] = _decayed(u, "team_carries", RUSH["decay"], ["player_id", "season"])

    hist = u[~u["upcoming"]]
    ps = hist.groupby(["player_id", "season"]).agg(
        p_g=("game_id", "size"), p_tgt=("targets", "sum"), p_rec=("receptions", "sum"),
        p_yds=("receiving_yards", "sum"), p_tt=("team_targets", "sum"), p_car=("carries", "sum"),
        p_ryds=("rushing_yards", "sum"), p_tc=("team_carries", "sum"), p_team=("team", "last")).reset_index()
    ps["season"] += 1
    u = u.merge(ps, on=["player_id", "season"], how="left")
    for c in ["p_g", "p_tgt", "p_rec", "p_yds", "p_tt", "p_car", "p_ryds", "p_tc"]:
        u[c] = u[c].fillna(0)
    has = u["p_g"] >= 4

    # ---- receiving
    p_share = (u["p_tgt"] / u["p_tt"].replace(0, np.nan)).where(has)
    fb = np.where(u["pos"] == "WR", 0.08, 0.06)
    prior = p_share.fillna(pd.Series(fb, index=u.index))
    kp = np.where(has, REC["k_share"], 25)
    u["est_tshare"] = (u["d_tgt"] + kp * prior) / (u["d_tt"] + kp)
    # snap-share trend: last `snap_win` games' snap% vs recency-weighted snap% (both before this game)
    sp = u["offense_pct"].astype(float)
    one = pd.Series(np.where(sp.notna() & ~u["upcoming"], 1.0, 0.0), index=u.index)
    u["_sp"] = sp.fillna(0).where(~u["upcoming"], 0)
    u["_one"] = one
    d_sp = _decayed(u, "_sp", 0.85, ["player_id", "season"])
    d_n = _decayed(u, "_one", 0.85, ["player_id", "season"])
    rec_sp = g["offense_pct"].transform(lambda x: x.shift(1).rolling(TM["snap_win"], min_periods=1).mean())
    long_sp = d_sp / np.where(d_n > 0, d_n, np.nan)
    u["snap_trend"] = ((rec_sp + 0.05) / (long_sp + 0.05)).clip(0.4, 2.5).fillna(1.0)
    u = u.drop(columns=["_sp", "_one"])
    if TM["rec_beta"] or TM["rec_gamma"]:
        nt, dt = _roster_adjusted(u, "targets", "team_targets", REC["decay"], "est_tshare",
                                  TM["rec_beta"], TM["rec_gamma"], TM["same_pos"])
        u["est_tshare"] = (nt + kp * prior) / (dt + kp)
    if TM["snap_rec"]:
        u["est_tshare"] = u["est_tshare"] * u["snap_trend"] ** TM["snap_rec"]
    u["snap_l2"] = g["offense_pct"].transform(lambda x: x.shift(1).rolling(2, min_periods=1).mean())
    if TM["rec_v2"]:
        u["tshare_adj"], u["wr_missing"] = _redistribute_v2(u)
    else:
        u["tshare_adj"] = _redistribute(u)
        u["wr_missing"] = 0.0
    w = REC["w_prior"]
    n = u["c_targets"] + w * u["p_tgt"]
    u["est_cr"] = (u["c_receptions"] + w * u["p_rec"] + REC["k_cr"] * u["pos"].map(POS_CR)) / (n + REC["k_cr"])
    u["est_ypt"] = (u["c_receiving_yards"] + w * u["p_yds"] + REC["k_ypt"] * u["pos"].map(POS_YPT)) / (n + REC["k_ypt"])
    if TM["rec_v2"]:  # receiving efficiency falls with key WRs out (whole team)
        wm = u.groupby(["game_id", "team"])["wr_missing"].transform("max").fillna(0)
        lvl = np.where(wm >= TM["eff_thr"][1], 1, np.where(wm >= TM["eff_thr"][0], 0, -1))
        cut = np.select([lvl == 1, lvl == 0], [TM["eff_cut"][1], TM["eff_cut"][0]], 0.0)
        crc = np.select([lvl == 1, lvl == 0], [TM["cr_cut"][1], TM["cr_cut"][0]], 0.0)
        u["est_ypt"] = u["est_ypt"] * (1 - cut)
        u["est_cr"] = u["est_cr"] * (1 - crc)

    # ---- rushing
    c_share = (u["p_car"] / u["p_tc"].replace(0, np.nan)).where(has)
    fbr = np.where(u["pos"] == "RB", 0.10, 0.005)
    prior_r = c_share.fillna(pd.Series(fbr, index=u.index))
    kr = np.where(has, RUSH["k_share"], 20)
    u["est_cshare"] = (u["d_car"] + kr * prior_r) / (u["d_tc"] + kr)
    if TM["rush_beta"] or TM["rush_gamma"]:
        nc, dc = _roster_adjusted(u, "carries", "team_carries", RUSH["decay"], "est_cshare",
                                  TM["rush_beta"], TM["rush_gamma"], TM["same_pos"])
        u["est_cshare"] = (nc + kr * prior_r) / (dc + kr)
    if TM["snap_rush"]:
        u["est_cshare"] = u["est_cshare"] * u["snap_trend"] ** TM["snap_rush"]
    totr = u.groupby(["game_id", "team"])["est_cshare"].transform("sum")
    ar = np.where(totr > 1, TM["rush_over"], RUSH["alpha"])
    u["cshare_adj"] = u["est_cshare"] * (1 + ar * (1.0 / totr - 1))
    lam = 0.5 ** (1 / RUSH["ypc_half"])
    dcar = _decayed(u, "carries", lam, ["player_id", "season"])
    dryd = _decayed(u, "rushing_yards", lam, ["player_id", "season"])
    sc = np.clip(RUSH["ypc_prior_games"] / u["p_g"].replace(0, np.nan), 0, 1).fillna(0)
    u["est_ypc"] = (dryd + sc * u["p_ryds"] + RUSH["k_ypc"] * RB_YPC) / (dcar + sc * u["p_car"] + RUSH["k_ypc"])

    # teammate-out signal (share of this team's season-to-date targets/carries not on the field)
    act_t = u.groupby(["game_id", "team"])["est_tshare"].transform("sum")
    u["vacated_tgt"] = (1 - act_t).clip(lower=0)

    # team totals can't exceed what the players we project actually get (the rest goes to a WR5/TE3/RB3 or
    # a QB catch/carry): target shares capped at CAP_T, carry shares at CAP_C, scaling everyone down in
    # proportion (model/team_consistency.py: fixed a ~5% over-projection of receptions and receiving yards).
    for col, cap in [("tshare_adj", CAP_T), ("cshare_adj", CAP_C)]:
        tot = u.groupby(["game_id", "team"])[col].transform("sum")
        u[col] = u[col] * np.where(tot > cap, cap / tot.where(tot > 0, 1), 1.0)

    u = u.merge(T, on=["game_id", "team"], how="left")
    u["E_tgt"] = u["tshare_adj"] * u["est_team_tpg"]
    u["E_car0"] = u["cshare_adj"] * u["est_team_cpg"]
    u["tot_c"] = u["total_line"] - 44.5
    u["new_team"] = u["p_team"].notna() & (u["p_team"] != u["team"]) & (u["c_g"] < 4)
    u["role"] = assign_roles(u)
    return u


ROLE_ORDER = ["WR1", "WR2", "WR3", "WR4", "TE1", "TE2", "RB"]
CAP_T = 0.991   # share of team targets that go to players we project (2025 average)
CAP_C = 0.963   # share of team carries (non-QB) that go to players we project


def assign_roles(u: pd.DataFrame) -> pd.Series:
    """Pre-game role within each team-game among players expected to play:
    WR1-WR4 (4th+ = WR4) and TE1-TE2 by target share; RB1/RB2 by carry share.
    Upcoming games use shares after ruled-out players are removed, so roles move up."""
    rk_t = u.groupby(["game_id", "team", "pos"])["tshare_adj"].rank(ascending=False, method="first")
    rk_c = u.groupby(["game_id", "team", "pos"])["cshare_adj"].rank(ascending=False, method="first")
    return pd.Series(np.select(
        [u["pos"] == "WR", u["pos"] == "TE", u["pos"] == "RB"],
        ["WR" + rk_t.clip(upper=4).fillna(4).astype(int).astype(str),
         "TE" + rk_t.clip(upper=2).fillna(2).astype(int).astype(str),
         "RB" + rk_c.clip(upper=2).fillna(2).astype(int).astype(str)], default=u["pos"].fillna("")), index=u.index)


def defense_by_role(P: pd.DataFrame, G: pd.DataFrame, season: int) -> pd.DataFrame:
    """Per defense, this season so far: targets / receptions / yards allowed per game
    to each role (WR1-4, TE1-2, RB = all backs), plus rank (1 = allows the least, i.e. toughest)."""
    h = P[(~P["upcoming"]) & (P["season"] == season)].copy()
    h["drole"] = np.where(h["role"].str.startswith("RB"), "RB", h["role"])
    agg = h.groupby(["opp", "drole"])[["targets", "receptions", "receiving_yards"]].sum()
    n = G[G["played"] & (G["season"] == season)].groupby("opp").size()  # games each defense has played
    agg = agg.div(n, level="opp", axis=0).unstack("drole").fillna(0)
    agg = agg.reindex(columns=pd.MultiIndex.from_product([["targets", "receptions", "receiving_yards"], ROLE_ORDER]),
                      fill_value=0)
    ranks = agg.rank(ascending=True, method="min")
    ranks.columns = pd.MultiIndex.from_tuples([(f"rank_{a}", b) for a, b in ranks.columns])
    return pd.concat([agg, ranks], axis=1)


# ==========================================================================
# passing features
# ==========================================================================
def _qb_features(raw: dict, G: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    ps = raw["ps"]
    qb_all = ps[ps["attempts"] > 0][["player_id", "player_display_name", "game_id", "season", "week", "team",
                                     "attempts", "passing_yards"]]
    Q = G[["game_id", "season", "week", "team", "opp", "qb_id", "played", "team_spread", "total_line", "team_att",
           "wind", "wind_x", "rain_x", "temp", "cold_x", "rest", "opp_rest"] + personnel.FEATURES].copy()
    nxt = next_games(raw["sch"][raw["sch"]["season"] == raw["sch"]["season"].max()])
    keep_next = set(zip(nxt["team"], nxt["game_id"]))
    Q = Q[Q["played"].to_numpy() | np.array([(t, g) in keep_next for t, g in zip(Q["team"], Q["game_id"])], dtype=bool)]
    # upcoming starter missing in schedule -> last game's starter
    last = (Q[Q["played"]].sort_values(["season", "week"]).groupby("team")["qb_id"].last())
    Q["qb_id"] = Q["qb_id"].fillna(Q["team"].map(last))
    # starting QB you've ruled out -> the team's backup starts (most career attempts among its active QBs)
    out_ids = set(raw.get("manual_out", ()))
    swap = (~Q["played"]) & Q["qb_id"].isin(out_ids)
    raw["qb_out"] = pd.DataFrame(columns=["player_id", "team"])
    if swap.any():
        att = qb_all.groupby("player_id")["attempts"].sum()
        rost = raw.get("rost")
        cur_r = (rost[rost["season"] == rost["season"].max()].sort_values("week").drop_duplicates("gsis_id", keep="last")
                 if rost is not None and len(rost) and "position" in rost else pd.DataFrame())
        def backup(team):
            if cur_r.empty:
                return np.nan
            c = cur_r[(cur_r["team"] == team) & (cur_r["position"] == "QB") & (cur_r["status"] == "ACT")
                      & ~cur_r["gsis_id"].isin(out_ids)]["gsis_id"]
            return max(c, key=lambda i: att.get(i, 0)) if len(c) else np.nan
        raw["qb_out"] = pd.DataFrame({"player_id": Q.loc[swap, "qb_id"].to_numpy(), "team": Q.loc[swap, "team"].to_numpy()})
        Q.loc[swap, "qb_id"] = [backup(t) for t in Q.loc[swap, "team"]]
        Q = Q[Q["qb_id"].notna()]
    Q = Q.merge(qb_all[["player_id", "game_id", "attempts", "passing_yards"]].rename(columns={"player_id": "qb_id"}),
                on=["qb_id", "game_id"], how="left")
    Q[["attempts", "passing_yards"]] = Q[["attempts", "passing_yards"]].fillna(0)
    Q = Q[(~Q["played"]) | (Q["attempts"] > 0)].copy()  # listed starter who never threw = voided prop
    names = qb_all.drop_duplicates("player_id", keep="last").set_index("player_id")["player_display_name"]
    pnames = raw["players"].drop_duplicates("gsis_id").set_index("gsis_id")["display_name"]
    Q["name"] = Q["qb_id"].map(names).fillna(Q["qb_id"].map(pnames))

    # QB history: all his passing before this game (this season) + last two seasons
    A = qb_all.sort_values(["player_id", "season", "week"])
    cum = A.groupby(["player_id", "season"])[["attempts", "passing_yards"]].cumsum()
    A = A.assign(c_att=cum["attempts"] - A["attempts"], c_yds=cum["passing_yards"] - A["passing_yards"],
                 c_g=A.groupby(["player_id", "season"]).cumcount())
    tot = A.groupby(["player_id", "season"]).agg(s_att=("attempts", "sum"), s_yds=("passing_yards", "sum"),
                                                  s_g=("attempts", "size")).reset_index()
    Q = Q.merge(A[["player_id", "game_id", "c_att", "c_yds", "c_g"]].rename(columns={"player_id": "qb_id"}),
                on=["qb_id", "game_id"], how="left")
    # upcoming game: season-to-date = full season so far
    cur_tot = tot.rename(columns={"player_id": "qb_id"})
    Q = Q.merge(cur_tot.rename(columns={"s_att": "cs_att", "s_yds": "cs_yds", "s_g": "cs_g"}), on=["qb_id", "season"], how="left")
    up = ~Q["played"]
    for a, b in [("c_att", "cs_att"), ("c_yds", "cs_yds"), ("c_g", "cs_g")]:
        Q.loc[up, a] = Q.loc[up, b]
    for k, sfx in [(1, "1"), (2, "2")]:
        t = cur_tot.assign(season=cur_tot["season"] + k).rename(columns={"s_att": "a" + sfx, "s_yds": "y" + sfx, "s_g": "g" + sfx})
        Q = Q.merge(t, on=["qb_id", "season"], how="left")
    for c in ["c_att", "c_yds", "c_g", "a1", "y1", "g1", "a2", "y2", "g2"]:
        Q[c] = Q[c].fillna(0)
    Q = Q.merge(T[["game_id", "team", "est_team_att", "lg_ypa", "opp_att_ratio", "opp_ypa_ratio",
                   "opp_pass_yds_pg", "opp_ypa"]], on=["game_id", "team"], how="left")
    hist_att = Q["c_att"] + Q["a1"] + Q["a2"]
    prior = Q["lg_ypa"] * np.where(hist_att >= 300, 1.0, 0.93)
    # this season's starts fade (half-life PASS["ypa_half"]); last season worth PASS["ypa_prior_games"] games
    o = Q.sort_values(["qb_id", "season", "week"]).assign(_a=lambda d: d["attempts"].fillna(0).where(d["played"], 0),
                                                         _y=lambda d: d["passing_yards"].fillna(0).where(d["played"], 0))
    lam = 0.5 ** (1 / PASS["ypa_half"])
    dA = pd.Series(_decayed(o, "_a", lam, ["qb_id", "season"]), index=o.index).reindex(Q.index)
    dY = pd.Series(_decayed(o, "_y", lam, ["qb_id", "season"]), index=o.index).reindex(Q.index)
    s1 = np.clip(PASS["ypa_prior_games"] / Q["g1"].replace(0, np.nan), 0, 1).fillna(0)
    Q["est_ypa"] = (dY + s1 * Q["y1"] + PASS["k_ypa"] * prior) / (dA + s1 * Q["a1"] + PASS["k_ypa"])
    sh = (Q[Q["played"]]["attempts"] / Q[Q["played"]]["team_att"].replace(0, np.nan)).groupby(Q[Q["played"]]["season"]).mean()
    Q["est_share"] = Q["season"].map(sh.shift(1)).fillna(sh.mean() if len(sh) else 0.945)
    Q["E_pass0"] = Q["est_team_att"] * Q["est_share"] * Q["est_ypa"]
    Q["tot_c"] = Q["total_line"] - 44.5
    Q["ypg_season"] = Q["c_yds"] / Q["c_g"].replace(0, np.nan)
    Q["att_pg_season"] = Q["c_att"] / Q["c_g"].replace(0, np.nan)
    Q["hist_att"] = hist_att
    Q = Q.sort_values(["qb_id", "season", "week"]).reset_index(drop=True)
    Q["l4_pass_yds"] = Q.groupby(["qb_id", "season"])["passing_yards"].transform(
        lambda x: x.shift(1).rolling(4, min_periods=1).mean())

    # ---- QB rushing (backtest model/qb_rush.py): his carries per start this season,
    # shrunk toward his last two seasons (worth up to 8 games), x shrunk QB YPC
    qr = ps[ps["position"] == "QB"][["player_id", "game_id", "season", "carries", "rushing_yards"]]
    Q = Q.merge(qr.drop(columns="season").rename(columns={"player_id": "qb_id"}), on=["qb_id", "game_id"], how="left")
    Q[["carries", "rushing_yards"]] = Q[["carries", "rushing_yards"]].fillna(0)
    gq = Q.groupby(["qb_id", "season"])
    Q["c_qcar"] = gq["carries"].cumsum() - Q["carries"]
    Q["c_qyds"] = gq["rushing_yards"].cumsum() - Q["rushing_yards"]
    Q["c_qg"] = gq.cumcount()
    tq = qr.groupby(["player_id", "season"]).agg(g=("game_id", "size"), car=("carries", "sum"),
                                                 yds=("rushing_yards", "sum")).reset_index()
    for k in (1, 2):
        t = tq.assign(season=tq["season"] + k).rename(columns={"player_id": "qb_id", "g": f"qg{k}", "car": f"qc{k}", "yds": f"qy{k}"})
        Q = Q.merge(t, on=["qb_id", "season"], how="left")
    for c in ["qg1", "qc1", "qy1", "qg2", "qc2", "qy2"]:
        Q[c] = Q[c].fillna(0)
    pl_ = Q[Q["played"]]
    lg_cpg = pl_.groupby("season")["carries"].mean()
    lg_ypc = pl_.groupby("season")["rushing_yards"].sum() / pl_.groupby("season")["carries"].sum()
    lgc = Q["season"].map(lg_cpg.shift(1)).fillna(lg_cpg.mean() if len(lg_cpg) else 4.0)
    lgy = Q["season"].map(lg_ypc.shift(1)).fillna(lg_ypc.mean() if len(lg_ypc) else 4.5)
    pg_ = Q["qg1"] + 0.5 * Q["qg2"]
    prior = ((Q["qc1"] + 0.5 * Q["qc2"]) / pg_.replace(0, np.nan)).where(Q["qg1"] + Q["qg2"] >= 6).fillna(lgc)
    pw = pg_.clip(upper=8)
    Q["E_qcar"] = (Q["c_qcar"] + (QBR["k_games"] + pw) * prior) / (Q["c_qg"] + QBR["k_games"] + pw)
    Q["est_qypc"] = ((Q["c_qyds"] + Q["qy1"] + 0.5 * Q["qy2"] + QBR["k_ypc"] * lgy)
                     / (Q["c_qcar"] + Q["qc1"] + 0.5 * Q["qc2"] + QBR["k_ypc"]))
    Q["qcar_pg_season"] = Q["c_qcar"] / Q["c_qg"].replace(0, np.nan)
    Q["qrush_pg_season"] = Q["c_qyds"] / Q["c_qg"].replace(0, np.nan)
    gq = Q.groupby(["qb_id", "season"])
    Q["l4_qcar"] = gq["carries"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    Q["l4_qrush"] = gq["rushing_yards"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    return Q


# ==========================================================================
# apply coefficients
# ==========================================================================
def _mult(df, coefs, cols):
    """exp(sum b * x), with *_ratio columns entering as logs."""
    z = np.zeros(len(df))
    for c, b in zip(cols, coefs):
        x = df[c].to_numpy(float)
        if c.endswith("_ratio"):  # missing/zero ratio -> neutral (1.0)
            z += b * np.log(np.where(np.isfinite(x) & (x > 0), x, 1.0))
        else:  # missing spread/total -> neutral (pick'em, 44.5 total)
            z += b * np.where(np.isfinite(x), x, 0.0)
    return np.exp(z)


SPEC = {  # market: (base column(s), multiplier columns)
    "receptions": (["E_tgt", "est_cr"], ["team_spread", "tot_c", "opp_tgt_ratio"]),
    "rec_yards": (["E_tgt", "est_ypt"], ["team_spread", "tot_c", "opp_tgt_ratio"]),
    "carries": (["E_car0"], ["team_spread", "tot_c", "opp_car_ratio"]),
    "rush_yards": (["E_car0", "est_ypc"], ["team_spread", "tot_c", "opp_car_ratio", "opp_ypc_ratio"]),
    "pass_yards": (["E_pass0"], ["team_spread", "tot_c", "opp_att_ratio", "opp_ypa_ratio"]),
    "qb_carries": (["E_qcar"], ["team_spread", "tot_c"]),
    "qb_rush_yards": (["E_qcar", "est_qypc"], ["team_spread", "tot_c"]),
}


_WX_PATH = Path(__file__).parent / "model" / "weather.json"
_wx = json.loads(_WX_PATH.read_text()) if _WX_PATH.exists() else {}
WIND = _wx.get("wind", {}) if "wind" in _wx else _wx   # market -> b per mph over 10 (capped)
RAIN = _wx.get("rain", {})                              # market -> b per unit chance of rain
COLD = _wx.get("cold", {})                              # market -> b per 10F below 50F (outdoor)
WX = {"wind_x": WIND, "rain_x": RAIN, "cold_x": COLD}


def wind_mult(df: pd.DataFrame, market: str) -> np.ndarray:
    """Weather multiplier (wind, rain, cold; all zero for non-outdoor games)."""
    z = np.zeros(len(df))
    for col, tbl in WX.items():
        b = tbl.get(market, 0.0)
        if b and col in df:
            z += b * df[col].fillna(0).to_numpy(float)
    return np.exp(z)


_PERS_PATH = Path(__file__).parent / "model" / "personnel.json"
PERS = json.loads(_PERS_PATH.read_text()).get("coefs", {}) if _PERS_PATH.exists() else {}


def personnel_mult(df: pd.DataFrame, market: str) -> np.ndarray:
    """Missing-starter multiplier. Keys 'market|group' (group WR/TE, RB or QB by the row's position)."""
    if not PERS or not any(f in df for f in personnel.FEATURES):
        return np.ones(len(df))
    pos = df["pos"].fillna("RB").to_numpy() if "pos" in df else np.full(len(df), "QB")
    grp = np.where(np.isin(pos, ["WR", "TE"]), "WR/TE", np.where(pos == "RB", "RB", "QB"))
    if market in ("pass_yards", "qb_carries", "qb_rush_yards"):
        grp = np.full(len(df), "QB")
    z = np.zeros(len(df))
    for g in ["WR/TE", "RB", "QB"]:
        tbl = PERS.get(f"{market}|{g}", {})
        m = grp == g
        for f, b in tbl.items():
            if f in df and m.any():
                z[m] += b * df[f].fillna(0).to_numpy(float)[m]
    return np.exp(z)


# Receiving yards vs opponent pass-defense efficiency: the same yards-per-attempt-allowed ratio the QB
# projection uses (model/rec_def_eff2.py, fit 2024-25: elasticity 0.36, e.g. 0.87 ratio -> -4.9%).
REC_DEF_B = 0.36

# QB pass yds vs his receivers (Dec 2026 backtest, fit 2024-25, graded on 2025-26 DK lines):
# gap = log(team's summed receiver rec-yds projection / QB pass-yds projection); QB mu x exp(B * (gap - C)).
# Out of sample: pass-yds Brier 0.2547 -> 0.2543, QB bets at 5%+ edge -22.3 -> -11.4 units ($1 flat).
# Adjusting receivers the other way was tested and dropped (cut the profitable rec-yds unders).
# backup QB's 3rd+ start for the team this season (not the season's primary starter): his receivers ran above
# projection (fit 2023-25; beat DK-line Brier in 2024-26 by more than the same factor on primary-QB games)
BACKUP_QB_REC = {"rec_yards": 1.05, "receptions": 1.018}
QB_GAP_B = 0.556
QB_GAP_C = 0.013


def def_eff_mult(df: pd.DataFrame, market: str) -> np.ndarray:
    if market != "rec_yards" or "opp_ypa_ratio" not in df:
        return np.ones(len(df))
    r = df["opp_ypa_ratio"].to_numpy(float)
    return np.where(np.isfinite(r), np.clip(r, 0.6, 1.5) ** REC_DEF_B, 1.0)


def apply(df: pd.DataFrame, market: str, coefs: list[float]) -> np.ndarray:
    base_cols, mcols = SPEC[market]
    base = np.prod([df[c].to_numpy(float) for c in base_cols], axis=0)
    return (base * _mult(df, coefs, mcols) * wind_mult(df, market) * personnel_mult(df, market)
            * def_eff_mult(df, market))


def fit_wind(df: pd.DataFrame, market: str, y: str, coefs: list[float], col: str = "wind_x") -> float:
    """Coefficient on a weather column (wind_x or rain_x) by Poisson loss, holding the market's other
    coefficients and the other weather term fixed."""
    from scipy.optimize import minimize_scalar
    base_cols, mcols = SPEC[market]
    d = df.dropna(subset=base_cols + [y])
    tbl = WX[col]
    old = tbl.pop(market, None)
    try:
        m0 = np.maximum(apply(d, market, coefs), 1e-6)
    finally:
        if old is not None:
            tbl[market] = old
    x = d[col].fillna(0).to_numpy(float); Y = d[y].to_numpy(float)
    return float(minimize_scalar(lambda b: np.mean(m0 * np.exp(b * x) - Y * (np.log(m0) + b * x)),
                                 bounds=(-0.2, 0.2), method="bounded").x)


def fit_coefs(df: pd.DataFrame, market: str, y: str) -> list[float]:
    from scipy.optimize import minimize
    base_cols, mcols = SPEC[market]
    d = df.dropna(subset=base_cols + mcols + [y])
    Y = d[y].to_numpy(float)

    def loss(z):
        m = np.maximum(apply(d, market, z), 1e-6)
        return np.mean(m - Y * np.log(m))
    return minimize(loss, np.zeros(len(mcols)), method="L-BFGS-B").x.tolist()


# ==========================================================================
# distributions
# ==========================================================================
ZIG2_YDS_PER_REC = 11.0   # fallback when no receptions projection is passed (zig2)


def p_over(spec: dict, m, L, m2=None):
    """P(stat > L) at projection m. zig2 (receiving yards) also uses m2 = projected receptions: the chance of a
    zero-yard game depends on expected catches, not only on the yards projection."""
    z = spec["z"]; m = np.asarray(m, float); L = np.asarray(L, float)
    m = np.maximum(m, 0.05)
    t = spec["type"]
    if t == "zig2":
        r = np.asarray(m / ZIG2_YDS_PER_REC if m2 is None else m2, float)
        r = np.maximum(np.where(np.isfinite(r), r, m / ZIG2_YDS_PER_REC), 0.01)
        a, b, c, k0, k1 = z
        pi = 1 / (1 + np.exp(-(a + b * np.log(m) + c * np.log(r))))
        k = np.exp(k0 + k1 * np.log(m)); mean = m / (1 - pi)
        return np.where(L < 0, 1.0, (1 - pi) * stats.gamma.sf(np.maximum(L, 0), k, scale=mean / k))
    if t == "nb":
        th = np.exp(z[0] + z[1] * np.log(m)); return stats.nbinom.sf(np.floor(L), th, th / (th + m))
    if t == "dnorm":
        sd = np.exp(z[0]) * m ** z[1]; return stats.norm.sf(np.floor(L) + 0.5, m, sd)
    if t == "normal":
        return stats.norm.sf(L, m, np.exp(z[0]) * m ** z[1])
    a, b, k0, k1 = z  # zero-inflated gamma, mean tied to projection
    pi = 1 / (1 + np.exp(-(a + b * np.log(m)))); k = np.exp(k0 + k1 * np.log(m)); mean = m / (1 - pi)
    return np.where(L < 0, 1.0, (1 - pi) * stats.gamma.sf(np.maximum(L, 0), k, scale=mean / k))


def fair_line(spec: dict, m: float, count: bool, m2=None) -> float:
    """Line (x.5) closest to a 50/50 split."""
    if not np.isfinite(m) or m <= 0:
        return np.nan
    if count:
        grid = np.arange(-0.5, max(m * 3, 6) + 1, 1.0)
    else:
        grid = np.arange(-0.5, max(m * 3, 30) + 1, 1.0)
    p = p_over(spec, np.full(len(grid), m), grid, None if m2 is None else np.full(len(grid), m2))
    return float(grid[np.argmin(np.abs(p - 0.5))])


def distribution(spec: dict, m: float, count: bool, hi: float | None = None, m2=None):
    """(x, probability) for charting: pmf for counts, density-ish 5-yd bins for yards."""
    hi = hi or max(m * 2.6, 10)
    if count:
        x = np.arange(0, int(hi) + 1)
        sf_prev = p_over(spec, np.full(len(x), m), x - 0.5)
        sf_next = p_over(spec, np.full(len(x), m), x + 0.5)
        return x, sf_prev - sf_next
    edges = np.arange(0, hi + 5, 5.0)
    sf = p_over(spec, np.full(len(edges), m), edges, None if m2 is None else np.full(len(edges), m2))
    return edges[:-1], sf[:-1] - sf[1:]


# ==========================================================================
# top-level
# ==========================================================================
def build(seasons: list[int], include_upcoming: bool, manual_out: tuple = (), raw: dict | None = None) -> dict:
    raw = raw or load_raw(seasons, current=max(seasons) if include_upcoming else None)
    raw = {**raw, "manual_out": tuple(manual_out)}
    u, G = _universe(raw, include_upcoming)
    T = _team_context(G)
    P = _player_features(u, T)
    Q = _qb_features(raw, G, T)
    return {"players": P, "qbs": Q, "games": G, "T": T, "excluded": raw.get("excluded", pd.DataFrame()),
            "qb_out": raw.get("qb_out", pd.DataFrame())}


def project(seasons: list[int], manual_out: tuple = (), raw: dict | None = None) -> dict:
    """Projections + distribution specs for each team's next game.
    manual_out: player ids you've marked as ruled out (on top of the injury report)."""
    coefs = json.loads(COEFS.read_text())
    dist = json.loads(DIST.read_text())
    raw = raw or load_raw(seasons, current=max(seasons))
    B = build(seasons, include_upcoming=True, manual_out=manual_out, raw=raw)
    P, Q = B["players"], B["qbs"]
    try:  # starting QBs / OL who missed games this season (game logs only)
        absences = personnel.absences(raw)
    except Exception:
        absences = pd.DataFrame(columns=["season", "week", "team", "group", "name", "pos"])
    up = P[P["upcoming"]].copy()
    q = up["inj_status"].eq("Questionable").to_numpy()
    for mk in ["receptions", "rec_yards", "carries", "rush_yards"]:
        up["mu_" + mk] = apply(up, mk, coefs[mk]) * np.where(q, QUESTIONABLE_MULT[mk], 1.0)
    # opponent's box-count tendency (net of opponents): RB rushing yards fall vs heavy-box defenses (box.py)
    up["opp_box"] = up["opp"].map(raw.get("box", pd.Series(dtype=float))).astype(float)
    rb = up["pos"].eq("RB").to_numpy()
    up["mu_rush_yards"] *= np.where(rb, np.exp(box.BOX_B * up["opp_box"].fillna(0.0)), 1.0)
    uq = Q[~Q["played"]].copy()
    uq["mu_pass_yards"] = apply(uq, "pass_yards", coefs["pass_yards"])
    # Reconcile QB with his receivers: when the team's summed receiver projection runs above the QB's,
    # the QB beats his projection (and vice versa). Receivers are left unchanged (that side cost money).
    rec_sum = up.groupby("team")["mu_rec_yards"].sum()
    uq["rec_qb_gap"] = np.log(uq["team"].map(rec_sum) / uq["mu_pass_yards"])
    uq["mu_pass_yards"] *= np.exp(QB_GAP_B * (uq["rec_qb_gap"] - QB_GAP_C)).fillna(1.0)
    # a backup QB's 3rd+ start for the team this season: receivers ran above projection (BACKUP_QB_REC)
    qp = Q[Q["played"] & (Q["season"] == Q["season"].max())]
    starts = qp.groupby(["team", "qb_id"]).size()
    primary = qp.groupby("team")["qb_id"].agg(lambda x: x.value_counts().index[0] if len(x) >= 3 else None)
    prev = Q[Q["played"] & (Q["season"] == Q["season"].max() - 1)].groupby("team")["qb_id"].agg(
        lambda x: x.value_counts().index[0])
    prim = primary.reindex(uq["team"]).fillna(prev.reindex(uq["team"])).to_numpy()
    uq["settled_backup"] = [(q_ != p_) and starts.get((t, q_), 0) >= 2 and p_ is not None and not pd.isna(p_)
                            for t, q_, p_ in zip(uq["team"], uq["qb_id"], prim)]
    sb = up["team"].isin(uq.loc[uq["settled_backup"], "team"]).to_numpy()
    for mk in ["receptions", "rec_yards"]:
        up["mu_" + mk] *= np.where(sb, BACKUP_QB_REC[mk], 1.0)
    up["settled_backup_qb"] = sb
    uq["mu_carries"] = apply(uq, "qb_carries", coefs["qb_carries"]) if "qb_carries" in coefs else uq["E_qcar"]
    uq["mu_rush_yards"] = (apply(uq, "qb_rush_yards", coefs["qb_rush_yards"]) if "qb_rush_yards" in coefs
                           else uq["E_qcar"] * uq["est_qypc"])
    # teammates ruled out (Out/Doubtful) who carried real volume this season
    ex = B["excluded"]
    if len(ex):
        cur = P["season"].max()
        h = P[(~P["upcoming"]) & (P["season"] == cur)]
        a = h.groupby(["player_id", "team"])[["targets", "team_targets", "carries", "team_carries"]].sum().reset_index()
        a["tshare"] = a["targets"] / a["team_targets"].clip(lower=1)
        a["cshare"] = a["carries"] / a["team_carries"].clip(lower=1)
        ex = ex.merge(a[["player_id", "team", "tshare", "cshare"]], on=["player_id", "team"], how="left")
        ex = ex[(ex["tshare"] >= 0.12) | (ex["cshare"] >= 0.25)]
    else:
        ex = pd.DataFrame(columns=["player_id", "name", "position", "inj_status", "team", "tshare", "cshare"])
    qo = B.get("qb_out", pd.DataFrame())
    if len(qo):   # QBs you ruled out show with the other outs
        nm = Q.drop_duplicates("qb_id", keep="last").set_index("qb_id")["name"]
        pn = raw["players"].drop_duplicates("gsis_id").set_index("gsis_id")["display_name"]
        ex = pd.concat([ex, qo.assign(name=qo["player_id"].map(nm).fillna(qo["player_id"].map(pn)), position="QB",
                                      inj_status="Out (you)")], ignore_index=True)
    cur = P["season"].max()
    # QB rushing allowed per game by each defense this season (starters)
    qh = Q[Q["played"] & (Q["season"] == cur)]
    qdef = qh.groupby("opp").agg(qb_car_pg=("carries", "mean"), qb_rush_pg=("rushing_yards", "mean"))
    return {"players": up, "qbs": uq, "dist": dist, "history": P, "qb_history": Q, "games": B["games"],
            "T": B["T"], "out": ex, "absences": absences, "roster": raw.get("rost"), "def_role": defense_by_role(P, B["games"], cur), "qb_def": qdef}


# ==========================================================================
# game-log context (Props player window and defense logs)
# ==========================================================================
TM_OUT_TSHARE = 0.12   # WR/TE regular: 12%+ of team targets in his games for the team this season
TM_OUT_CSHARE = 0.25   # RB regular: 25%+ of team carries


def teammates_out(H: pd.DataFrame, team: str, season: int, positions: list[str], skip_id: str | None,
                  absences: pd.DataFrame | None = None, roster: pd.DataFrame | None = None) -> dict:
    """week -> 'WR: G. Pickens (24%) · OL: T. Smith (T)': regulars at `positions` on `team` who missed that week.
    WR/TE/RB: 12%+ of team targets (WR/TE) or 25%+ of carries (RB) in his games for the team; out from week 1
    (or, if he joined from another team mid-season, after his first game here), and not once he has played for
    another team. Share in brackets = that share. QB/OL: starters who missed with an injury-report or reserve
    listing (personnel.absences)."""
    S = H[(H["season"] == season) & (~H["upcoming"])]
    T = S[S["team"] == team]
    weeks = sorted(T["week"].unique())
    skill = [p for p in ["WR", "TE", "RB"] if p in positions]
    M = T[T["pos"].isin(skill) & (T["player_id"] != skip_id)]
    a = pd.DataFrame()
    if len(M):
        a = M.groupby(["player_id", "pos"]).agg(name=("name", "last"), first=("week", "min"), tg=("targets", "sum"),
                                                ttg=("team_targets", "sum"), car=("carries", "sum"),
                                                tcar=("team_carries", "sum")).reset_index()
        a["share"] = np.where(a["pos"] == "RB", a["car"] / a["tcar"].clip(lower=1), a["tg"] / a["ttg"].clip(lower=1))
        a = a[np.where(a["pos"] == "RB", a["share"] >= TM_OUT_CSHARE, a["share"] >= TM_OUT_TSHARE)]
        a = a.sort_values("share", ascending=False)
    played = set(zip(T["player_id"], T["week"]))
    gone = set()   # weekly roster says cut / retired / on another team that week
    if roster is not None and len(roster):
        rr = roster[roster["season"] == season]
        g = rr["status"].isin(["CUT", "RET", "EXE", "TRD", "TRT", "TRC"]) | (rr["team"] != team)
        gone = set(zip(rr.loc[g, "gsis_id"], rr.loc[g, "week"]))
    O = S[S["team"] != team]                                    # his games for other teams this season
    ab = pd.DataFrame()
    if absences is not None and len(absences):
        ab = absences[(absences["team"] == team) & (absences["season"] == season)
                      & absences["group"].isin([g for g in ["QB", "OL"] if g in positions])]
    out = {}
    for w in weeks:
        groups = {}
        for p in a.itertuples(index=False):
            ow = O.loc[O["player_id"] == p.player_id, "week"]
            joined = ow.lt(p.first).any()                          # came from another team mid-season
            left = ow.gt(p.first).any() and ow[ow > p.first].min() <= w
            on_team = (w > p.first) if joined else True            # otherwise on the team from week 1
            if on_team and (p.player_id, w) not in played and not left and (p.player_id, w) not in gone:
                first, *rest = str(p.name).split(" ", 1)
                groups.setdefault(p.pos, []).append(f"{first[:1]}. {rest[0] if rest else first} ({p.share:.0%})")
        if len(ab):
            for r in ab[ab["week"] == w].itertuples(index=False):
                groups.setdefault(r.group, []).append(r.name if r.group == "QB" else f"{r.name} ({r.pos})")
        out[w] = " · ".join(f"{g}: {', '.join(groups[g])}" for g in ["QB", "WR", "TE", "RB", "OL"] if g in groups)
    return out


def result_weather(G: pd.DataFrame, team: str, game_ids) -> pd.DataFrame:
    g = G[(G["team"] == team) & G["game_id"].isin(set(game_ids))].set_index("game_id")
    ts = g["team_score"] if "team_score" in g else pd.Series(np.nan, index=g.index)
    os_ = g["opp_score"] if "opp_score" in g else pd.Series(np.nan, index=g.index)
    res = ["—" if pd.isna(a) or pd.isna(b) else f"{'W' if a > b else 'L' if a < b else 'T'} {a:.0f}–{b:.0f}"
           for a, b in zip(ts, os_)]
    roof = g["roof"].fillna("") if "roof" in g else pd.Series("", index=g.index)
    wx = []
    for gid in g.index:
        if roof[gid] in ("dome", "closed"):
            wx.append("Dome" if roof[gid] == "dome" else "Roof closed")
        elif pd.notna(g.at[gid, "temp"]) or pd.notna(g.at[gid, "wind"]):
            t = f"{g.at[gid, 'temp']:.0f}°F" if pd.notna(g.at[gid, "temp"]) else "?°F"
            v = f"{g.at[gid, 'wind']:.0f} mph" if pd.notna(g.at[gid, "wind"]) else "? mph"
            pr = g.at[gid, "precip"] if "precip" in g and isinstance(g.at[gid, "precip"], str) else ""
            wx.append(f"{t}, {v}" + (f", {pr}" if pr else ""))
        else:
            wx.append("—")
    return pd.DataFrame({"Result": res, "Weather": wx}, index=g.index)
