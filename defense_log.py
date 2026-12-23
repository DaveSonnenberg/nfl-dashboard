"""Defense game logs: rushing, passing and receiving-by-role allowed, one row per game.

Used by Matchups -> Defense game log and by the Props tab's 'Opp allows' click."""
import numpy as np
import pandas as pd
import nflreadpy as nfl
import polars as pl
import streamlit as st

ROLES = ["WR1", "WR2", "WR3", "WR4", "TE1", "TE2", "RB"]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_stats(season: int) -> pd.DataFrame:
    cols = ["player_display_name", "position", "team", "opponent_team", "week", "game_id", "season_type",
            "carries", "rushing_yards", "rushing_tds", "attempts", "completions", "passing_yards", "passing_tds",
            "passing_interceptions", "sacks_suffered"]
    p = nfl.load_player_stats([season]).filter(pl.col("season_type") == "REG").select(cols).to_pandas()
    return p.drop(columns="season_type")


def _weeks(d, weeks):
    return d if weeks is None else d[d["week"].between(weeks[0], weeks[1])]


def rushing(season: int, defteam: str, weeks=None) -> tuple[pd.DataFrame, dict]:
    p = _weeks(load_stats(season), weeks)
    p = p[(p["opponent_team"] == defteam) & (p["carries"] > 0)]
    rows = []
    for (wk, opp), g in p.groupby(["week", "team"]):
        nq, q = g[g["position"] != "QB"], g[g["position"] == "QB"]
        backs = nq.sort_values("carries", ascending=False)
        rows.append({
            "Wk": wk, "Opp": opp,
            "Ball carriers": "; ".join(f"{r.player_display_name} {int(r.carries)}-{int(r.rushing_yards)}"
                                       + (f", {int(r.rushing_tds)} TD" if r.rushing_tds else "")
                                       for r in backs.itertuples()),
            "Car": nq["carries"].sum(), "Yds": nq["rushing_yards"].sum(),
            "YPC": nq["rushing_yards"].sum() / max(nq["carries"].sum(), 1),
            "QB car": q["carries"].sum(), "QB yds": q["rushing_yards"].sum(),
            "Rush TD": g["rushing_tds"].sum(),
        })
    log = pd.DataFrame(rows)
    if log.empty:
        return log, {}
    log = log.sort_values("Wk", ascending=False)   # newest first
    summ = {"games": len(log), "Car": log["Car"].mean(), "Yds": log["Yds"].mean(),
            "YPC": log["Yds"].sum() / max(log["Car"].sum(), 1), "QB yds": log["QB yds"].mean()}
    return log, summ


def qb_rushing(season: int, defteam: str, weeks=None) -> tuple[pd.DataFrame, dict]:
    p = _weeks(load_stats(season), weeks)
    p = p[(p["opponent_team"] == defteam) & (p["position"] == "QB") & ((p["carries"] > 0) | (p["attempts"] > 0))]
    rows = []
    for (wk, opp), g in p.groupby(["week", "team"]):
        q = g.sort_values(["attempts", "carries"], ascending=False)
        car, yds = g["carries"].sum(), g["rushing_yards"].sum()
        rows.append({
            "Wk": wk, "Opp": opp,
            "QBs": "; ".join(f"{r.player_display_name} {int(r.carries)}-{int(r.rushing_yards)}"
                             + (f", {int(r.rushing_tds)} TD" if r.rushing_tds else "")
                             for r in q.itertuples() if r.carries > 0 or r.attempts > 0),
            "QB car": car, "QB yds": yds, "YPC": yds / max(car, 1), "Rush TD": g["rushing_tds"].sum(),
        })
    log = pd.DataFrame(rows)
    if log.empty:
        return log, {}
    log = log.sort_values("Wk", ascending=False)   # newest first
    summ = {"games": len(log), "Car": log["QB car"].mean(), "Yds": log["QB yds"].mean(),
            "YPC": log["QB yds"].sum() / max(log["QB car"].sum(), 1), "TD": log["Rush TD"].mean()}
    return log, summ


def passing(season: int, defteam: str, weeks=None) -> tuple[pd.DataFrame, dict]:
    p = _weeks(load_stats(season), weeks)
    p = p[(p["opponent_team"] == defteam) & (p["attempts"] > 0)]
    rows = []
    for (wk, opp), g in p.groupby(["week", "team"]):
        qbs = g.sort_values("attempts", ascending=False)
        att, yds = g["attempts"].sum(), g["passing_yards"].sum()
        rows.append({
            "Wk": wk, "Opp": opp,
            "Passers": "; ".join(f"{r.player_display_name} {int(r.completions)}/{int(r.attempts)}, {int(r.passing_yards)}"
                                 + (f", {int(r.passing_tds)} TD" if r.passing_tds else "")
                                 + (f", {int(r.passing_interceptions)} INT" if r.passing_interceptions else "")
                                 for r in qbs.itertuples()),
            "Att": att, "Cmp%": g["completions"].sum() / max(att, 1), "Yds": yds, "YPA": yds / max(att, 1),
            "TD": g["passing_tds"].sum(), "INT": g["passing_interceptions"].sum(), "Sacks": g["sacks_suffered"].sum(),
        })
    log = pd.DataFrame(rows)
    if log.empty:
        return log, {}
    log = log.sort_values("Wk", ascending=False)   # newest first
    summ = {"games": len(log), "Att": log["Att"].mean(), "Yds": log["Yds"].mean(),
            "YPA": log["Yds"].sum() / max(log["Att"].sum(), 1), "Sacks": log["Sacks"].mean()}
    return log, summ


def receiving(history: pd.DataFrame, season: int, defteam: str, stat: str) -> pd.DataFrame:
    """By role, from the props model's player-game history (same roles as the Props table)."""
    h = history[(~history["upcoming"]) & (history["season"] == season) & (history["opp"] == defteam)].copy()
    h["drole"] = np.where(h["role"].astype(str).str.startswith("RB"), "RB", h["role"])
    h = h[h["targets"] > 0]
    out = []
    for (wk, team), g in h.groupby(["week", "team"]):
        row = {"Wk": wk, "Opp": team}
        for role in ROLES:
            r = g[g["drole"] == role].sort_values("targets", ascending=False)
            row[role] = "; ".join(f"{x.name} {int(x.receptions)}/{int(x.targets)}, {int(x.receiving_yards)}"
                                  for x in r.itertuples()) or "—"
        out.append(row)
    return pd.DataFrame(out).sort_values("Wk", ascending=False) if out else pd.DataFrame()


def role_shares(history: pd.DataFrame, season: int, defteam: str | None = None) -> pd.Series:
    """Share of team targets that went to each role against `defteam` this season (all defenses if None)."""
    h = history[(~history["upcoming"]) & (history["season"] == season)]
    if defteam is not None:
        h = h[h["opp"] == defteam]
    if h.empty:
        return pd.Series(dtype=float)
    drole = np.where(h["role"].astype(str).str.startswith("RB"), "RB", h["role"])
    tgt = h.groupby(drole)["targets"].sum()
    team = h.drop_duplicates(["game_id", "team"])["team_targets"].sum()
    return (tgt / team).reindex(ROLES) if team else pd.Series(dtype=float)


OUT_POS = {"rushing": ["QB", "WR", "TE", "RB", "OL"], "passing": ["QB", "WR", "TE", "RB", "OL"],
           "qb_rushing": ["WR", "TE", "RB", "OL"], "receiving": ["WR", "TE", "RB"]}
OUT_COL = "Offense out"


def add_context(log: pd.DataFrame, kind: str, season: int, defteam: str, games=None, history=None,
                absences=None, roster=None) -> pd.DataFrame:
    """Result (defense's side), Weather and the opposing offense's regulars out, per row (Wk, Opp)."""
    if games is None or log.empty:
        return log
    import props_model as pm
    g = games[(games["team"] == defteam) & (games["season"] == season)]
    gid = dict(zip(zip(g["week"], g["opp"]), g["game_id"]))
    ids = [gid.get((w, o)) for w, o in zip(log["Wk"], log["Opp"])]
    rw = pm.result_weather(games, defteam, [i for i in ids if i])
    log = log.copy()
    log.insert(2, "Result", [rw["Result"].get(i, "—") if i else "—" for i in ids])
    log.insert(3, "Weather", [rw["Weather"].get(i, "—") if i else "—" for i in ids])
    if history is not None and kind in OUT_POS:
        outs = {o: pm.teammates_out(history, o, season, OUT_POS[kind], None, absences, roster) for o in log["Opp"].unique()}
        log[OUT_COL] = [outs[o].get(w, "") or "—" for w, o in zip(log["Wk"], log["Opp"])]
    return log


CONTEXT_NOTE = (" Result is from this defense's side. Weather: kickoff temp, wind and precipitation (outdoor games). "
                "Offense out: the opponent's regulars who missed the game (share of team targets for WR/TE, carries for "
                "RB; QB/OL starters who missed while on the injury report or a reserve list).")


def _widths(log: pd.DataFrame) -> dict | None:
    if OUT_COL not in log.columns:
        return None
    w = {"Wk": 40, "Opp": 48, "Result": 76, "Weather": 132}
    cfg = {c: st.column_config.Column(width=w.get(c, 58)) for c in log.columns if c != OUT_COL}
    for c in ("Ball carriers", "Passers", "QBs") + tuple(ROLES):   # name lists keep some room
        if c in cfg:
            cfg[c] = st.column_config.TextColumn(width=200)
    cfg[OUT_COL] = st.column_config.TextColumn(width=480)
    return cfg


NUM_FMT = {"Car": "{:.0f}", "Yds": "{:.0f}", "YPC": "{:.2f}", "QB car": "{:.0f}", "QB yds": "{:.0f}",
           "Rush TD": "{:.0f}", "Att": "{:.0f}", "Cmp%": "{:.0%}", "YPA": "{:.2f}", "TD": "{:.0f}",
           "INT": "{:.0f}", "Sacks": "{:.0f}"}


def show(kind: str, season: int, defteam: str, weeks=None, history=None, stat="receptions", key="", games=None,
         absences=None, roster=None):
    """Render one defense log (kind = rushing | passing | receiving). With `games` (the props model's games
    table) adds Result, Weather and, with `history`, the opposing offense's regulars who were out."""
    if kind == "rushing":
        log, s = rushing(season, defteam, weeks)
        if log.empty:
            st.info("No games yet.")
            return
        c = st.columns(4)
        c[0].metric("Non-QB rush yds / g", f"{s['Yds']:.1f}")
        c[1].metric("Carries / g", f"{s['Car']:.1f}")
        c[2].metric("YPC", f"{s['YPC']:.2f}")
        c[3].metric("QB rush yds / g", f"{s['QB yds']:.1f}")
        st.caption("Ball carriers read carries-yards. Car/Yds/YPC = non-QB rushing.")
    elif kind == "qb_rushing":
        log, s = qb_rushing(season, defteam, weeks)
        if log.empty:
            st.info("No games yet.")
            return
        c = st.columns(4)
        c[0].metric("QB rush yds / g", f"{s['Yds']:.1f}")
        c[1].metric("QB carries / g", f"{s['Car']:.1f}")
        c[2].metric("QB YPC", f"{s['YPC']:.2f}")
        c[3].metric("QB rush TD / g", f"{s['TD']:.2f}")
        st.caption("QBs read carries-yards (scrambles included; kneels count as carries).")
    elif kind == "passing":
        log, s = passing(season, defteam, weeks)
        if log.empty:
            st.info("No games yet.")
            return
        c = st.columns(4)
        c[0].metric("Pass yds / g", f"{s['Yds']:.1f}")
        c[1].metric("Attempts / g", f"{s['Att']:.1f}")
        c[2].metric("YPA", f"{s['YPA']:.2f}")
        c[3].metric("Sacks / g", f"{s['Sacks']:.1f}")
        st.caption("Passers read completions/attempts, yards. Yards are gross passing yards (sacks not deducted).")
    else:
        log = receiving(history, season, defteam, stat)
        if log.empty:
            st.info("No games yet.")
            return
        log = add_context(log, kind, season, defteam, games, history, absences, roster)
        cfg = _widths(log) or {}
        sh, lg = role_shares(history, season, defteam), role_shares(history, season)
        names = {}
        for r in ROLES:     # header "WR1 · 26%": share of targets this defense allowed to that role
            if r in log.columns and pd.notna(sh.get(r)):
                names[r] = f"{r} · {sh[r]:.0%}"
                cfg[names[r]] = st.column_config.TextColumn(
                    width=200, help=f"{r}s got {sh[r]:.1%} of team targets vs {defteam} this season "
                                    f"(league: {lg.get(r, float('nan')):.1%}).")
                cfg.pop(r, None)
        log = log.rename(columns=names)
        st.caption("Each entry reads receptions/targets, yards. Roles as in the Props table (by target share entering the game). "
                   "Header % = share of the offense's targets that went to that role against this defense this season "
                   "(hover for the league average)." + CONTEXT_NOTE * (games is not None))
        st.dataframe(log, hide_index=True, width="stretch", key=f"dl_{key}", column_config=cfg or None,
                     height=35 * (len(log) + 1) + 3)
        return
    log = add_context(log, kind, season, defteam, games, history, absences, roster)
    if games is not None:
        st.caption(CONTEXT_NOTE.strip())
    fmt = {k: v for k, v in NUM_FMT.items() if k in log.columns}
    st.dataframe(log.style.format(fmt), hide_index=True, width="stretch", key=f"dl_{key}",
                 column_config=_widths(log), height=35 * (len(log) + 1) + 3)   # full height: no inner scroll bar
