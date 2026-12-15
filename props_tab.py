"""Props tab: projections vs sportsbook lines for receptions, receiving yards,
rush attempts, rushing yards (RBs + QBs) and passing yards."""
from __future__ import annotations

import os
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import odds as od
import props_model as pm

TRACK_MIN_N = 30   # fewer graded bets than this: shown as "few bets", no color


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _track_record() -> dict:
    """model/track_record.json: hit rate / ROI of past DraftKings picks by market x position x side x edge bucket."""
    import json
    from pathlib import Path
    p = Path(pm.__file__).parent / "model" / "track_record.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {"meta": {}, "groups": {}}


def _track(market: str, pos: str, side: str, edge: float) -> dict | None:
    if not side or edge != edge or edge < 0.05:
        return None
    b = "5-10" if edge < 0.10 else "10-15" if edge < 0.15 else "15-20" if edge < 0.20 else "20+"
    return _track_record()["groups"].get(f"{market}|{pos}|{side.lower()}|{b}")

EDGE_MIN = 0.05  # below ~5 pts the model can't separate itself from season-to-season drift
COUNT_KEYS = {"receptions", "carries", "qb_carries"}
ROLES = pm.ROLE_ORDER  # WR1-WR4, TE1, TE2, RB


def _season() -> int:
    t = date.today()
    return t.year if t.month >= 8 else t.year - 1


@st.cache_resource(ttl=6 * 3600, show_spinner="Loading nflverse data…")
def _raw(season: int):
    return pm.load_raw([season - 2, season - 1, season], current=season)


@st.cache_data(ttl=6 * 3600, show_spinner="Building this week's projections…")
def _projections(season: int, manual_out: tuple = ()):
    return pm.project([season - 2, season - 1, season], manual_out=manual_out, raw=_raw(season))


@st.cache_data(ttl=6 * 3600)
def _out_options(season: int) -> pd.DataFrame:
    """Players with real volume who could be ruled out (shown in the picker)."""
    R = _projections(season, ())
    p = R["players"]
    p = p[(p["E_tgt"] >= 1.5) | (p["E_car0"] >= 3)]
    p = pd.concat([p, R["out"].assign(pos=R["out"]["position"])], ignore_index=True)
    p = p.drop_duplicates("player_id").sort_values(["team", "name"])
    return p[["player_id", "name", "team", "pos"]]


def _api_key() -> str | None:
    try:
        k = st.secrets.get("ODDS_API_KEY")
    except Exception:
        k = None
    return k or os.environ.get("ODDS_API_KEY")


def _ordinal(n) -> str:
    if pd.isna(n):
        return ""
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _drole(role: str) -> str:
    return "RB" if str(role).startswith("RB") else str(role)


# --------------------------------------------------------------------------
# table construction
# --------------------------------------------------------------------------
def _market_frame(R: dict, market: str, force_ids: set | None = None) -> pd.DataFrame:
    """Every relevant player for this market with stats, opponent context, projection."""
    force_ids = force_ids or set()
    q = R["qbs"]
    if market == "pass_yards":
        df = pd.DataFrame({
            "player_id": q["qb_id"], "Player": q["name"], "Pos": "QB", "team": q["team"], "opp": q["opp"],
            "wind": q.get("wind"), "rain": q.get("rain_x"), "temp": q.get("temp"), "rest": q.get("rest"), "opp_rest": q.get("opp_rest"), **{f: q.get(f) for f in pm.personnel.FEATURES},
            "game_id": q["game_id"], "season_pg": q["ypg_season"], "l4_pg": q["l4_pass_yds"],
            "Usage": q["att_pg_season"].map(lambda x: f"{x:.0f} att/g" if pd.notna(x) else "—")
                     + " · " + q["est_ypa"].map(lambda x: f"{x:.1f} YPA"),
            "opp_val": q["opp_pass_yds_pg"], "opp_label": "pass yds/g", "opp_group": "pass",
            "mu": q["mu_pass_yards"], "games": q["c_g"], "inj": None, "new_team": False,
            "team_spread": q["team_spread"], "total_line": q["total_line"], "dist_key": "pass_yards", "kind": "qb",
        })
        df["_detail"] = q.to_dict("records")
        return df

    up = R["players"]
    force = up["player_id"].isin(force_ids)
    if market in ("receptions", "rec_yards"):
        up = up[((up["E_tgt"] >= 3.0) & up["pos"].isin(["WR", "TE", "RB"])) | force]
        stat = "receptions" if market == "receptions" else "receiving_yards"
        dr = R["def_role"]
        roles = up["role"].map(_drole)
        vals = [dr[stat].loc[o, r] if (o in dr.index and r in ROLES) else np.nan for o, r in zip(up["opp"], roles)]
        rnks = [dr["rank_" + stat].loc[o, r] if (o in dr.index and r in ROLES) else np.nan for o, r in zip(up["opp"], roles)]
        unit = "rec/g" if stat == "receptions" else "yds/g"
        opp_text = [f"{v:.1f} to {r}s ({_ordinal(k)})" if pd.notna(v) else "—"
                    for v, r, k in zip(vals, roles, rnks)]
        df = pd.DataFrame({
            "player_id": up["player_id"], "Player": up["name"], "Pos": up["role"], "team": up["team"],
            "opp": up["opp"], "game_id": up["game_id"],
            "season_pg": up["c_" + stat] / up["c_g"].replace(0, np.nan), "l4_pg": up["l4_" + stat],
            "Usage": up["tshare_adj"].map(lambda x: f"{x:.0%}") + " · "
                     + up["E_tgt"].map(lambda x: f"{x:.1f} tgt"),
            "opp_text": opp_text, "opp_val": vals, "opp_rank": rnks,
            "mu": up["mu_" + market], "games": up["c_g"], "inj": up["inj_status"], "new_team": up["new_team"], "wind": up.get("wind"), "rain": up.get("rain_x"), "temp": up.get("temp"), "rest": up.get("rest"), "opp_rest": up.get("opp_rest"), **{f: up.get(f) for f in pm.personnel.FEATURES},
            "ret": up["returning"].fillna(False),
            "team_spread": up["team_spread"], "total_line": up["total_line"], "dist_key": market, "kind": "skill",
        })
        df["_detail"] = up.to_dict("records")
        return df

    # rushing: RBs + starting QBs
    stat = "carries" if market == "carries" else "rushing_yards"
    rb = up[((up["E_car0"] >= 6.0) & (up["pos"] == "RB")) | (force & (up["pos"] == "RB"))]
    rb_df = pd.DataFrame({
        "player_id": rb["player_id"], "Player": rb["name"], "Pos": rb["role"], "team": rb["team"], "opp": rb["opp"],
        "game_id": rb["game_id"], "season_pg": rb["c_" + stat] / rb["c_g"].replace(0, np.nan), "l4_pg": rb["l4_" + stat],
        "Usage": rb["cshare_adj"].map(lambda x: f"{x:.0%}") + " · " + rb["est_ypc"].map(lambda x: f"{x:.1f} YPC"),
        "opp_val": rb["opp_carries_pg" if stat == "carries" else "opp_rush_yds_pg"],
        "opp_label": "to RBs", "opp_group": "rb",
        "mu": rb["mu_" + market], "games": rb["c_g"], "inj": rb["inj_status"], "new_team": rb["new_team"], "wind": rb.get("wind"), "rain": rb.get("rain_x"), "temp": rb.get("temp"), "rest": rb.get("rest"), "opp_rest": rb.get("opp_rest"), **{f: rb.get(f) for f in pm.personnel.FEATURES},
        "ret": rb["returning"].fillna(False),
        "team_spread": rb["team_spread"], "total_line": rb["total_line"], "dist_key": market, "kind": "skill",
    })
    rb_df["_detail"] = rb.to_dict("records")
    qq = q[(q["mu_carries"] >= 2.5) | q["qb_id"].isin(force_ids)]
    qd = R["qb_def"]
    qb_df = pd.DataFrame({
        "player_id": qq["qb_id"], "Player": qq["name"], "Pos": "QB", "team": qq["team"], "opp": qq["opp"],
        "wind": qq.get("wind"), "rain": qq.get("rain_x"), "temp": qq.get("temp"), "rest": qq.get("rest"), "opp_rest": qq.get("opp_rest"), **{f: qq.get(f) for f in pm.personnel.FEATURES},
        "game_id": qq["game_id"],
        "season_pg": qq["qcar_pg_season"] if stat == "carries" else qq["qrush_pg_season"],
        "l4_pg": qq["l4_qcar"] if stat == "carries" else qq["l4_qrush"],
        "Usage": qq["qcar_pg_season"].map(lambda x: f"{x:.1f} car/g" if pd.notna(x) else "—")
                 + " · " + qq["est_qypc"].map(lambda x: f"{x:.1f} YPC"),
        "opp_val": qq["opp"].map(qd["qb_car_pg" if stat == "carries" else "qb_rush_pg"]),
        "opp_label": "to QBs", "opp_group": "qb",
        "mu": qq["mu_" + market], "games": qq["c_qg"], "inj": None, "new_team": False,
        "team_spread": qq["team_spread"], "total_line": qq["total_line"],
        "dist_key": "qb_carries" if stat == "carries" else "qb_rush_yards", "kind": "qb",
    })
    qb_df["_detail"] = qq.to_dict("records")
    return pd.concat([rb_df, qb_df], ignore_index=True)


def _attach_lines(df: pd.DataFrame, lines: pd.DataFrame, market: str) -> pd.DataFrame:
    if lines is None or lines.empty:
        return df.assign(line=np.nan, over=np.nan, under=np.nan, book_p_over=np.nan, n_books=0)
    l = lines[lines["market"] == market][["player_id", "line", "over", "under", "book_p_over", "n_books"]]
    return df.merge(l.drop_duplicates("player_id"), on="player_id", how="left")


def _flags(r, out_by_team: dict) -> str:
    f = []
    if isinstance(r["inj"], str) and r["inj"]:
        f.append(r["inj"])
    w = r.get("wind")
    if w is not None and w == w and w >= 15:
        f.append(f"wind {w:.0f} mph")
    tp = r.get("temp")
    if tp is not None and tp == tp and tp < 40:
        f.append(f"cold {tp:.0f}°F")
    rn = r.get("rain")
    if rn is not None and rn == rn and rn >= 0.5:  # info only: rain is not in the projection (see model/rain_backtest.py)
        f.append(f"rain {rn:.0%}")
    rs, ors = r.get("rest"), r.get("opp_rest")
    if rs is not None and rs == rs:  # info only (see post-bye / rest-advantage analysis); not in the projection
        if rs >= 13:
            f.append("off bye")
        if ors is not None and ors == ors and abs(rs - ors) >= 3:
            f.append(f"rest {rs - ors:+.0f}")
    # missing starters (info; only opposing CBs -> QB passing yards is in the projection)
    ol = [f"{int(r.get(k))} {k[4:]}" for k in ("own_T", "own_IOL") if (r.get(k) or 0) >= 1]
    if ol:
        f.append("OL out: " + ", ".join(ol))
    dd = [(f"{int(r.get('opp_' + k))} " if (r.get('opp_' + k) or 0) >= 2 else "") + k
          for k in ("EDGE", "IDL", "LB", "CB", "S") if (r.get("opp_" + k) or 0) >= 1]
    if dd:
        f.append("opp D out: " + ", ".join(dd))
    if pd.notna(r["games"]) and r["games"] < 4:
        f.append(f"{int(r['games'])} g")
    if r.get("new_team"):
        f.append("new team")
    if r.get("ret") == True:  # noqa: E712 (numpy bool)
        f.append("returning")
    outs = out_by_team.get(r["team"], [])
    if outs:
        f.append("out: " + ", ".join(outs))
    return " · ".join(f)


def _probabilities(df: pd.DataFrame, dist: dict, market: str) -> pd.DataFrame:
    df = df.copy()
    df["fair"] = np.nan
    df["p_over"] = np.nan
    fallback = {"qb_carries": "carries", "qb_rush_yards": "rush_yards"}
    for key, idx in df.groupby("dist_key").groups.items():
        spec = dist.get(key) or dist[fallback.get(key, key)]  # older dist_specs.json lacks the QB entries
        isc = key in COUNT_KEYS
        df.loc[idx, "fair"] = [pm.fair_line(spec, m, isc) for m in df.loc[idx, "mu"]]
        h = df.loc[idx, "line"].notna()
        hi = h[h].index
        if len(hi):
            df.loc[hi, "p_over"] = pm.p_over(spec, df.loc[hi, "mu"], df.loc[hi, "line"])
    has = df["line"].notna()
    df["p_under"] = 1 - df["p_over"]
    df["edge_over"] = df["p_over"] - df["book_p_over"]
    df["edge_under"] = df["p_under"] - (1 - df["book_p_over"])
    df["side"] = np.where(df["edge_over"] >= df["edge_under"], "Over", "Under")
    df["edge"] = df[["edge_over", "edge_under"]].max(axis=1)
    dec_o = od.american_to_decimal(df["over"].fillna(-110))
    dec_u = od.american_to_decimal(df["under"].fillna(-110))
    df["ev"] = np.where(df["side"] == "Over", df["p_over"] * dec_o - 1, df["p_under"] * dec_u - 1)
    tr = [_track(market, str(p_)[:2], s_, e_) for p_, s_, e_ in zip(df["Pos"], df["side"], df["edge"])]   # Pos is a role (WR1, TE2, RB1...)
    df["track_roi"] = [t["roi"] if t and t["n"] >= TRACK_MIN_N else np.nan for t in tr]
    df["track"] = ["—" if not t else (f"{t['roi']:+.0%} · {t['hit']:.0%} ({t['n']})" if t["n"] >= TRACK_MIN_N
                                      else f"few bets ({t['n']})") for t in tr]
    df.loc[~has, ["edge", "ev"]] = np.nan
    df.loc[~has, "side"] = ""
    return df


# --------------------------------------------------------------------------
# player window
# --------------------------------------------------------------------------
@st.dialog("Defense game log", width="large")
def _defense_window(R: dict, market: str, opp: str, qb: bool = False):
    import defense_log
    season = int(R["history"]["season"].max())
    kind = {"receptions": "receiving", "rec_yards": "receiving", "carries": "rushing",
            "rush_yards": "rushing", "pass_yards": "passing"}[market]
    if qb and kind == "rushing":
        kind = "qb_rushing"
    st.markdown(f"### {opp} defense · {kind.replace('qb_', 'QB ')} allowed · {season}")
    defense_log.show(kind, season, opp, history=R["history"], key="pm")


@st.dialog("Player", width="large")
def _player_window(R: dict, market: str, r: dict):
    d = r["_detail"]
    fb = {"qb_carries": "carries", "qb_rush_yards": "rush_yards"}
    spec = R["dist"].get(r["dist_key"]) or R["dist"][fb.get(r["dist_key"], r["dist_key"])]
    isc = r["dist_key"] in COUNT_KEYS
    st.markdown(f"### {r['Player']}  \n{r['Pos']} · {r['team']} vs **{r['Opp']}** · spread {r['team_spread']:+.1f}, "
                f"total {r['total_line']:.1f}")
    st.markdown(_buildup(market, r["kind"], d, r["mu"]))
    if pd.notna(r["line"]):
        st.markdown(f"Line **{r['line']}** ({r['over']:+.0f}/{r['under']:+.0f}) · model P(over) **{r['p_over']:.0%}** "
                    f"vs book {r['book_p_over']:.0%} → **{r['side']} {r['edge']:+.1%}**"
                    + (f" · track record {r['track']}" if r.get('track', '—') != '—' else ""))
    st.caption(f"Projection {r['mu']:.1f} · fair line {r['fair']:.1f}" + (f" · {r['Flags']}" if r["Flags"] else ""))


    if market in ("receptions", "rec_yards") and r["opp"] in R["def_role"].index:
        dr = R["def_role"]
        stat = "receptions" if market == "receptions" else "receiving_yards"
        row = pd.DataFrame({"Per game": dr[stat].loc[r["opp"]].map(lambda v: f"{v:.1f}"),
                            "Rank": dr["rank_" + stat].loc[r["opp"]].map(_ordinal)}).T
        st.markdown(f"**{r['opp']} allows by role** ({'receptions' if stat == 'receptions' else 'receiving yards'}; "
                    "1st = toughest, 32nd = easiest)")
        st.dataframe(row, width="stretch")

    st.markdown("**This season**")
    _game_log(R, r)

    st.markdown("**Probability**")
    x, p = pm.distribution(spec, float(r["mu"]), isc)
    line = r["line"] if pd.notna(r["line"]) else r["fair"]
    ch = pd.DataFrame({"x": x, "p": p, "side": np.where(x + (0 if isc else 2.5) > line, "Over", "Under")})
    bars = alt.Chart(ch).mark_bar().encode(
        x=alt.X("x:Q", title=pm.MARKETS[market]), y=alt.Y("p:Q", title="Probability", axis=alt.Axis(format="%")),
        color=alt.Color("side:N", scale=alt.Scale(domain=["Under", "Over"], range=["#94a3b8", "#22c55e"]), legend=None),
        tooltip=[alt.Tooltip("x:Q"), alt.Tooltip("p:Q", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"x": [line]})).mark_rule(color="#ef4444", strokeWidth=2).encode(x="x:Q")
    st.altair_chart((bars + rule).properties(height=220), width="stretch")


def _buildup(market: str, kind: str, d: dict, mu: float) -> str:
    if market in ("receptions", "rec_yards"):
        eff = d["est_cr"] if market == "receptions" else d["est_ypt"]
        base = d["E_tgt"] * eff
        effs = f"× catch rate {eff:.0%}" if market == "receptions" else f"× {eff:.1f} yds/target"
        return (f"Team targets/g **{d['est_team_tpg']:.1f}** × his share **{d['tshare_adj']:.1%}** "
                f"= **{d['E_tgt']:.1f}** targets {effs} = {base:.1f}  \n"
                f"Game adjustments ×{mu / base:.2f} (spread, total, opponent targets allowed ×{d['opp_tgt_ratio']:.2f}) "
                f"→ **{mu:.1f}**")
    if market in ("carries", "rush_yards") and kind == "qb":
        base = d["E_qcar"] * (d["est_qypc"] if market == "rush_yards" else 1)
        effs = f" × {d['est_qypc']:.2f} YPC = {base:.1f}" if market == "rush_yards" else ""
        return (f"His carries per start (this season, blended with his last two) **{d['E_qcar']:.1f}**{effs}  \n"
                f"Game adjustments ×{mu / base:.2f} (spread, total; underdog QBs run a bit more) → **{mu:.1f}**")
    if market in ("carries", "rush_yards"):
        base = d["E_car0"] * (d["est_ypc"] if market == "rush_yards" else 1)
        effs = f"× {d['est_ypc']:.2f} YPC = {base:.1f}" if market == "rush_yards" else ""
        return (f"Team RB carries/g **{d['est_team_cpg']:.1f}** × his share **{d['cshare_adj']:.0%}** "
                f"= **{d['E_car0']:.1f}** carries {effs}  \n"
                f"Game adjustments ×{mu / base:.2f} (spread, total, opponent carries allowed ×{d['opp_car_ratio']:.2f}"
                + (f", YPC allowed ×{d['opp_ypc_ratio']:.2f}" if market == "rush_yards" else "") + f") → **{mu:.1f}**")
    base = d["E_pass0"]
    return (f"Team attempts/g **{d['est_team_att']:.1f}** × starter share {d['est_share']:.0%} × "
            f"**{d['est_ypa']:.2f}** yds/att = {base:.0f}  \n"
            f"Game adjustments ×{mu / base:.2f} (spread, total, opp attempts allowed ×{d['opp_att_ratio']:.2f}, "
            f"YPA allowed ×{d['opp_ypa_ratio']:.2f}) → **{mu:.0f}**")


ROLE_COLS = ["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "TE2"]


def team_roles_table(team: str) -> pd.DataFrame:
    """One row per game this season (plus the upcoming one): who the model had in each role."""
    season = _season()
    R = _projections(season)
    h = R["history"]
    h = h[(h["team"] == team) & (h["season"] == season)]
    h = h[h["upcoming"] | (h["offense_pct"].fillna(0) > 0) | (h["targets"].fillna(0) + h["carries"].fillna(0) > 0)]
    q = R["qb_history"]
    q = q[(q["team"] == team) & (q["season"] == season)]
    rows = []
    for (wk, gid), g in h.groupby(["week", "game_id"]):
        up = bool(g["upcoming"].any())
        row = {"Wk": int(wk), "Opp": g["opp"].iloc[0] if "opp" in g else ""}
        qq = q[q["game_id"] == gid]
        if len(qq):
            x = qq.iloc[0]
            row["QB"] = x["name"] + ("" if up or pd.isna(x.get("attempts")) else f" · {x['attempts']:.0f} att")
        for role in ROLE_COLS[1:]:
            p = g[g["role"] == role]
            if p.empty:
                row[role] = "—"
                continue
            is_rb = role.startswith("RB")
            share, act = ("cshare_adj", "carries") if is_rb else ("tshare_adj", "targets")
            row[role] = "; ".join(
                f"{r['name']} {r[share]:.0%}" + ("" if up or pd.isna(r[act]) else f" → {r[act]:.0f}{' car' if is_rb else ' tgt'}")
                for _, r in p.sort_values(share, ascending=False).iterrows())
        row["Wk"] = f"{int(wk)} (next)" if up else str(int(wk))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.reindex(columns=["Wk", "Opp"] + ROLE_COLS) if len(out) else out


TM_OUT_TSHARE = 0.12   # WR/TE regular: 12%+ of team targets in his games for the team this season
TM_OUT_CSHARE = 0.25   # RB regular: 25%+ of team carries


def _teammates_out(H: pd.DataFrame, team: str, season: int, positions: list[str], skip_id: str) -> dict:
    """week -> 'K. Walker (31%), ...': regulars at `positions` on `team` who did not play that week.
    A regular counts as out from week 1 (or, if he joined from another team mid-season, after his first game here),
    and not once he has played for another team.
    Share in brackets = his share of team targets (WR/TE) or carries (RB) in the games he played for the team."""
    S = H[(H["season"] == season) & (~H["upcoming"])]
    T = S[S["team"] == team]
    weeks = sorted(T["week"].unique())
    M = T[T["pos"].isin(positions) & (T["player_id"] != skip_id)]
    if M.empty:
        return {}
    a = M.groupby(["player_id", "pos"]).agg(name=("name", "last"), first=("week", "min"), tg=("targets", "sum"),
                                            ttg=("team_targets", "sum"), car=("carries", "sum"),
                                            tcar=("team_carries", "sum")).reset_index()
    a["share"] = np.where(a["pos"] == "RB", a["car"] / a["tcar"].clip(lower=1), a["tg"] / a["ttg"].clip(lower=1))
    a = a[np.where(a["pos"] == "RB", a["share"] >= TM_OUT_CSHARE, a["share"] >= TM_OUT_TSHARE)]
    played = set(zip(T["player_id"], T["week"]))
    O = S[S["team"] != team]                                    # his games for other teams this season
    out = {}
    for w in weeks:
        names = []
        for p in a.sort_values("share", ascending=False).itertuples(index=False):
            ow = O.loc[O["player_id"] == p.player_id, "week"]
            joined = ow.lt(p.first).any()                          # came from another team mid-season
            left = ow.gt(p.first).any() and ow[ow > p.first].min() <= w
            on_team = (w > p.first) if joined else True            # otherwise on the team from week 1
            if on_team and (p.player_id, w) not in played and not left:
                first, *rest = str(p.name).split(" ", 1)
                names.append(f"{first[:1]}. {rest[0] if rest else first} ({p.share:.0%})")
        out[w] = ", ".join(names)
    return out


def _result_weather(G: pd.DataFrame, team: str, game_ids) -> pd.DataFrame:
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
            wx.append(f"{t}, {v}")
        else:
            wx.append("—")
    return pd.DataFrame({"Result": res, "Weather": wx}, index=g.index)


def _game_log(R: dict, r: dict) -> None:
    season = R["players"]["season"].max()
    H = R["history"]
    if r["kind"] == "qb":
        h = R["qb_history"]
        h = h[(h["qb_id"] == r["player_id"]) & h["played"] & (h["season"] == season)]
        log = pd.DataFrame({"Wk": h["week"], "Opp": h["opp"], "Att": h["attempts"], "Pass yds": h["passing_yards"],
                            "Car": h["carries"], "Rush yds": h["rushing_yards"]})
        out_pos, out_label = ["WR", "TE"], "WR/TE out"
    else:
        h = H[(H["player_id"] == r["player_id"]) & (~H["upcoming"]) & (H["season"] == season)]
        log = pd.DataFrame({"Wk": h["week"], "Opp": h["opp"], "Role": h["role"], "Snap %": h["offense_pct"],
                            "Tgt": h["targets"], "Rec": h["receptions"], "Rec yds": h["receiving_yards"],
                            "Car": h["carries"], "Rush yds": h["rushing_yards"]})
        pos = h["pos"].iloc[-1] if len(h) else None
        out_pos, out_label = [pos], f"{pos}s out" if pos else "Teammates out"
    if len(log):
        rw = pd.concat([_result_weather(R["games"], t, g) for t, g in h.groupby("team")["game_id"]]) if len(h) else None
        log.insert(2, "Result", h["game_id"].map(rw["Result"]).fillna("—").to_numpy() if rw is not None else "—")
        log.insert(3, "Weather", h["game_id"].map(rw["Weather"]).fillna("—").to_numpy() if rw is not None else "—")
        tm = {}
        for t in h["team"].unique():
            tm.update({(t, w): s for w, s in _teammates_out(H, t, season, out_pos, r["player_id"]).items()})
        log[out_label] = [tm.get((t, w), "") or "—" for t, w in zip(h["team"], h["week"])]
    if len(log):
        num = [c for c in log.columns if c not in ("Wk", "Opp", "Role", "Snap %", "Result", "Weather", out_label)]
        avg = pd.DataFrame([{"Wk": "Avg", "Opp": "", **{c: log[c].mean() for c in num}}])
        out = pd.concat([log.sort_values("Wk").astype({"Wk": str}), avg], ignore_index=True)
        fmt = {c: "{:.0f}" for c in num}
        fmt.update({"Snap %": "{:.0%}"})
        st.dataframe(out.style.format(fmt, na_rep="—").format({c: "{:.1f}" for c in num}, subset=pd.IndexSlice[out.index[-1:], num]),
                     hide_index=True, width="stretch", height=35 * (len(out) + 1) + 3)   # full height: no inner scroll bar
    else:
        st.caption("No games yet this season.")


# --------------------------------------------------------------------------
def render():
    season = _season()
    opts = _out_options(season)
    label = {r.player_id: f"{r.name} · {r.team} {r.pos}" for r in opts.itertuples(index=False)}
    auto = _projections(season, ())["out"]
    auto = auto[auto["inj_status"].isin(["Out", "IR/reserve"])]
    # ---------------- one compact control row
    c_mk, c_bk, c_tm, c_out, c_only, c_odds, c_ln = st.columns([2.2, 1.6, 1.8, 3.2, 1.3, 1.1, 0.9],
                                                               vertical_alignment="bottom")
    market = c_mk.selectbox("Market", list(pm.MARKETS), index=list(pm.MARKETS).index("pass_yards"),
                            format_func=pm.MARKETS.get, key="pm_market")
    official = ", ".join(f"{n} ({t}{', IR' if s_ == 'IR/reserve' else ''})"
                         for n, t, s_ in zip(auto["name"], auto["team"], auto["inj_status"])) or "none posted yet"
    picked = c_out.multiselect(
        "Ruled out", options=list(label), format_func=label.get, key="pm_out", placeholder="Add players…",
        help="Removes the player and shifts his usage to teammates; roles re-rank. Only mark players who are "
             f"ruled out — questionable players stay in. Applied automatically (official Out, and IR/reserve from "
             f"NFL rosters, which can lag a day or two): {official}.")
    R = _projections(season, tuple(sorted(picked)))
    out_by_team = R["out"].groupby("team")["name"].apply(list).to_dict() if len(R["out"]) else {}

    # ---------------- odds
    key = _api_key()
    payload = od.cached()
    if key:
        credits = (payload or {}).get("usage", {}).get("x-requests-remaining", "?")
        if c_odds.button("Odds", icon=":material/refresh:", width="stretch",
                         help=f"Pull latest props (~5 credits per game). Credits left: {credits}."):
            games = R["games"]
            nxt = games[games["game_id"].isin(R["players"]["game_id"]) & games["home"]]
            with st.spinner("Pulling player props…"):
                try:
                    payload = od.fetch(key, set(zip(nxt["team"], nxt["opp"])))
                except Exception as e:
                    st.error(f"Odds pull failed: {e}")
    else:
        c_odds.button("Odds", icon=":material/refresh:", width="stretch", disabled=True,
                      help="No ODDS_API_KEY in the app's Secrets. Enter lines by hand under ✎.")

    wide = od.parse(payload) if payload else pd.DataFrame()
    books = ["Consensus"] + (sorted(wide["book"].dropna().unique()) if len(wide) else [])
    every = pd.concat([R["players"][["player_id", "name", "team"]],
                       R["qbs"].rename(columns={"qb_id": "player_id"})[["player_id", "name", "team"]]])
    if len(wide):
        wide = od.match_players(wide, every, pm.norm_name)

    book = c_bk.selectbox("Book", books, key="pm_book")
    teams = c_tm.multiselect("Teams", sorted(R["players"]["team"].unique()), key="pm_teams", placeholder="All")
    only_lines = c_only.toggle("Lined only", value=False, key="pm_only", help="Only players with a line")
    lines_box = c_ln.popover("✎", help="Enter or override lines by hand", width="stretch")
    lines = od.consensus(wide, book) if len(wide) else pd.DataFrame()

    force = set(lines.loc[lines["market"] == market, "player_id"]) if len(lines) else set()
    df = _market_frame(R, market, force)
    df = _attach_lines(df, lines, market)

    # manual lines (session only) override pulled lines
    man_key = f"manual_{market}"
    manual = st.session_state.get(man_key)
    if manual is not None and len(manual):
        for r in manual.dropna(subset=["Line"]).itertuples(index=False):
            i = df.index[df["Player"] == r.Player]
            if len(i):
                df.loc[i, "line"] = r.Line
                df.loc[i, "over"] = r.Over if pd.notna(r.Over) else -110
                df.loc[i, "under"] = r.Under if pd.notna(r.Under) else -110
                po, _ = od.implied_no_vig(df.loc[i, "over"], df.loc[i, "under"])
                df.loc[i, "book_p_over"] = po
                df.loc[i, "n_books"] = 0

    if teams:
        df = df[df["team"].isin(teams)]
    if only_lines:
        df = df[df["line"].notna()]
    df = _probabilities(df, R["dist"], market)

    # opponent text + rank for non-receiving markets (rank within this week's opponents)
    if "opp_text" not in df:
        df["opp_text"] = ""
    nr = df["opp_text"].isna() | (df["opp_text"] == "")
    if nr.any():
        # rank against all 32 defenses this season (1st = allows the least), independent of any filter
        G = R["games"]
        g = G[G["played"] & (G["season"] == G["season"].max())]
        stat_col = {"carries": "team_carries", "rush_yards": "team_rush_yds"}.get(market)
        qcol = {"carries": "qb_car_pg", "rush_yards": "qb_rush_pg"}.get(market)
        full = {"rb": g.groupby("opp")[stat_col].mean() if stat_col else None,
                "qb": R["qb_def"][qcol] if qcol else None,
                "pass": g.groupby("opp")["team_pyds"].mean()}
        for grp, idx in df[nr].groupby("opp_group").groups.items():
            allv = full.get(grp)
            if allv is None:
                allv = df.loc[idx].groupby("opp")["opp_val"].first()
            rk = df.loc[idx, "opp"].map(allv.rank(ascending=True, method="min"))
            df.loc[idx, "opp_text"] = [f"{v:.1f} {lab} ({_ordinal(k)})" if pd.notna(v) else "—"
                                       for v, lab, k in zip(df.loc[idx, "opp_val"], df.loc[idx, "opp_label"], rk)]
    home = R["games"].set_index(["game_id", "team"])["home"]
    df["Opp"] = [("" if home.get((g, t), True) else "@") + o for g, t, o in zip(df["game_id"], df["team"], df["opp"])]
    df["Game"] = [f"{t} {'@' if o.startswith('@') else 'v'} {o.lstrip('@')}" for t, o in zip(df["team"], df["Opp"])]
    df["Flags"] = [_flags(r, out_by_team) for r in df.to_dict("records")]
    df = df.sort_values(["edge", "mu"], ascending=[False, False], na_position="last").reset_index(drop=True)

    show = pd.DataFrame({
        "Player": df["Player"], "Pos": df["Pos"], "Game": df["Game"],
        "Season /g": df["season_pg"], "Last 4": df["l4_pg"], "Usage": df["Usage"], "Opp allows": df["opp_text"],
        "Proj": df["mu"], "Line": df["line"], "P(over)": df["p_over"], "Book P(over)": df["book_p_over"],
        "Pick": df["side"], "Edge": df["edge"], "Track record": df["track"], "Flags": df["Flags"],
    })
    for c in ["Line", "P(over)", "Book P(over)", "Edge"]:  # None -> NaN so blanks show as "—"
        show[c] = pd.to_numeric(show[c], errors="coerce")
    show["Pick"] = show["Pick"].where(show["Pick"].notna(), "—")
    def hl(v):
        if pd.isna(v):
            return ""
        return "background-color: rgba(34,197,94,.35); font-weight:600" if v >= EDGE_MIN else ""
    fmt = {"Season /g": "{:.1f}", "Last 4": "{:.1f}", "Proj": "{:.1f}",
           "Line": "{:.1f}", "P(over)": "{:.0%}", "Book P(over)": "{:.0%}",
           "Edge": "{:+.1%}"}
    troi = df["track_roi"].to_numpy()

    def tr_color(col):
        out = []
        for v in troi:
            if v != v:
                out.append("")
            else:
                a = min(abs(v) / 0.20, 1) * 0.45 + 0.08
                out.append(f"background-color: rgba({'34,197,94' if v > 0 else '239,68,68'},{a:.2f})")
        return out
    sty = show.style.format(fmt, na_rep="—").map(hl, subset=["Edge"]).apply(tr_color, subset=["Track record"])
    usage_help = {"receptions": "Target share · projected targets", "rec_yards": "Target share · projected targets",
                  "carries": "RBs: carry share · YPC. QBs: carries/g · YPC", "rush_yards": "RBs: carry share · YPC. QBs: carries/g · YPC",
                  "pass_yards": "Attempts/g · yards per attempt"}[market]
    cc = {"Player": st.column_config.TextColumn(width=160),
          "Pos": st.column_config.TextColumn(width=42),
          "Game": st.column_config.TextColumn(width=88),
          "Season /g": st.column_config.NumberColumn("Season", width=58, help="Per game this season"),
          "Proj": st.column_config.NumberColumn(width=52),
          "Line": st.column_config.NumberColumn(width=50),
          "Pick": st.column_config.TextColumn(width=50),
          "Edge": st.column_config.NumberColumn(width=58),
          "Track record": st.column_config.TextColumn(width=118, help=(
              "How past picks like this one did at DraftKings: same market, position, side (over/under) and edge "
              "bucket (5-10%, 10-15%, 15-20%, 20%+). Reads ROI · hit rate (bets). Green = profitable group, red = "
              "losing group; uncolored = under 30 graded bets. Out-of-sample grading of the current model; "
              "rebuild with model/track_record.py after grading new weeks.")),
          "Usage": st.column_config.TextColumn(width=104, help=usage_help),
          "Opp allows": st.column_config.TextColumn(width=110, help="Per game this season (rank of 32 defenses, 1st = toughest, 32nd = easiest). "
                                                       "RB = all non-QB rushing."),
          "Last 4": st.column_config.NumberColumn(width=52, help="Per game, last 4 games played"),
          "Book P(over)": st.column_config.NumberColumn("Book", width=50, help="Book's P(over), margin removed"),
          "P(over)": st.column_config.NumberColumn("Model", width=52, help="Model P(over)"),
          "Flags": st.column_config.TextColumn(width=420, help="Injury status, wind 15+ mph, cold under 40F and rain chance 50%+ (forecast, outdoor games; rain is info only; cold lowers passing/receiving and raises RB rushing from 50F down), off bye, rest +/- (days of rest vs opponent, 3+ apart; info only), OL out / opp D out (missing starters from the injury report; only opposing CBs out changes a projection: QB passing +4% each), small sample, new team, returning, teammates out")}
    # table fills the rest of the window (CSS in app.py), so headers stay visible and the page doesn't scroll
    event = st.dataframe(sty, hide_index=True, width="stretch", height=600, key=f"pm_table_{market}",
                         column_config=cc, on_select="rerun", selection_mode=["single-row", "single-cell"])
    sel = event.selection if event is not None and hasattr(event, "selection") else {}
    rows, cells = list(sel.get("rows", [])), list(sel.get("cells", []))
    token, action = None, None
    if cells:  # click a Player cell -> player window; an Opp allows cell -> that defense's game log
        i, col = cells[0]
        if col == "Opp allows":
            token, action = ("def", market, df.iloc[i]["opp"]), "def"
        elif col == "Player":
            token, action = ("player", market, df.iloc[i]["player_id"]), "player"
            rows = [i]
    elif rows:
        token, action = ("player", market, df.iloc[rows[0]]["player_id"]), "player"
    if token is None:
        st.session_state["pm_last_open"] = None
    elif st.session_state.get("pm_last_open") != token:
        st.session_state["pm_last_open"] = token
        if action == "player":
            _player_window(R, market, df.iloc[rows[0]].to_dict())
        else:
            row = df.iloc[cells[0][0]]
            _defense_window(R, market, row["opp"], qb=row.get("Pos") == "QB")

    # ---------------- manual lines (popover in the control row)
    with lines_box:
        base = st.session_state.get(man_key)
        if base is None:
            base = pd.DataFrame({"Player": df["Player"].sort_values().tolist(), "Line": np.nan, "Over": np.nan, "Under": np.nan})
        ed = st.data_editor(base, hide_index=True, height=420, width=460, key=f"ed_{market}",
                            column_config={"Player": st.column_config.TextColumn(disabled=True),
                                           "Line": st.column_config.NumberColumn(step=0.5),
                                           "Over": st.column_config.NumberColumn(help="American odds, e.g. -115"),
                                           "Under": st.column_config.NumberColumn(help="American odds, e.g. -105")})
        if st.button("Apply lines", key=f"apply_{market}"):
            st.session_state[man_key] = ed
            st.rerun()
        if len(wide):
            unmatched = wide[wide["player_id"].isna()]["player_raw"].unique()
            if len(unmatched):
                st.caption(f"Not matched from the odds feed: {', '.join(sorted(unmatched))}")
