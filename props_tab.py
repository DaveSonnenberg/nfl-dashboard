"""Props tab: projections vs sportsbook lines for receptions, receiving yards,
rush attempts, rushing yards (RBs + QBs) and passing yards."""
from __future__ import annotations

import os
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import box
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

def _track_help(market: str) -> str:
    """Track record for this market as a markdown table (Proj column header tooltip)."""
    tr = _track_record()
    rows = [(k.split("|"), v) for k, v in tr["groups"].items() if k.startswith(market + "|")]
    if not rows:
        return ""
    order = {"5-10": 0, "10-15": 1, "15-20": 2, "20+": 3}
    rows.sort(key=lambda x: (x[0][1], x[0][2], order.get(x[0][3], 9)))
    lines = ["**Model track record** at DraftKings by edge (model P minus the book's P, margin removed) "
             f"({tr['meta'].get('source', '')}):", "", "| Pos | Side | Edge | ROI | Hit | Bets |", "|---|---|---|---|---|---|"]
    for (_, pos, side, b), v in rows:
        lines.append(f"| {pos} | {side} | {b}% | {v['roi']:+.0%} | {v['hit']:.0%} | {v['n']} |")
    return "\n".join(lines)


LINE_HIST = "history/props_lines_history.csv"
BIG_MISS = 15      # yards vs the line, two games running -> flag
HIST_MARKETS = {"receptions", "rec_yards", "carries", "rush_yards", "pass_yards"}   # markets in the line history


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _line_history(market: str, season: int) -> pd.DataFrame:
    """DraftKings main line (prices closest to even) per player-game for one market and season."""
    from pathlib import Path
    try:
        L = pd.read_csv(Path(pm.__file__).parent / LINE_HIST)
    except (OSError, ValueError):
        return pd.DataFrame()
    L = L[(L["book"] == "DraftKings") & (L["market"].astype(str) == market) & (L["season"] == season)]
    L = L.dropna(subset=["line", "over", "under"]).copy()
    L["gap"] = (L["over"].abs() - L["under"].abs()).abs()
    L = L.sort_values(["gap", "snapshot"], ascending=[True, False]).drop_duplicates(["game_id", "player_raw"])
    L["key"] = L["player_raw"].map(pm.norm_name)
    return L[["game_id", "week", "key", "line"]]


def _player_lines(R: dict, market: str, season: int) -> pd.DataFrame:
    """This season's lined games per player: player_id, week, game_id, opp (with @), line, actual, margin."""
    if market not in HIST_MARKETS:
        return pd.DataFrame()
    L = _line_history(market, season)
    if L.empty:
        return L
    H = R["history"]
    H = H[(~H["upcoming"]) & (H["season"] == season)]
    Q = R["qb_history"]
    Q = Q[Q["played"] & (Q["season"] == season)].rename(columns={"qb_id": "player_id"})
    if market in ("rec_yards", "receptions"):
        A = H.assign(actual=H["receiving_yards" if market == "rec_yards" else "receptions"])
    elif market in ("rush_yards", "carries"):
        c = "rushing_yards" if market == "rush_yards" else "carries"
        A = pd.concat([H.assign(actual=H[c]), Q.assign(actual=Q[c])])
    else:
        A = Q.assign(actual=Q["passing_yards"])
    A = A[["player_id", "name", "team", "game_id", "opp", "actual"]].copy()
    A["key"] = A["name"].map(pm.norm_name)
    X = L.merge(A.drop_duplicates(["game_id", "key"]), on=["game_id", "key"])
    home = X["game_id"].str.split("_").str[3]
    X["opp"] = np.where(X["team"] == home, "", "@") + X["opp"]
    X["margin"] = X["actual"] - X["line"]
    return X.sort_values(["player_id", "week"], ascending=[True, False])


def _ou_summary(g: pd.DataFrame) -> str:
    """'actual avg vs line avg · overs (%) / unders (%)' for a block of lined games (same games for both averages)."""
    n = len(g); no = int((g["margin"] > 0).sum()); nu = int((g["margin"] < 0).sum())
    return f"{g['actual'].mean():.1f} vs {g['line'].mean():.1f} · {no} ({no / n:.0%}) / {nu} ({nu / n:.0%})"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _mkt_record() -> str:
    """Running record of the DK-vs-market signal (model/dk_mkt_track.csv, rebuilt weekly)."""
    from pathlib import Path
    try:
        T = pd.read_csv(Path(pm.__file__).parent / "model" / "dk_mkt_track.csv")
    except (OSError, ValueError):
        return ""
    d = T[T["market"].isin(["rec_yards", "rush_yards"]) & (T["side"] == "under") & T["roi_lean"].notna()]
    if d.empty:
        return ""
    def rec(x):
        g = x[x["result"] != "push"]
        return f"{(g['result'] == 'under').mean():.0%} unders, {x['roi_lean'].mean():+.1%} ROI ({len(x)} bets)"
    cur = int(d["season"].max())
    return (f" Signal, not a rule. Record when DK was 1.5+ rec/rush yards above the market, betting the DK under: "
            f"{cur} {rec(d[d['season'] == cur])}; all tracked seasons {rec(d)}; through week "
            f"{int(d.loc[d['season'] == cur, 'week'].max())}.")


@st.cache_data(ttl=600, show_spinner=False)
def _lines_missing(season: int) -> pd.DataFrame:
    import lines_refresh as lr
    return lr.missing(season)


def _lines_button(col, key: str | None, season: int):
    """Lines: add closing lines for completed games to the line history, rebuild the trackers, save to GitHub."""
    import lines_refresh as lr
    try:
        token = st.secrets.get("GITHUB_TOKEN")
    except Exception:
        token = None
    box = col.popover("Lines", icon=":material/history:", width="stretch",
                      help="Add closing prop lines for completed games to the line history (Season / Last 4 vs "
                           "line, flags and track records). Click any time after Monday night's game.")
    with box:
        if not key:
            st.warning("No ODDS_API_KEY in the app's Secrets.")
            return
        try:
            G = _lines_missing(season)
        except Exception as e:
            st.error(f"Couldn't check the schedule: {e}")
            return
        if G.empty:
            st.success(f"Line history is up to date through {season} week {int(lr.hp.games([season])['week'].max())}.")
            return
        wk = ", ".join(str(w) for w in sorted(G["week"].unique()))
        st.write(f"**{len(G)} completed games** missing (week {wk}) · about **{lr.estimate(G):,} credits** "
                 f"(stops if credits left fall below {lr.CREDIT_FLOOR:,}).")
        if not token:
            st.warning("No GITHUB_TOKEN in the app's Secrets: new lines would be lost when the app restarts. "
                       "Add a fine-grained GitHub token (nfl-dashboard only, Contents: Read and write).")
        if st.button("Pull and save", type="primary", disabled=not token, key="lines_go"):
            bar, line = st.progress(0.0), st.empty()

            def prog(k, n, gid, s):
                bar.progress(min(k / max(n, 1), 1.0))
                line.caption(f"{k}/{n} · {gid} · credits used {s['used']:.0f}")

            try:
                with st.spinner("Pulling lines, rebuilding trackers, saving to GitHub…"):
                    r = lr.refresh(key, token, season, prog)
            except Exception as e:
                st.error(f"Lines refresh failed: {e}")
                return
            st.cache_data.clear()
            left = "?" if r["remaining"] is None else f"{r['remaining']:,.0f}"
            msg = f"Added {r['rows']:,} lines from {r['games']} games · credits used {r['used']:.0f}, left {left}."
            (st.warning if r["stop"] else st.success)(msg + (f" Stopped early: {r['stop']}." if r["stop"] else ""))
            for nm, v in r["records"].items():
                if isinstance(v, tuple) and v[0]:
                    st.caption(f"{r['records']['season']} {nm}: {v[1]:.0%} hit, {v[2]:+.1%} ROI ({v[0]} bets)")
            if r["empty"] or r["unmatched"]:
                st.caption(f"No lines posted for {r['empty'] + len(r['unmatched'])} game(s); they'll show as "
                           f"missing again.")
            if r["saved_to_github"]:
                st.caption("Saved to GitHub. The app reloads with the new lines in a minute or so.")


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _box_record() -> str:
    """Running record of the Heavy box D signal (model/box_track.csv, rebuilt weekly)."""
    from pathlib import Path
    try:
        T = pd.read_csv(Path(pm.__file__).parent / "model" / "box_track.csv")
    except (OSError, ValueError):
        return ""
    d = T[(T["signal"] == "heavy_box_rb_under") & T["roi"].notna()]
    if d.empty:
        return ""
    def rec(x):
        g = x[x["result"] != "push"]
        return f"{(g['result'] == 'under').mean():.0%} unders, {x['roi'].mean():+.1%} ROI ({len(x)} bets)"
    cur = int(d["season"].max())
    return (f" Heavy box D (RB rushing yards): the opponent is in the top third of defenses for stacking the box on "
            f"early-down runs, net of who they played (FTN charting); the projection already includes about -5% per "
            f"sd. Signal, not a rule. DK under record: {cur} {rec(d[d['season'] == cur])}; all tracked seasons "
            f"{rec(d)}; through week {int(d.loc[d['season'] == cur, 'week'].max())}.")


def _mkt_gap(wide: pd.DataFrame, book: str, market: str) -> pd.Series:
    """Chosen book's main line minus the median main line of the other books (3+ books), per player_id."""
    if wide is None or not len(wide) or not book or book == "Consensus" or "player_id" not in wide:
        return pd.Series(dtype=float)
    w = wide[(wide["market"] == market)].dropna(subset=["player_id", "line", "over", "under"]).copy()
    if w.empty:
        return pd.Series(dtype=float)
    po, _ = od.implied_no_vig(w["over"], w["under"])
    w["dist"] = np.abs(np.asarray(po, float) - 0.5)
    w = w.sort_values("dist").drop_duplicates(["player_id", "book"])
    mine = w[w["book"] == book].set_index("player_id")["line"]
    oth = w[w["book"] != book].groupby("player_id").agg(med=("line", "median"), n=("book", "nunique"))
    oth = oth[oth["n"] >= MKT_MIN_BOOKS]
    return (mine - oth["med"]).dropna()


def _ou(m: float) -> str:
    return "O" if m > 0 else "U" if m < 0 else "P"


def _line_cols(X: pd.DataFrame, flag_streaks: bool = True) -> pd.DataFrame:
    """Per player: last-4 text, season text, streak flag (yardage markets only: the 15-yard rule was tested there)."""
    rows = []
    for pid, g in X.groupby("player_id", sort=False):
        season, l4 = _ou_summary(g), _ou_summary(g.head(4))
        n = len(g)
        flag = ""
        if flag_streaks and n >= 2 and g["week"].iloc[0] - g["week"].iloc[1] <= 2:
            m1, m2 = g["margin"].iloc[0], g["margin"].iloc[1]
            if m1 <= -BIG_MISS and m2 <= -BIG_MISS:
                flag = f"2 straight {BIG_MISS}+ under line"
            elif m1 >= BIG_MISS and m2 >= BIG_MISS:
                flag = f"2 straight {BIG_MISS}+ over line"
        rows.append((pid, l4, season, flag))
    return pd.DataFrame(rows, columns=["player_id", "l4_lines", "season_lines", "line_flag"])


MKT_MIN_BOOKS = 3          # other books needed for a market median
MKT_BOOK = "DraftKings"    # the book the vs-market flag is computed for
MKT_FLAG = {"yards": 1.5, "count": 0.5}   # flag when the chosen book is this far from the market median
PROJ_SHADE_FROM, PROJ_SHADE_FULL = 0.05, 0.30   # Proj shading: starts 5% off the line, full at 30%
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
        "ret": rb["returning"].fillna(False), "opp_box": rb.get("opp_box"),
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
    defense_log.show(kind, season, opp, history=R["history"], key="pm", games=R["games"],
                     absences=R.get("absences"), roster=R.get("roster"))


@st.dialog("Season vs line", width="medium")
def _line_log_window(market: str, name: str, g: pd.DataFrame):
    label = pm.MARKETS.get(market, market)
    st.markdown(f"**{name}** · {label} · DraftKings line 15 minutes before kickoff")
    if g is None or g.empty:
        st.caption("No DraftKings lines on file for this player this season.")
        return
    st.caption(f"Season: {_ou_summary(g)} · Last 4: {_ou_summary(g.head(4))}")
    t = pd.DataFrame({"Wk": g["week"].astype(int), "Opp": g["opp"], "Line": g["line"], "Actual": g["actual"],
                      "+/-": g["margin"], "O/U": [_ou(m) for m in g["margin"]]})

    def ou_color(col):
        return ["background-color: rgba(34,197,94,.30)" if v == "O" else
                "background-color: rgba(239,68,68,.30)" if v == "U" else "" for v in col]
    sty = t.style.format({"Line": "{:g}", "Actual": "{:.0f}", "+/-": "{:+.1f}"}).apply(ou_color, subset=["O/U"])
    st.dataframe(sty, hide_index=True, width="stretch", height=35 * (len(t) + 1) + 3)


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
    _game_log(R, r, market)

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


OUT_COL = "Teammates out"
REC_MARKETS = ("receptions", "rec_yards")


def log_widths(columns, out_col: str | None = None, wide: int = 560) -> dict:
    """Narrow fixed widths for every column so the out column gets the room (px)."""
    w = {"Wk": 40, "Opp": 48, "Result": 76, "Weather": 132, "Role": 48, "Snap %": 56}
    cfg = {c: st.column_config.Column(width=w.get(c, 58)) for c in columns if c != out_col}
    if out_col in columns:
        cfg[out_col] = st.column_config.TextColumn(width=wide, help="Regulars who missed the game. WR/TE/RB: share of "
                                                   "team targets (WR/TE) or carries (RB) in their games. QB/OL: "
                                                   "starters who missed while on the injury report or a reserve list.")
    return cfg


def _game_log(R: dict, r: dict, market: str = "rec_yards") -> None:
    season = R["players"]["season"].max()
    H = R["history"]
    if r["kind"] == "qb":
        h = R["qb_history"]
        h = h[(h["qb_id"] == r["player_id"]) & h["played"] & (h["season"] == season)]
        log = pd.DataFrame({"Wk": h["week"], "Opp": h["opp"], "Att": h["attempts"], "Pass yds": h["passing_yards"],
                            "Car": h["carries"], "Rush yds": h["rushing_yards"]})
        out_pos = ["WR", "TE", "RB", "OL"]
    else:
        h = H[(H["player_id"] == r["player_id"]) & (~H["upcoming"]) & (H["season"] == season)]
        log = pd.DataFrame({"Wk": h["week"], "Opp": h["opp"], "Role": h["role"], "Snap %": h["offense_pct"],
                            "Tgt": h["targets"], "Rec": h["receptions"], "Rec yds": h["receiving_yards"],
                            "Car": h["carries"], "Rush yds": h["rushing_yards"]})
        out_pos = ["WR", "TE", "RB"] if market in REC_MARKETS else ["QB", "WR", "TE", "RB", "OL"]
    out_label = OUT_COL
    if len(log):
        rw = pd.concat([pm.result_weather(R["games"], t, g) for t, g in h.groupby("team")["game_id"]]) if len(h) else None
        log.insert(2, "Result", h["game_id"].map(rw["Result"]).fillna("—").to_numpy() if rw is not None else "—")
        log.insert(3, "Weather", h["game_id"].map(rw["Weather"]).fillna("—").to_numpy() if rw is not None else "—")
        tm = {}
        for t in h["team"].unique():
            tm.update({(t, w): s for w, s in pm.teammates_out(H, t, season, out_pos, r["player_id"],
                                                                   R.get("absences"), R.get("roster")).items()})
        log[out_label] = [tm.get((t, w), "") or "—" for t, w in zip(h["team"], h["week"])]
    if len(log):
        num = [c for c in log.columns if c not in ("Wk", "Opp", "Role", "Snap %", "Result", "Weather", out_label)]
        avg = pd.DataFrame([{"Wk": "Avg", "Opp": "", **{c: log[c].mean() for c in num}}])
        out = pd.concat([log.sort_values("Wk").astype({"Wk": str}), avg], ignore_index=True)
        fmt = {c: "{:.0f}" for c in num}
        fmt.update({"Snap %": "{:.0%}"})
        st.dataframe(out.style.format(fmt, na_rep="—").format({c: "{:.1f}" for c in num}, subset=pd.IndexSlice[out.index[-1:], num]),
                     hide_index=True, width="stretch", column_config=log_widths(out.columns, out_label),
                     height=35 * (len(out) + 1) + 3)   # full height: no inner scroll bar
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
    c_mk, c_bk, c_tm, c_out, c_only, c_odds, c_lr, c_ln = st.columns([2.2, 1.6, 1.8, 2.9, 1.3, 1.1, 1.1, 0.9],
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

    _lines_button(c_lr, key, season)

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
    gap_mkt = _mkt_gap(wide, MKT_BOOK, market)   # always DraftKings vs the rest, whatever Book is selected
    if len(gap_mkt):
        thr = MKT_FLAG["count" if market in COUNT_KEYS else "yards"]
        short = "DK"
        mf = {pid: f"{short} {g:+g} vs mkt" for pid, g in gap_mkt.items() if abs(g) >= thr}
        df["Flags"] = [" · ".join(x for x in (mf.get(pid, ""), f) if x) for pid, f in zip(df["player_id"], df["Flags"])]
    if market == "rush_yards" and "opp_box" in df:   # signal, not a rule (box.py; model/box_track.csv)
        hb = df["kind"].eq("skill") & (pd.to_numeric(df["opp_box"], errors="coerce") >= box.HEAVY_BOX)
        df["Flags"] = [" · ".join(x for x in ("Heavy box D" if h else "", f) if x) for h, f in zip(hb, df["Flags"])]
    XL = _player_lines(R, market, int(R["players"]["season"].max()))
    LC = _line_cols(XL, flag_streaks=market not in COUNT_KEYS)
    if len(LC):
        df = df.merge(LC, on="player_id", how="left")
        df["Flags"] = [" · ".join(x for x in (lf, f) if isinstance(x, str) and x)
                       for lf, f in zip(df["line_flag"], df["Flags"])]
    else:
        df = df.assign(l4_lines=np.nan, season_lines=np.nan)
    # biggest projection-vs-line gaps first (either direction), then players without a line by projection
    df["_gap"] = (df["mu"] / df["line"] - 1).abs()
    df = df.sort_values(["_gap", "mu"], ascending=[False, False], na_position="last").reset_index(drop=True)

    show = pd.DataFrame({
        "Player": df["Player"], "Pos": df["Pos"], "Game": df["Game"],
        "Season vs line": [s_ if isinstance(s_, str) else (f"{v:.1f} · no lines" if v == v else "—")
                           for s_, v in zip(df["season_lines"], df["season_pg"])],
        "Last 4 vs line": [s_ if isinstance(s_, str) else (f"{v:.1f} · no lines" if v == v else "—")
                           for s_, v in zip(df["l4_lines"], df["l4_pg"])],
        "Usage": df["Usage"], "Opp allows": df["opp_text"],
        "Proj": df["mu"], "Line": df["line"], "Flags": df["Flags"],
    })
    for c in ["Line"]:  # None -> NaN so blanks show as "—"
        show[c] = pd.to_numeric(show[c], errors="coerce")
    fmt = {"Proj": "{:.1f}", "Line": "{:.1f}"}
    gap = (df["mu"] / df["line"] - 1).to_numpy(float)   # projection vs line, as a share of the line

    def proj_color(col):  # red = projection well under the line, green = well over; none within 5%
        out = []
        for v in gap:
            if v != v or abs(v) < PROJ_SHADE_FROM:
                out.append("")
            else:
                a = 0.10 + 0.45 * min((abs(v) - PROJ_SHADE_FROM) / (PROJ_SHADE_FULL - PROJ_SHADE_FROM), 1)
                out.append(f"background-color: rgba({'34,197,94' if v > 0 else '239,68,68'},{a:.2f})")
        return out
    sty = show.style.format(fmt, na_rep="—").apply(proj_color, subset=["Proj"])
    usage_help = {"receptions": "Target share · projected targets", "rec_yards": "Target share · projected targets",
                  "carries": "RBs: carry share · YPC. QBs: carries/g · YPC", "rush_yards": "RBs: carry share · YPC. QBs: carries/g · YPC",
                  "pass_yards": "Attempts/g · yards per attempt"}[market]
    cc = {"Player": st.column_config.TextColumn(width=160),
          "Pos": st.column_config.TextColumn(width=42),
          "Game": st.column_config.TextColumn(width=88),
          "Proj": st.column_config.NumberColumn(width=52, help="Model projection. Shaded by distance from the line: "
                                                "red = projection under the line, green = over; no shade within 5%, "
                                                "darkest at 30%+. Sorted by that gap.\n\n" + _track_help(market)),
          "Season vs line": st.column_config.TextColumn(width=225, help="Games this season with a DraftKings line: "
                                                        "average actual vs average line · overs (%) / unders (%). Both "
                                                        "averages use the same games. 'no lines': per game over all games "
                                                        "played (any offensive snap). Click for the game log."),
          "Last 4 vs line": st.column_config.TextColumn(width=225, help="Last 4 games with a DraftKings line: average "
                                                        "actual vs average line · overs (%) / unders (%). 'no lines': last 4 "
                                                        "games played. Click for the game log."),
          "Line": st.column_config.NumberColumn(width=50),
          "Usage": st.column_config.TextColumn(width=104, help=usage_help),
          "Opp allows": st.column_config.TextColumn(width=110, help="Per game this season (rank of 32 defenses, 1st = toughest, 32nd = easiest). "
                                                       "RB = all non-QB rushing."),
          "Flags": st.column_config.TextColumn(width=420, help="Injury status, wind 15+ mph, cold under 40F and rain chance 50%+ (forecast, outdoor games; rain is info only; cold lowers passing/receiving and raises RB rushing from 50F down), DK +/-N vs mkt (DraftKings' line minus the median of 3+ other books, whatever Book is selected; needs an Odds pull; shown at 1.5+ yards or 0.5+ catches/carries; at DK, unders went 56-58% when DK was 1.5+ yards above the market in 2023-26)." + _mkt_record() + _box_record() + " Also: off bye, rest +/- (days of rest vs opponent, 3+ apart; info only), 2 straight 15+ under/over line (last two lined games; after two big unders, overs hit 56% in 2023-26), OL out / opp D out (missing starters from the injury report; only opposing CBs out changes a projection: QB passing +4% each), small sample, new team, returning, teammates out")}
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
        elif col in ("Season vs line", "Last 4 vs line"):
            token, action = ("lines", market, df.iloc[i]["player_id"]), "lines"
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
        elif action == "lines":
            row = df.iloc[cells[0][0]]
            _line_log_window(market, row["Player"], XL[XL["player_id"] == row["player_id"]] if len(XL) else XL)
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
