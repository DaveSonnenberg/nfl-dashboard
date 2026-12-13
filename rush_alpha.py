"""RB carry shares sum to ~92% of team carries vs ~97% actually captured: the 'vacated' share is only half
re-allocated (RUSH alpha 0.5). Test alpha 0.5 / 0.75 / 1.0 (scale shares up toward CAP_C), refit coefs per test season."""
import json, sys
import numpy as np, pandas as pd, nflreadpy as nfl
sys.path.insert(0, "."); sys.path.insert(0, "model")
import props_model as pm, weather, grade_lines as gl
raw = pm.load_raw(gl.SEASONS)
raw["sch"] = weather.fill_from_text(raw["sch"], nfl.load_pbp(gl.SEASONS).select(["game_id", "weather"]).unique().to_pandas())
B = pm.build(gl.SEASONS, include_upcoming=False, raw=raw); P0 = B["players"]; P0 = P0[~P0.upcoming].copy()
inj = nfl.load_injuries(list(gl.TEST)).to_pandas()
ST = inj.drop_duplicates(["season", "week", "gsis_id"], keep="last").set_index(["season", "week", "gsis_id"])["report_status"]
P0["inj_status"] = [ST.get((s, w, i)) for s, w, i in zip(P0.season, P0.week, P0.player_id)]
L = pd.read_csv(sys.argv[1]); L["market"] = L.market.astype(str)
DIST = json.loads(open("model/dist_specs.json").read())
tot = P0.groupby(["game_id", "team"]).est_cshare.transform("sum")
def dev(y, m):
    y = np.asarray(y, float); m = np.maximum(np.asarray(m, float), 1e-3)
    return np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)))
rows, res, T0 = [], [], None
for a in [0.5, 0.75, 1.0]:
    P = P0.copy()
    under = tot < pm.CAP_C
    sh = np.where(under, P.est_cshare * (1 + a * (pm.CAP_C / tot - 1)), P.cshare_adj)   # over-cap rows unchanged (already capped)
    s2 = pd.Series(sh, index=P.index).groupby([P.game_id, P.team]).transform("sum")
    sh = sh * np.where(s2 > pm.CAP_C, pm.CAP_C / s2, 1.0)
    P["E_car0"] = sh * P.est_team_cpg
    out = []
    for test, train in gl.TEST.items():
        tr = P[P.season.isin(train) & (P.c_g >= 1)]; te = P[P.season == test]
        q = te.inj_status.eq("Questionable").to_numpy()
        for mk, y in [("carries", "carries"), ("rush_yards", "rushing_yards")]:
            c = pm.fit_coefs(tr, mk, y)
            out.append(pd.DataFrame({"season": test, "game_id": te.game_id, "player_id": te.player_id, "name": te.name, "team": te.team,
                                     "pos": te.pos, "market": mk, "mu": pm.apply(te, mk, c) * np.where(q, pm.QUESTIONABLE_MULT[mk], 1.0),
                                     "actual": te[y], "inj": te.inj_status, "dist": mk, "E": te.E_car0}))
    R = pd.concat(out, ignore_index=True)
    for mk in ["carries", "rush_yards"]:
        for s in [2025, 2026]:
            m = (R.market == mk) & (R.pos == "RB") & (R.E >= 2) & (R.season == s)
            rows.append(dict(alpha=a, market=mk, season=s, mae=np.abs(R.actual - R.mu)[m].mean(), dev=dev(R.actual[m], R.mu[m]),
                             bias=(R.actual[m].sum() / R.mu[m].sum() - 1) * 100))
    if T0 is None:
        T0 = gl.lines_table(L, R.drop_duplicates(["player_id", "team"]))
    G = gl.grade(T0.merge(R[R.market == "rush_yards"], on=["game_id", "market", "player_id"]), DIST)
    G = G.dropna(subset=["line", "model_p", "actual"]); G = G[(G.result != "push") & (G.pos == "RB")]
    G["wk"] = G.game_id.str.split("_").str[1].astype(int)
    for per, m in [("2025", G.season == 2025), ("2026 wk1-9", (G.season == 2026) & (G.wk < 10)), ("2026 wk10-13", (G.season == 2026) & (G.wk >= 10))]:
        for lab, k in [("edge 5%+", G.edge >= .05), ("unders 20%+", (G.edge >= .2) & (G.pick == "under")), ("overs 5%+", (G.edge >= .05) & (G.pick == "over"))]:
            x = G[m & k]; res.append(dict(alpha=a, period=per, bets=lab, n=len(x), pl=x.profit.sum() * 5, roi=x.profit.mean()))
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).pivot_table(index=["market", "season"], columns="alpha", values=["mae", "dev", "bias"]).round(3).to_string())
D = pd.DataFrame(res)
t = D.pivot_table(index=["period", "bets"], columns="alpha", values="pl", sort=False).round(0); n = D.pivot_table(index=["period", "bets"], columns="alpha", values="n", sort=False)
print("\nDK RB rushing yds, $5 P/L (n):"); print(t.astype(int).astype(str).add(" (").add(n.astype(int).astype(str)).add(")").to_string())
