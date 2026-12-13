"""(1) Teammate-return adjustment for RECEIVING only (rushing off), graded out of sample like grade_lines.py.
(2) Why RB carries run ~7-8% above projection: decompose team carries x share x multipliers, by season/role."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "model"))
import props_model as pm
import weather
import grade_lines as gl

SEASONS = gl.SEASONS
raw = pm.load_raw(SEASONS)
wtxt = nfl.load_pbp(SEASONS).select(["game_id", "weather"]).unique().to_pandas()
raw["sch"] = weather.fill_from_text(raw["sch"], wtxt)
inj = nfl.load_injuries(list(gl.TEST)).to_pandas()
ST = inj.drop_duplicates(["season", "week", "gsis_id"], keep="last").set_index(["season", "week", "gsis_id"])["report_status"]
L = pd.read_csv(sys.argv[1]); L["market"] = L["market"].astype(str)
DIST = json.loads((ROOT / "model" / "dist_specs.json").read_text())
KEEP = ["E_tgt", "E_car0", "est_tshare", "tshare_adj", "est_cshare", "cshare_adj", "est_team_cpg", "team_carries", "role",
        "team_spread", "c_g", "returning"]


def run(rb, rg):
    pm.TM.update(rec_beta=rb, rec_gamma=rg, rush_beta=0.0, rush_gamma=0.0)
    B = pm.build(SEASONS, include_upcoming=False, raw=raw)
    P = B["players"]; P = P[~P["upcoming"]].copy()
    P["inj_status"] = [ST.get((s, w, i)) for s, w, i in zip(P["season"], P["week"], P["player_id"])]
    out, coefs = [], {}
    for test, train in {**gl.TEST, 2024: [2023]}.items():
        tr = P[P["season"].isin(train) & (P["c_g"] >= 1)]
        te = P[P["season"] == test].copy()
        q = te["inj_status"].eq("Questionable").to_numpy()
        for mk, y in [("rec_yards", "receiving_yards"), ("receptions", "receptions"), ("carries", "carries"), ("rush_yards", "rushing_yards")]:
            c = pm.fit_coefs(tr, mk, y); coefs[(test, mk)] = c
            mult = np.where(q, pm.QUESTIONABLE_MULT[mk], 1.0)
            d = pd.DataFrame({"season": test, "week": te["week"], "game_id": te["game_id"], "player_id": te["player_id"], "name": te["name"],
                              "team": te["team"], "pos": te["pos"], "market": mk, "mu": pm.apply(te, mk, c) * mult, "actual": te[y],
                              "inj": te["inj_status"], "dist": mk})
            for col in KEEP:
                d[col] = te[col].to_numpy() if col in te else np.nan
            # in-sample fit check: train-period bias with these coefs
            d.attrs["train_bias"] = (tr[y].sum() / pm.apply(tr, mk, c).sum() - 1) * 100
            out.append(d)
    return pd.concat(out, ignore_index=True), coefs, P


def dev(y, m):
    y = np.asarray(y, float); m = np.maximum(np.asarray(m, float), 1e-3)
    return np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)))


pd.set_option("display.width", 240)
CFG = {"off": (0, 0), "rec beta 0.5": (0.5, 0), "rec beta 1": (1.0, 0), "rec beta 1 + gamma 0.5": (1.0, 0.5)}
RES = {}
for nm, (b, g) in CFG.items():
    RES[nm] = run(b, g)
base_P = RES["off"][2]
k = ["season", "game_id", "player_id", "market"]
a = RES["off"][0]; s = RES["rec beta 1"][0]
fl = a[k + ["est_tshare"]].merge(s[k + ["est_tshare"]], on=k, suffixes=("0", "1"))
fl["grp"] = np.select([fl.est_tshare1 - fl.est_tshare0 <= -0.01, fl.est_tshare1 - fl.est_tshare0 >= 0.01],
                      ["share cut (teammate back)", "share up"], "unaffected")
FL = fl[k + ["grp"]]

print("=== (1) Receiving-only teammate-return adjustment, 2025-26 out of sample")
rows = []
for nm, (R, _, _) in RES.items():
    R = R[R.season >= 2025].merge(FL, on=k, how="left")
    for mk in ["receptions", "rec_yards"]:
        for grp in ["all", "share cut (teammate back)"]:
            m = (R.market == mk) & R.pos.isin(["WR", "TE", "RB"]) & (R.E_tgt >= 1) & ((R.grp == grp) if grp != "all" else True)
            rows.append(dict(config=nm, market=mk, group=grp, n=int(m.sum()), mae=np.abs(R.actual - R.mu)[m].mean(),
                             dev=dev(R.actual[m], R.mu[m]), bias=(R.actual[m].sum() / R.mu[m].sum() - 1) * 100))
print(pd.DataFrame(rows).pivot_table(index=["market", "group"], columns="config", values=["mae", "bias"], sort=False).round(3).to_string())
print("n:", pd.DataFrame(rows).query("config=='off'").set_index(["market", "group"]).n.to_dict())
T0 = gl.lines_table(L, a.drop_duplicates(["player_id", "team"]))
res = []
for nm, (R, _, _) in RES.items():
    T = T0.merge(R[(R.market == "rec_yards") & (R.season >= 2025)], on=["game_id", "market", "player_id"], how="inner")
    G = gl.grade(T, DIST).merge(FL, on=k, how="left").dropna(subset=["line", "model_p", "actual"])
    G = G[G.result != "push"]
    G["wk"] = G.game_id.str.split("_").str[1].astype(int)
    for per, m in [("2025", G.season == 2025), ("2026 wk1-9", (G.season == 2026) & (G.wk < 10)), ("2026 wk10-13", (G.season == 2026) & (G.wk >= 10))]:
        for lab, kk in [("edge 5%+", G.edge >= .05), ("edge 20%+", G.edge >= .2), ("unders 20%+", (G.edge >= .2) & (G.pick == "under")),
                        ("teammate back, edge 5%+", (G.edge >= .05) & (G.grp == "share cut (teammate back)"))]:
            x = G[m & kk]
            res.append(dict(config=nm, period=per, bets=lab, n=len(x), roi=x.profit.mean(), pl=x.profit.sum() * 5))
D = pd.DataFrame(res)
print("\nDraftKings receiving yards, $5 P/L (n):")
t = D.pivot_table(index=["period", "bets"], columns="config", values="pl", sort=False).round(0)
n = D.pivot_table(index=["period", "bets"], columns="config", values="n", sort=False)
print(t.astype(int).astype(str).add(" (").add(n.astype(int).astype(str)).add(")").to_string())

print("\n=== (2) RB carries: actual vs projection")
R, coefs, P = RES["off"]
c = R[(R.market == "carries") & (R.pos == "RB") & (R.E_car0 >= 2)].copy()
c["share_act"] = c.actual / c.team_carries.replace(0, np.nan)
print("by season (train-period fit bias shown for reference):")
for s_, d in c.groupby("season"):
    print(f"  {s_}: n {len(d)}  actual/proj {d.actual.sum() / d.mu.sum() - 1:+.1%}  actual/E_car0 {d.actual.sum() / d.E_car0.sum() - 1:+.1%}  "
          f"team carries actual/est {d.team_carries.sum() / d.est_team_cpg.sum() - 1:+.1%}  share actual/cshare_adj {d.actual.sum() / (d.cshare_adj * d.team_carries).sum() - 1:+.1%}"
          f"  coef mult avg {(d.mu / d.E_car0).mean():.3f}")
# team level: all RBs incl. low-E
tm = P[P.season >= 2024].groupby(["season", "game_id", "team"]).agg(tc=("team_carries", "first"), est=("est_team_cpg", "first"),
                                                                     rb_act=("carries", lambda x: x[P.loc[x.index, "pos"].eq("RB")].sum()),
                                                                     rb_sh=("cshare_adj", lambda x: x[P.loc[x.index, "pos"].eq("RB")].sum()))
print("\nteam level (all RBs):")
print(tm.groupby("season").apply(lambda d: pd.Series({"team carries actual": d.tc.mean(), "team carries est": d.est.mean(),
                                                      "RB share of team carries actual": d.rb_act.sum() / d.tc.sum(),
                                                      "RB summed cshare_adj": d.rb_sh.mean()})).round(3).to_string())
print("\nby role (2025-26):"); c2 = c[c.season >= 2025]
print(c2.groupby("role").apply(lambda d: pd.Series({"n": len(d), "actual/proj %": (d.actual.sum() / d.mu.sum() - 1) * 100,
      "share actual": d.actual.sum() / d.team_carries.sum(), "share model": (d.cshare_adj * d.team_carries).sum() / d.team_carries.sum()})).round(3).to_string())
c2["spr"] = pd.cut(-c2.team_spread, [-30, -3.5, 3.5, 30], labels=["underdog 4+", "close", "favorite 4+"]) if "team_spread" in c2 else None
print(c2.groupby("spr", observed=True).apply(lambda d: f"{(d.actual.sum() / d.mu.sum() - 1) * 100:+.1f}% (n {len(d)})").to_string())
print("\ncarries coefficients by test season:", {k_[0]: np.round(v, 3).tolist() for k_, v in coefs.items() if k_[1] == "carries"})
print("carries SPEC:", pm.SPEC["carries"])
